"""Toolkit policy and scoped native integration for whole-matrix packed Hadamard."""
from contextlib import contextmanager
from functools import wraps
import ctypes
import math
import os
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory

KEY = "whole_hadamard_int8"
GIB = 1 << 30


def select(network, draft, features, errors, *, ordinary, resume_lr=False):
    enabled = network.get(KEY, False)
    if type(enabled) is not bool:
        errors.append("Whole Transformer Hadamard INT8 must be a boolean opt-in.")
        return False
    if not enabled:
        return False
    kwargs = draft.get("SCHEDULE") or {}
    lr = draft.get("LR")
    if (not ordinary or draft.get("ALGO") != "full" or draft.get("PRECISION") != "bf16"
            or draft.get("STREAM") != "off" or draft.get("OPTIMIZER") != "adafactor_bf16_full"
            or draft.get("FUSED_STEP") is not True or draft.get("WEIGHT_DECAY", 0) != 0
            or draft.get("WD_RULES") not in (None, "", "none") or draft.get("WD_TARGET", "zero") != "zero"
            or draft.get("BATCH_SIZE") != 1 or draft.get("GRAD_ACC") != 1
            or draft.get("TRAIN_TEXT_REFINER") or draft.get("INIT_FROM") or resume_lr
            or type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0
            or kwargs.get("mode") != "constant" or kwargs.get("warmup", 0) != 0
            or any(features.get(k) for k in ("custom_full_weights", "scheduled_updates",
                                              "subject_boost", "custom_training_hooks"))):
        errors.append("Whole Transformer Hadamard INT8 needs ordinary resident CUDA MOSS Base Full Model, "
                      "BF16 in-backward AdaFactor, batch and accumulation one, no weight decay, "
                      "and a positive constant rate without warmup or resume-rate override. "
                      "It cannot be combined with a selective full-weight method.")
        return False
    return True


def available_ram():
    if os.name == "nt":
        class SysMemory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                        ("paging", ctypes.c_ulonglong), ("page_avail", ctypes.c_ulonglong),
                        ("virtual", ctypes.c_ulonglong), ("virt_avail", ctypes.c_ulonglong),
                        ("extended", ctypes.c_ulonglong)]
        state = SysMemory()
        state.length = ctypes.sizeof(state)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            raise OSError("Cannot query available physical RAM")
        return int(state.avail)
    try:
        return os.sysconf("SC_AVPHYS_PAGES")*os.sysconf("SC_PAGESIZE")
    except (OSError, ValueError):
        raise OSError("Cannot query available physical RAM") from None


def file_budget(settings):
    from skins.full_base_adafactor import file_budget as base_budget
    from safetensors import safe_open
    base_budget(settings, save=False)
    # Compressed first and second factors are one byte/element plus FP32 scales.
    # Native KEEP_LAST=1 prunes after atomic rotation and before final export.
    # Budget the larger of the rotation and export peaks, full disk fallback,
    # and headroom. Weight hashes and checkpointing remain independent of tier.
    base = Path(settings["WEIGHTS"])
    with safe_open(str(base), framework="pt", device="cpu") as weights:
        factor_bytes = 0
        for key in weights.keys():
            shape = weights.get_slice(key).get_shape()
            if len(shape) == 2:
                n = shape[0]*shape[1]
                factor_bytes += 2*260*((n+255)//256)
    base_bytes = base.stat().st_size
    checkpoint_bytes = base_bytes+factor_bytes
    budget = max(2*checkpoint_bytes, checkpoint_bytes+base_bytes)+factor_bytes+4*GIB
    output = Path(settings["OUTPUT_DIR"]).resolve()
    resume = settings.get("RESUME")
    if resume:
        source = Path(resume)
        resume_dir = output / settings["RUN_NAME"] / "checkpoints"
        # The existing same-run checkpoint is already occupying the bytes
        # reserved for retention during rotation. Do not credit another run.
        if (source.is_absolute() and source.resolve().parent == resume_dir
                and (source/"state.json").is_file() and (source/"rng.0.pt").is_file()
                and (source/"trainable.safetensors").is_file() and (source/"optim.pt").is_file()):
            occupied = (source/"trainable.safetensors").stat().st_size+(source/"optim.pt").stat().st_size
            budget -= min(checkpoint_bytes, occupied)
    parent = next((p for p in (output, *output.parents) if p.is_dir()), None)
    if parent is None or disk_usage(parent).free < budget:
        raise ValueError(f"Whole Transformer Hadamard INT8 needs {budget/GIB:.1f} GiB free "
                         "on the output drive for packed scratch, resumable checkpoints and final export.")
    if settings.get("GRAD_OFFLOAD") and available_ram() < base_bytes+12*GIB:
        raise ValueError("Whole Transformer Hadamard caption priority needs host RAM for parameter-dtype gradient sums and training headroom.")
    if resume and available_ram() < factor_bytes+12*GIB:
        raise ValueError("Not enough available physical RAM to load the packed Hadamard checkpoint safely.")
    return budget


def require_native():
    try:
        from kohakumoss.training.optim.optimizers import packed_hadamard
    except ImportError as exc:
        raise ValueError("Whole Transformer Hadamard INT8 needs the corresponding pinned Kohaku trainer build.") from exc
    if packed_hadamard.FORMAT != "moss-whole-hadamard-int8-v1":
        raise ValueError("Unsupported packed Hadamard trainer format.")
    return packed_hadamard


@contextmanager
def runtime(entry, settings, enabled):
    if not enabled:
        yield
        return
    native = require_native()
    from kohakumoss.training.build import model
    from kohakumoss.training.memory import optimizers as memory_optimizers
    from kohakumoss.training.optim.optimizers.factory import OPTIMIZERS
    from kohakumoss_common.log import get_logger
    from safetensors import safe_open
    from hashlib import file_digest
    from skins.full_base_adafactor import NAME, register
    register()
    ordinary = OPTIMIZERS.get(NAME)
    build_trainable = model.build_trainable
    build_callbacks = entry.build_callbacks
    original_offload = memory_optimizers.attach_grad_offload
    def parameter_offload(engines, params, pinned=True):
        return original_offload(engines, params, pinned, sum_dtype="parameter")
    log = get_logger(__name__)
    names, expected, optimizers = {}, set(), {}
    output = Path(settings["OUTPUT_DIR"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if available_ram() < 12*GIB:
        raise ValueError("Whole Transformer Hadamard INT8 needs at least 12 GiB physical host RAM free.")

    weights = Path(settings["WEIGHTS"]).resolve(strict=True)
    with weights.open("rb") as handle:
        source_digest = file_digest(handle, "sha256").hexdigest()
    with (TemporaryDirectory(prefix=".packed-hadamard-", dir=output, ignore_cleanup_errors=True) as scratch,
          safe_open(str(weights), framework="pt", device="cpu") as model_file):
        storage = native.Storage(scratch, available_ram)
        source = native.FrozenWeights(model_file, source_digest)

        def trainable(k, backbone, precision, device):
            result = build_trainable(k, backbone, precision, device)
            total = 0
            for name, param in result.named_trainable():
                names[id(param)] = name
                if param.ndim == 2:
                    expected.add(name)
                    total += param.numel()
            if not expected:
                raise ValueError("No trainable whole-transformer matrices found")
            log.info(f"Packed Hadamard {native.FORMAT}: {len(expected)} matrices, {total} elements")
            return result

        def optimizer(groups, device, lr, betas, eps, **kwargs):
            if len(groups) != 1 or len(groups[0]["params"]) != 1:
                raise ValueError("Whole Transformer Hadamard needs the native in-backward optimizer")
            group = groups[0]
            param, = group["params"]
            if param.ndim != 2:
                return ordinary(groups, device, lr, betas, eps, **kwargs)
            if group.get("weight_decay"):
                raise ValueError("Whole Transformer Hadamard does not support weight decay")
            name = names[id(param)]
            opt = native.PackedHadamard(param, name, group.get("lr", lr), source, storage)
            optimizers[name] = opt
            return opt

        class AssertCoverage:
            every = 1
            edges = True

            def on_step_end(self, state, _out):
                if not state.step:
                    return
                missing = expected.difference(optimizers)
                missing |= {n for n, opt in optimizers.items() if opt.updates != state.step}
                if missing:
                    raise ValueError("Whole Transformer Hadamard incomplete matrix update: "
                                     + ", ".join(sorted(missing)[:8]))
                if state.step == 1:
                    log.info(f"Packed Hadamard covered {len(expected)}/{len(expected)} trainable matrices; "
                             f"factor bytes by device/host/disk: {storage.gpu_bytes}/"
                             f"{storage.host_bytes}/{storage.disk_bytes}.")

        @wraps(build_callbacks)
        def callbacks(*args, **kwargs):
            result = build_callbacks(*args, **kwargs)
            guard = AssertCoverage()
            result.ordered.insert(0, guard)
            result.always.insert(0, guard)
            return result

        model.build_trainable = trainable
        OPTIMIZERS.add(NAME, optimizer)
        entry.build_callbacks = callbacks
        if settings.get("CAPTION_PRIORITY_SCHEDULE") and settings.get("GRAD_OFFLOAD"):
            memory_optimizers.attach_grad_offload = parameter_offload
            log.info("Packed Hadamard caption priority: native parameter-dtype host gradient sums (BF16 weights, FP32 optimizer math).")
        try:
            yield
        finally:
            memory_optimizers.attach_grad_offload = original_offload
            entry.build_callbacks = build_callbacks
            OPTIMIZERS.add(NAME, ordinary)
            model.build_trainable = build_trainable
            optimizers.clear()
