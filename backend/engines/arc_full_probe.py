"""Scoped Intel Arc full-tune smoke profile. Not a resumable training preset."""
from contextlib import contextmanager
import json
import math
from pathlib import Path

PROFILE = dict(
    ALGO="full", PRECISION="bf16", TARGET_AREA=128**2, STEPS=6, BATCHING="count",
    BATCH_SIZE=1, GRAD_ACC=1, LR=0.0001, SCHEDULE=dict(mode="constant", warmup=0),
    TEXT_DEVICE="cpu", TEXT_CACHE="offline", TEXT_ENCODE={"memory":"resident"},
    VAE_ENCODE={"memory":"offload","compile":"off"}, LATENT_CACHE="off", CAPTION_VARIANTS=1,
    PARALLEL="none", ENCODE_DEVICES=[], MEMORY_PROFILE="manual", BASE_PRECISION="compute",
    STREAM="swap", STREAM_RESIDENT=2, OPTIM_STATE="stream", GRAD_OFFLOAD=True,
    ACT_OFFLOAD=True, STEP_RELEASE="none", FUSED_STEP=True, CHECKPOINT="block",
    COMPILE="off", TUNE="off", TRAIN_ATTENTION_BACKEND="math", GRAD_CLIP=0.,
    MAX_TOKENS=1024, MAX_SAMPLES=1, NUM_WORKERS=0, DATA_SCAN_WORKERS=0,
    SAMPLE_EVERY=0, SAMPLE_AT_START=False, SAVE_EVERY=0, SAVE_MINUTES=0,
    SAVE_FORMAT="none", FINAL_CHECKPOINT=False, CHECKPOINT_EXPORT=False,
    LOG_EVERY=1, METRICS_EVERY=1, OPTIMIZER="adafactor_bf16_full", OPTIMIZER_KWARGS={},
    ALPHA=32.0, BETAS=[0.9,0.95], CAPTION={"template":"tags", "keep":["artist"],
    "shuffle":True,"tag_dropout":0.0}, DIM=32, EPS=1e-8, SEED=42, TEXT_DROP=0.1,
    TIMESTEP="moss", TIMESTEP_KWARGS={"mu":-1.09,"s":0.95,"shift":1.0,
    "cutoff":0.95,"uniform_mix":0.01}, WD_RULES="moss", WEIGHT_DECAY=0.01,
)

ARC_NATIVE_KEYS = (
    "TEXT_DEVICE", "TEXT_CACHE", "TEXT_ENCODE", "MEMORY_PROFILE", "STREAM", "STREAM_RESIDENT",
    "OPTIM_STATE", "GRAD_OFFLOAD", "ACT_OFFLOAD", "STEP_RELEASE", "FUSED_STEP", "CHECKPOINT",
    "COMPILE", "TUNE", "PARALLEL", "ENCODE_DEVICES", "OPTIMIZER", "OPTIMIZER_KWARGS",
    "BASE_PRECISION", "NUM_WORKERS",
)

def apply_profile(settings, smoke=True):
    from copy import deepcopy
    settings.update(deepcopy(PROFILE if smoke else {key: PROFILE[key] for key in ARC_NATIVE_KEYS}))
    if not smoke and settings.get("TRAIN_ATTENTION_BACKEND", "preset") == "preset":
        settings["TRAIN_ATTENTION_BACKEND"] = "math"
    if smoke and settings.get("DATASETS"):
        settings["DATASETS"] = [{"source":"folder", "path":row["path"]} for row in settings["DATASETS"]]
    settings["CACHE_DIR"] = str(Path(settings["OUTPUT_DIR"]) / settings["RUN_NAME"] / "arc-caption-cache")

def validate_profile(settings, smoke=True):
    keys = PROFILE if smoke else ARC_NATIVE_KEYS
    bad = [key for key in keys if settings.get(key) != PROFILE[key]]
    if (bad or (smoke and settings.get("RESUME")) or settings.get("EDIT_TRAINING")
            or settings.get("TRAIN_QWEN_TEXT") or settings.get("ALGO")!="full"
            or settings.get("PRECISION")!="bf16"
            or settings.get("TRAIN_ATTENTION_BACKEND") not in ("auto", "math")):
        raise ValueError("Intel full-model smoke profile does not permit overrides or resume: " + ", ".join(bad))

def require_arc_device(index):
    import torch
    if not 0 <= index < torch.xpu.device_count():
        raise ValueError("Select a visible Intel XPU device for experimental Full Model training")

@contextmanager
def arc_full_runtime(settings, audit_smoke=True):
    import torch
    from kohakumoss.offload.optim.factored_stream import StreamedAdafactor
    from kohakumoss_kernels import registry
    capture = []
    init, copy_in, write_back = (StreamedAdafactor.__init__, StreamedAdafactor._copy_in,
                                  StreamedAdafactor._write_back)
    priority = registry.DEFAULT_PRIORITY["xpu"]

    def audited_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if audit_smoke:
            capture.append(self)

    def sync_in(self, index, slot, acc_only):
        if self.device.type != "xpu" or not self.streamed:
            return copy_in(self, index, slot, acc_only)
        self.h2d.wait_event(self.free[slot])
        self.h2d.wait_event(self.weight_stream.host_ready[index])
        with self.dm.stream(self.h2d):
            self.streamed = False
            try:
                copy_in(self, index, slot, acc_only)
            finally:
                self.streamed = True
        self.ready[slot].record(self.h2d)

    def sync_back(self, index, slot, outs):
        if self.device.type != "xpu" or not self.streamed:
            return write_back(self, index, slot, outs)
        self.d2h.wait_stream(self.opt)
        with self.dm.stream(self.d2h):
            self.streamed = False
            try:
                write_back(self, index, slot, outs)
            finally:
                self.streamed = True
        self.free[slot].record(self.d2h)
        self.weight_stream.host_ready[index].record(self.d2h)

    registry.DEFAULT_PRIORITY["xpu"] = ("eager",)
    registry.set_priority("xpu", ("eager",))
    StreamedAdafactor.__init__, StreamedAdafactor._copy_in, StreamedAdafactor._write_back = (
        audited_init, sync_in, sync_back)
    try:
        yield
        if not audit_smoke:
            return
        torch.xpu.synchronize()
        path = Path(settings["OUTPUT_DIR"]) / settings["RUN_NAME"] / "metrics.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if [row["step"] for row in rows] != list(range(1, 7)) or not all(
            math.isfinite(row["loss"]) and math.isfinite(row["grad_norm"]) and not row.get("skipped_steps")
            for row in rows
        ):
            raise RuntimeError("Intel full-tune smoke test did not complete six finite, unskipped updates")
        if len(capture) != 1 or not capture[0].state_keys:
            raise RuntimeError("Intel full-tune smoke test did not create the streamed optimizer")
        states = capture[0].state_dict()
        if len(states) != len(capture[0].state_keys) or any(int(value[2]) != 6 for value in states.values()):
            raise RuntimeError("Intel full-tune smoke test did not update every streamed tensor on all six steps")
        print(f"Intel Arc Full Model smoke test passed: {len(states)} streamed tensors, six finite updates.", flush=True)
    finally:
        registry.DEFAULT_PRIORITY["xpu"] = priority
        registry.set_priority("xpu", priority)
        StreamedAdafactor.__init__, StreamedAdafactor._copy_in, StreamedAdafactor._write_back = (
            init, copy_in, write_back)

def prepare_caption_cache(g, store):
    """Encode on CPU in a separate process before holding model masters in RAM."""
    import subprocess
    import sys
    store.update(info="Preparing Intel Arc captions on CPU")
    keys = ("DATASETS", "CAPTION", "CAPTION_VARIANTS", "CACHE_DIR", "SEED", "TEXT_MAX_LENGTH")
    plan = {key: g[key] for key in keys if key in g}
    plan["TEXT_ENCODER_KWARGS"] = {
        "path": g["TEXT_ENCODER"], "device": "cpu",
        "plan": {"memory":"cpu", "dtype":"bf16", "precision":"int8", "quant_group":0},
    }
    try:
        subprocess.run([sys.executable, "-B", "-m", "engines.arc_full_probe"],
                       input=json.dumps(plan), text=True, capture_output=True, check=True)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip().splitlines()
        raise RuntimeError(f"Intel Arc CPU caption preparation failed: {detail[-1] if detail else exc.returncode}") from exc


if __name__ == "__main__":
    import runpy
    import sys
    from engines.native_location import native_script
    plan = json.load(sys.stdin)
    main = runpy.run_path(str(native_script("data/cache_text.py")), run_name="arc_caption_preflight")["main"]
    main.__globals__.update(plan, ENCODE_BATCH=2)
    main()
