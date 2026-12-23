"""Explicit, single-process named Subject Boost for the pinned MOSS Base trainer."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import wraps
import hashlib
import json
import math
from pathlib import Path
import re
from threading import Lock

from feature_presets import SUBJECT_BOOST_STRENGTH

FORMAT = "thm-named-subject-boost-v1"
_ACTIVE = Lock()
_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jxl", ".avif"}
_NAME = re.compile(r"[\w][\w .\u2019'\u2010\u2011-]{0,119}", re.UNICODE)
_SUBJECT = re.compile(r"(?im)^[ \t]*subjects?[ \t]*:[ \t]*(.*)$")
_HEADING = re.compile(r"^[ \t]*(?:[\w]+[ \t]*){1,5}:")
_TAG = re.compile(r"/@\s*([^/\r\n]+?)\s*/")


@dataclass(frozen=True)
class Region:
    name: str
    caption: str
    mask: Path
    sha256: str


def _json_unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate Subject Boost manifest key: {key}")
        obj[key] = value
    return obj


def _file(root: Path, rel: str) -> Path:
    if (not isinstance(rel, str) or not rel or re.search(r'[:\\\x00-\x1f]', rel)
            or any(not p or p in {".", ".."} or p.endswith((" ", ".")) for p in rel.split("/"))):
        raise ValueError(f"Invalid Subject Boost relative path: {rel!r}")
    candidate = root
    for component in rel.split("/"):
        candidate /= component
        if candidate.is_symlink() or getattr(candidate, "is_junction", lambda: False)():
            raise ValueError(f"Subject Boost does not follow links: {rel}")
    path = candidate.resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Subject Boost file is outside its root or not a file: {rel}")
    return path


def _hashed(path: Path, expected: str):
    if not isinstance(expected, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", expected):
        raise ValueError(f"Missing or invalid Subject Boost SHA-256: {path.name}")
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected.lower():
        raise ValueError(f"Subject Boost SHA-256 mismatch: {path.name}")


def _lines_of_subjects(caption: str):
    for match in _SUBJECT.finditer(caption):
        yield match.group(1)
        for line in caption[match.end():].splitlines()[1:]:
            if not line.strip() or _HEADING.match(line):
                break
            yield line


def _tag_key(name: str) -> str:
    # Exported slash-at slugs may use underscores for hyphens or spaces.
    return re.sub(r"[\s_\u2010\u2011-]+", " ", name.strip().casefold())


def _reviewed_tags(caption: str) -> set[str]:
    tags, rest = set(), caption.strip()
    for part in _TAG.finditer(rest):
        value = part.group(1).strip()
        if not _NAME.fullmatch(value):
            raise ValueError("Invalid name-only tag in Subject Boost sidecar")
        key = _tag_key(value)
        if key in tags:
            raise ValueError("Duplicate name-only tag in Subject Boost sidecar")
        tags.add(key)
    if _TAG.sub("", rest).strip(" ,;\r\n\t") or (rest and not tags):
        raise ValueError("Subject Boost .name.txt must contain only standalone slash-at names")
    return tags


def _trusted_name(caption: str, name: str) -> bool:
    norm = _tag_key(name)
    source = caption.strip()
    # Only an explicit slash-at or an explicit Subjects field confers eligibility.
    if any(_tag_key(t) == norm for t in _TAG.findall(source)):
        return True
    whole_name = re.compile(r"(?<![\w\u2019'-])" + re.escape(name) + r"(?![\w\u2019'-])", re.I)
    return any(whole_name.search(line) for line in _lines_of_subjects(source))


def _dict(value, message):
    if not isinstance(value, dict):
        raise ValueError(message)
    return value


def load_subject_boost_manifest(manifest_path, dataset_path):
    """Validate portable v1 assets and return locator -> regions, plus manifest digest."""
    from PIL import Image, ImageOps

    manifest = Path(manifest_path).resolve(strict=True)
    dataset = Path(dataset_path).resolve(strict=True)
    if not dataset.is_dir():
        raise ValueError("Subject Boost dataset must be a folder")
    payload = manifest.read_bytes()
    record = _dict(json.loads(payload.decode("utf-8-sig"), object_pairs_hook=_json_unique),
                   "Subject Boost manifest must be an object")
    if record.get("format") != FORMAT:
        raise ValueError("Unsupported Subject Boost manifest format")
    images = _dict(record.get("images"), "Invalid Subject Boost images")
    if not images:
        raise ValueError("Empty Subject Boost manifest")
    rows = {}
    stems = set()
    for locator, data in images.items():
        row = _dict(data, f"Invalid Subject Boost row: {locator}")
        source = _file(dataset, locator)
        if source.suffix.lower() not in _EXTS or source.stem.lower().endswith("-masklabel"):
            raise ValueError(f"Invalid Subject Boost image: {locator}")
        stem = str(Path(locator).with_suffix("")).replace("\\", "/").casefold()
        if stem in stems:
            raise ValueError(f"Duplicate Subject Boost image stem: {locator}")
        stems.add(stem)
        _hashed(source, row.get("image_sha256"))
        sidecar = Path(locator).with_suffix(".txt").as_posix()
        side_path = dataset / sidecar
        if "caption_sha256" not in row:
            raise ValueError(f"Missing Subject Boost caption_sha256: {locator}")
        expected = row["caption_sha256"]
        text = ""
        if expected is not None or side_path.exists() or side_path.is_symlink():
            side_path = _file(dataset, sidecar)
            _hashed(side_path, expected)
            text = side_path.read_text(encoding="utf-8-sig")
        name_sidecar = Path(locator).with_suffix(".name.txt").as_posix()
        name_path = dataset / name_sidecar
        trusted_names = None
        if name_path.exists() or name_path.is_symlink():
            name_path = _file(dataset, name_sidecar)
            _hashed(name_path, row.get("name_caption_sha256"))
            trusted_names = _reviewed_tags(name_path.read_text(encoding="utf-8-sig"))
        elif row.get("name_caption_sha256") is not None:
            raise ValueError(f"Missing hashed Subject Boost name-only sidecar: {locator}")
        regions = row.get("regions")
        if not isinstance(regions, list):
            raise ValueError(f"Invalid Subject Boost region list: {locator}")
        if regions:
            with Image.open(source) as image:
                size = ImageOps.exif_transpose(image).size
        accepted, names = [], set()
        for region in regions:
            item = _dict(region, f"Invalid Subject Boost region: {locator}")
            if item.get("kind", "subject") != "subject":
                raise ValueError("Unsupported Subject Boost region kind")
            name, caption, rel = item.get("name"), item.get("caption"), item.get("mask")
            if not isinstance(name, str) or name.strip() != name or not _NAME.fullmatch(name):
                raise ValueError(f"Invalid Subject Boost name: {locator}")
            # A region is always conditioned on its explicit name, never a generated scene.
            tagged = _TAG.fullmatch(caption) if isinstance(caption, str) else None
            key = _tag_key(name)
            name_is_grounded = key in trusted_names if trusted_names is not None else _trusted_name(text, name)
            if (caption != name and not (tagged and _tag_key(tagged.group(1)) == key)) or not name_is_grounded:
                raise ValueError(f"Unverified Subject Boost region name: {locator}: {name}")
            if key in names:
                raise ValueError(f"Duplicate Subject Boost region name: {locator}: {name}")
            names.add(key)
            if not isinstance(rel, str) or not rel.startswith("masks/") or not rel.endswith(".png"):
                raise ValueError(f"Subject Boost mask must be a PNG under masks/: {locator}")
            mask = _file(manifest.parent, rel)
            digest = item.get("sha256")
            _hashed(mask, digest)
            with Image.open(mask) as decoded:
                if (decoded.format != "PNG" or decoded.mode != "L" or decoded.size != size
                        or getattr(decoded, "n_frames", 1) != 1
                        or decoded.getexif().get(274, 1) != 1 or not decoded.getbbox()):
                    raise ValueError(f"Invalid Subject Boost mask format, dimensions or contents: {locator}")
            accepted.append(Region(name, caption, mask, digest))
        rows[locator] = tuple(accepted)
    return rows, hashlib.sha256(payload).hexdigest()


def supports_adapter(config):
    """Keep job translation and native validation on the same tested adapter set."""
    return config.get("ALGO", "lora") == "lora" or (
        config.get("ALGO") == "loha"
        and config.get("OPTIMIZER") == "automagic3"
        and (config.get("OPTIMIZER_KWARGS") or {}).get("fused") is False
    )


def validate_subject_boost_config(config, dataset_path, *, feature="Subject Boost"):
    """Check only compatibility; leave native trainer configuration untouched."""
    datasets = config.get("DATASETS") or ()
    unsafe = (
        "EDIT_TRAINING", "TRAIN_QWEN_TEXT", "TRAIN_TEXT_REFINER", "GROUPED_CAPTION_VIEWS",
        "RESOLUTION_SCHEDULE", "KANDINSKY_UPSCALE", "MASKED_TRAINING", "ELEMENT_BOOST",
        "ENCODE_DEVICES", "FUSED_STEP", "VALIDATION_DATASETS", "STREAM_LOSS", "CONCENTRATION_LOSS",
        "GRAD_OFFLOAD",
    )
    devices = config.get("DEVICES", (0,))
    if (
        len(datasets) != 1 or datasets[0].get("source") != "folder"
        or not datasets[0].get("path")
        or Path(datasets[0]["path"]).resolve() != Path(dataset_path).resolve()
        or config.get("VARIANT", "base") != "base"
        or not supports_adapter(config)
        or config.get("BATCH_SIZE", 1) != 1 or config.get("GRAD_ACC", 1) != 1
        or config.get("NUM_WORKERS", 0) != 0 or config.get("LOSS", "mse") != "mse"
        or config.get("TEXT_CACHE") == "offline"
        or config.get("COMPILE") not in (None, False, "", "off")
        or config.get("PARALLEL", "none") not in (None, "none")
        or config.get("DRIVER", "native") != "native"
        or not isinstance(devices, (list, tuple)) or len(devices) != 1
        or any((config.get("OPTIMIZER_KWARGS") or {}).get(flag) for flag in ("fused", "in_backward"))
        or any(config.get(k) for k in unsafe)
    ):
        raise ValueError(f"{feature} requires single-device MOSS Base LoRA or deferred Automagic3 LoHa, one matching folder, "
                         "batch/accumulation 1, MSE, frozen online text, no compile/loader workers, "
                         "no conflicting masks or loss modes, and a deferred optimizer")


def _regional_loss(pred, target, mask, weights, strength):
    # The original full-image objective stays separate. Outside the region, this term is zero.
    if pred.shape != target.shape or mask.ndim != 1 or pred.shape[:-1] != mask.shape:
        raise ValueError("Subject Boost mask no longer matches the trainer token layout")
    error = (pred.float() - target.float()).square().mean(-1)
    return (error * mask).sum() * weights.reshape(-1)[0] * strength / mask.sum()


@contextmanager
def subject_boost_context(manifest_path, dataset_path, strength=SUBJECT_BOOST_STRENGTH):
    """Temporarily integrate validated regions into the native trainer's deferred loss loop."""
    if (isinstance(strength, bool) or not isinstance(strength, (int, float))
            or not math.isfinite(strength) or not 0 < strength <= 1):
        raise ValueError("Subject Boost strength must be in (0, 1]")
    dataset = Path(dataset_path).resolve(strict=True)
    if not _ACTIVE.acquire(blocking=False):
        raise RuntimeError("Subject Boost contexts cannot overlap")
    try:
        rows, fingerprint = load_subject_boost_manifest(manifest_path, dataset)
        with _runtime(rows, dataset, fingerprint, float(strength)):
            yield
    finally:
        _ACTIVE.release()


@contextmanager
def _runtime(rows, dataset, fingerprint, strength):
    import torch
    from kohakumoss.training import entry
    from kohakumoss.training.step import (
        DeviceBatcher, FrozenDopEncoder, TrainStep, build_seqinfo, cap_text,
        comfy_positive_conditioning,
    )
    from kohakumoss_data.dataset import MossDataset
    from kohakumoss_data.region_weights import load_region

    originals = (
        entry.run, MossDataset.materialize, entry.build_batcher, DeviceBatcher.__call__,
        TrainStep.__call__, TrainStep.prepare, TrainStep.priority_losses, TrainStep.contrast_recipe,
    )
    run, load, make, batch, step, prepare, extras, recipe = originals

    @wraps(run)
    def train(config):
        validate_subject_boost_config(config, dataset)
        # Native listing is authoritative, including recursive settings and exclusions.
        from kohakumoss_data.sources.folder import FolderSource
        source = config["DATASETS"][0]
        items = FolderSource(str(dataset), recursive=source.get("recursive", True)).walk()
        locators = {item.key for item in items}
        if locators != rows.keys():
            missing, unexpected = sorted(locators - rows.keys()), sorted(rows.keys() - locators)
            raise ValueError(f"Subject Boost manifest does not match the trainer dataset: "
                             f"missing={missing[:5]}, unexpected={unexpected[:5]}")
        return run(config)

    def materialize(self, index, rank=0, world=1):
        if rank != 0 or world != 1:
            raise ValueError("Subject Boost requires a single training device")
        hb = load(self, index, rank, world)
        if hb.ids.numel() != 1:
            raise ValueError("Subject Boost requires one image per update")
        if bool(hb.text_drop[0]):
            return hb
        item, = self.planner.plan(index, rank, world).items
        row = self.catalog[item.row_id]
        locator = Path(row.locator).as_posix()
        if locator not in rows:
            raise ValueError(f"Subject Boost has no validated manifest row for {locator}")
        hw = tuple(int(v) for v in hb.hw[0])
        views = []
        for region in rows[locator]:
            # Never silently use a replaced or missing mask after preflight.
            _hashed(region.mask, region.sha256)
            mask = load_region(region.mask, (row.w, row.h), item.crop_ltrb,
                               item.target_hw, hw, item.flip)
            if mask is None or mask.numel() != math.prod(hw):
                raise ValueError(f"Subject Boost mask is missing or misaligned: {locator}")
            if hb.img_keep[0] is not None:
                mask = mask.index_select(0, hb.img_keep[0].long().cpu())
            mask = torch.where(mask >= 0.5, mask, 0.0)
            if bool(mask.any()):
                views.append((region.caption, mask))
        hb._thm_subject_views = views
        return hb

    def make_batcher(k, built, device, *args, **kwargs):
        validate_subject_boost_config(k, dataset)
        if built.text_encoder is None:
            raise ValueError("Subject Boost requires a frozen online text encoder")
        worker = make(k, built, device, *args, **kwargs)
        worker._thm_subject_encoder = FrozenDopEncoder(built.text_encoder.encode)
        return worker

    def device_batch(self, hb):
        db = batch(self, hb)
        db._thm_subject_views = []
        views = getattr(hb, "_thm_subject_views", ())
        if views:
            parts = self._thm_subject_encoder([caption for caption, _ in views])
            for part, (_, mask) in zip(parts, views, strict=True):
                text, = cap_text([part], hb.text_limit)
                lengths = torch.tensor([text.shape[0]], dtype=torch.int32)
                seq = build_seqinfo(hb.hw, lengths, self.rope_axes, img_keep=hb.img_keep)
                db._thm_subject_views.append((text.to(self.device), seq.to(self.device),
                                              mask.to(self.device)))
        return db

    def capture(self, db, i):
        prepared = prepare(self, db, i)
        if getattr(db, "_thm_subject_views", ()):
            self._thm_subject_prepared = prepared
        return prepared

    def call(self, db, denom, i=0):
        self._thm_subject_state = None
        self._thm_subject_prepared = None
        out = step(self, db, denom, i)
        views = getattr(db, "_thm_subject_views", ())
        if views:
            self._thm_subject_state = (views, self._thm_subject_prepared, i)
        self._thm_subject_prepared = None
        return out

    def additional(self):
        state = getattr(self, "_thm_subject_state", None)
        self._thm_subject_state = None
        yield from extras(self)
        if state is None:
            return
        views, original, i = state
        for n, (text, seq, mask) in enumerate(views, 1):
            if self.positive_contrast_enabled:
                text = comfy_positive_conditioning(
                    text, self.contrast_at(i), self.positive_contrast_blend,
                    self.positive_contrast_blend_left, self.positive_contrast_blend_right,
                )
            p = replace(original, text=text, seq=seq)
            self.pre_forward(p.sigma, p.seq, i)
            with self.autocast():
                pred = self._predict(p)
            yield (f"subject_boost_{n}", _regional_loss(
                pred, p.target, mask, p.weight, strength * self.hard_weight / len(views),
            ))

    def identity(self):
        return (recipe(self) or {}) | {"named_subject_boost": {
            "manifest_sha256": fingerprint, "strength": strength, "version": 1,
        }}

    with ExitStack() as stack:
        for owner, name, fn in (
            (entry, "run", train), (MossDataset, "materialize", materialize),
            (entry, "build_batcher", make_batcher), (DeviceBatcher, "__call__", device_batch),
            (TrainStep, "__call__", call), (TrainStep, "prepare", capture),
            (TrainStep, "priority_losses", additional), (TrainStep, "contrast_recipe", identity),
        ):
            stack.callback(setattr, owner, name, getattr(owner, name))
            setattr(owner, name, fn)
        yield
