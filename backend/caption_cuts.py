"""Optional reviewed caption cuts for native Caption Priority, independent of signed updates."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json

from run_signed_subject_boost import choose, read


def policy(raw, draft, *, base):
    if raw in (None, ""):
        return None
    if not isinstance(raw, str) or not Path(raw).is_absolute():
        raise ValueError("Reviewed caption cuts require an absolute local folder path.")
    rows = draft.get("DATASETS") or ()
    if (not base or len(rows) != 1 or rows[0].get("source") != "folder"
            or not draft.get("CAPTION_PRIORITY_SCHEDULE") or draft.get("CAPTION_PRIORITY_TRIGGER")
            or draft.get("NUM_WORKERS", 0) != 0 or draft.get("TEXT_CACHE") == "offline"):
        raise ValueError("Reviewed caption cuts need native Caption Priority, a flat MOSS Base folder, "
                         "online text, no separate caption trigger, and zero loader workers.")
    return {"bank": raw, "dataset": rows[0]["path"]}


def _regular(path):
    return path.is_file() and not path.is_symlink() and not getattr(path, "is_junction", lambda: False)()


def load(policy):
    from ai_element_boost_cache import source_images

    folder = Path(policy["bank"])
    if not folder.is_dir() or folder.is_symlink() or getattr(folder, "is_junction", lambda: False)():
        raise ValueError("Reviewed caption cuts folder is missing or linked.")
    root = folder.resolve(strict=True)
    rows = {}
    for image in source_images(policy["dataset"]):
        file = root / (image.stem + ".json")
        if not _regular(file):
            raise ValueError(f"Missing reviewed caption cuts for {image.stem}.")
        item = read(file)
        if not isinstance(item, dict):
            raise ValueError(f"Invalid reviewed caption cuts for {image.stem}.")
        fields = ("master", "action_pose", "scene", "form_texture", "mode")
        if not all(isinstance(item.get(key), str) and item[key].strip() for key in fields):
            raise ValueError(f"Reviewed caption cuts for {image.stem} need a full caption and all four cuts.")
        master = image.with_suffix(".txt")
        if not _regular(master) or item["master"].strip() != master.read_text(encoding="utf-8-sig").strip():
            raise ValueError(f"Reviewed caption cuts for {image.stem} do not match the image's full caption.")
        rows[image.stem] = {key: item[key] for key in fields}
    return rows


def fingerprint(bank):
    return hashlib.sha256(json.dumps(bank, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


@contextmanager
def use_cuts(bank):
    """Change only the caption priority variants; restore the native hook after the job."""
    from kohakumoss_data.dataset import MossDataset

    original = MossDataset.materialize

    def materialize(ds, index, rank=0, world=1):
        saved = ds.priority_variants

        def variants(row_id):
            stem = Path(ds.catalog[row_id].locator).stem
            return choose(bank[stem], index // max(1, ds.cfg.grad_acc))

        ds.priority_variants = variants
        try:
            return original(ds, index, rank, world)
        finally:
            ds.priority_variants = saved

    MossDataset.materialize = materialize
    try:
        yield
    finally:
        MossDataset.materialize = original
