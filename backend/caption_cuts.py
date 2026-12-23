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


@contextmanager
def packed_prefill(entry, bank):
    """Prefill exact frozen text for finite reviewed caption cuts, before gradient allocation.

    Main captions use the native cached dtype; auxiliary captions retain exactly the
    original FrozenDopEncoder output dtype, then the native cap_text operation.
    Preview embeddings were computed by build_model; latent caching stays online.
    Unknown text fails closed rather than reloading the encoder or substituting a caption.
    """
    import gc
    import torch
    from kohakumoss_common.log import get_logger
    from kohakumoss_data.dataset import MossDataset
    from skins.text_prefill_unload import prefill
    old_prewarm, old_inputs, old_ahead = entry._prewarm, entry._inputs, entry.build_ahead
    log = get_logger(__name__)
    cached = {}
    def lookup(prompts, limits=None):
        if limits is not None and any(limits):
            raise ValueError("Packed caption cache received unexpected encoder limits")
        missing = [p for p in prompts if p not in cached]
        if missing:
            raise ValueError(f"Packed caption cache missing {len(missing)} reviewed prompt(s)")
        return [cached[p] for p in prompts]
    def prewarm(k, built, prec, device, dataset, device_use):
        warm = old_prewarm(k, built, prec, device, dataset, device_use)
        if (k.get('TRAIN_QWEN_TEXT') or k.get('TRAIN_TEXT_REFINER') or k.get('TEXT_CACHE') != 'online'
                or k.get('TEXT_DROP') or k.get('NUM_WORKERS') != 0 or k.get('VALIDATE_EVERY',0)
                or k.get('EDIT_TRAINING') or built.text_encoder is None):
            raise ValueError('Packed reviewed-caption prefill requires deterministic frozen online captions and zero workers.')
        if k.get('SAMPLE_EVERY', 0) and (built.sample_embeds is None or len(built.sample_embeds) != len(k['SAMPLE_PROMPTS']) + 1):
            raise ValueError('Preview prompts must be encoded before releasing the frozen encoder.')
        encoder=built.text_encoder
        entry.attach_text_prewarm(k,built,dataset)
        written,hits=prefill(dataset, encoder, chunk=1)
        prompts=sorted({''} | {r[key].strip() for r in bank.values() for key in ('action_pose','scene','form_texture','mode')})
        with torch.no_grad():
            for prompt in prompts:
                values=encoder.encode([prompt]); assert len(values)==1
                value=values[0].detach().to('cpu'); assert torch.isfinite(value).all()
                cached[prompt]=value
        # The native single-item FrozenDopEncoder path is exactly this encode call.
        # Probe a nonempty cut again after prefill, and reject a mismatch.
        probe=next(p for p in prompts if p)
        with torch.no_grad():
            assert torch.equal(cached[probe], encoder.encode([probe])[0].detach().to('cpu')), 'Frozen text embedding prefill mismatch'
        total=sum(v.nbytes for v in cached.values())
        encoder.release(); encoder.encode=lookup
        dataset._fill_text=MossDataset._text_offline
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        log.info(f'Packed caption prefill: {written} native master encodings ({hits} hits), {len(cached)} exact auxiliary encodings ({total} bytes); frozen encoder released before gradients.')
        return warm
    def inputs(k,built,device,loader,writer):
        if not cached: raise ValueError('Packed caption prefill did not run')
        return old_inputs({**k,'TEXT_CACHE':'offline'},built,device,loader,writer)
    entry._prewarm,entry._inputs,entry.build_ahead=prewarm,inputs,lambda *_:None
    try:
        yield
    finally:
        entry._prewarm,entry._inputs,entry.build_ahead=old_prewarm,old_inputs,old_ahead
        cached.clear()


@contextmanager
def use_packed_cuts(entry, bank):
    with use_cuts(bank), packed_prefill(entry,bank):
        yield
