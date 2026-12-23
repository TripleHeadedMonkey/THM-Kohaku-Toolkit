"""Bridge a claimed Toolkit job to independent native update schedules."""
from pathlib import Path
import re
from types import SimpleNamespace

from feature_presets import SIGNED_COEFFICIENT, SIGNED_TARGET_WIDTH, SIGNED_TARGET_SEED, SUBJECT_BOOST_STRENGTH
from run_signed_subject_boost import execute, guard_run_directory, preflight, read
from scheduled_features import target_sampling, update_counts, update_options


def policy(process, draft, *, base, external_masks=False):
    options = update_options(process.get("kohaku_signed_loss"), process.get("kohaku_name_only"))
    if not options:
        return None
    if not base or external_masks:
        raise ValueError("Signed Loss and Name-only require a single unmasked MOSS Base adapter dataset.")
    datasets = draft.get("DATASETS", ())
    if not draft.get("FINAL_CHECKPOINT", True):
        raise ValueError("Scheduled updates require a final checkpoint; enable the final checkpoint in Save.")
    if not isinstance(datasets, (list, tuple)) or len(datasets) != 1 or datasets[0].get("source") != "folder":
        raise ValueError("Scheduled updates require one flat image folder with unique image stems.")
    from subject_boost_runtime import validate_subject_boost_config
    validate_subject_boost_config(draft, datasets[0]["path"], feature="Scheduled updates")
    if draft.get("INIT_FROM"):
        raise ValueError("Scheduled updates require a fresh adapter or an exact checkpoint resume.")
    update_counts(options, draft["STEPS"])
    return options


def _link(path):
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def _asset_text(path):
    if _link(path):
        raise ValueError(f"Scheduled captions must not follow links: {path.name}")
    return path.read_text(encoding="utf-8-sig").strip() if path.is_file() else ""


def caption_bank(dataset, images, *, use_names, use_targets, native_split=False, ext="txt"):
    from ai_element_boost_cache import caption_for
    records = {}
    for image in images:
        if _link(image) or image.parent.resolve() != dataset:
            raise ValueError(f"Scheduled updates require regular images inside the training folder: {image.name}")
        row = {}
        if use_targets:
            master = _asset_text(caption_for(image, ext))
            if master and native_split:
                from kohakumoss.training.caption_priority import variants
                master = variants(master)["full"]
            row["master"] = master
        if use_names:
            tag = _asset_text(image.with_suffix(".name.txt"))
            if re.fullmatch(r"/@[a-z0-9_]+/", tag):
                row["name"] = tag
        records[image.stem] = row
    return records


def _publish_input(path, value, *, resuming):
    from prepare_signed_targets import _atomic
    if _link(path):
        raise ValueError(f"Scheduled inputs must not follow links: {path.name}")
    if path.is_file():
        if read(path) != value:
            raise ValueError(f"Saved scheduled input {path.name} differs. Use the original inputs or create a new job.")
    elif resuming:
        raise ValueError(f"Missing original scheduled input for resume: {path.name}")
    else:
        _atomic(path, value)


def run_job(g, options, progress, *, region=None, mask_manifest=None, reviewed_cuts=None):
    from ai_element_boost_cache import source_images
    from kohakumoss.training.knobs import KNOWN, check
    from plan_signed_subject_boost import build_slots, train_order

    # Persist native knobs only, not script imports or UI state.
    cfg = {key: g[key] for key in sorted(KNOWN) if key in g}
    dataset = Path(cfg["DATASETS"][0]["path"]).resolve(strict=True)
    counts = update_counts(options, cfg["STEPS"])
    resuming = bool(cfg.get("RESUME"))
    parent = Path(cfg["OUTPUT_DIR"]).resolve()
    name = cfg["RUN_NAME"]
    if not isinstance(name, str) or name in ("", ".", "..") or Path(name).name != name or ":" in name:
        raise ValueError("Scheduled updates require a plain job name.")
    guard_run_directory(parent/name, cfg.get("RESUME"), claimed_job=True)
    root = parent/".kohaku-scheduled"/name
    bank_path = root/"captions"
    if any(_link(path) for path in (root.parent, root, bank_path)):
        raise ValueError("Scheduled job workspace must not follow links.")
    if resuming and not bank_path.is_dir():
        raise ValueError("Cannot resume without the original scheduled job workspace.")
    progress.update(info="Checking captions and preparing the update schedule")
    images = source_images(dataset)
    ext = cfg["DATASETS"][0].get("caption_ext", "txt")
    native_priority = reviewed_cuts is None
    bank = caption_bank(dataset, images, use_names=bool(counts.names), use_targets=bool(counts.signed and native_priority),
                        native_split=bool(cfg.get("CAPTION_PRIORITY_SCHEDULE")), ext=ext)
    if reviewed_cuts is not None:
        bank = {stem: reviewed_cuts[stem] | row for stem, row in bank.items()}
    plan_path = root/"plan.json"
    plan = build_slots(train_order(check(cfg.copy()), cfg["STEPS"]), bank, names=counts.names,
                       signed=counts.signed, overlap=counts.overlap, seed=cfg.get("SEED") or 0)
    preflight(cfg, bank, plan, native_priority=native_priority)
    bank_path.mkdir(parents=True, exist_ok=True)
    _publish_input(plan_path, plan, resuming=resuming)
    for stem, row in bank.items():
        _publish_input(bank_path/(stem+".json"), row, resuming=resuming)
    # A different config filename for a resumed attempt leaves original inputs untouched.
    config_path = root/("resume-config.json" if resuming else "config.json")
    if _link(config_path):
        raise ValueError("Scheduled job config must not follow links.")
    from prepare_signed_targets import _atomic
    _atomic(config_path, cfg)
    target = root/"targets"/"manifest.json"
    if _link(target) or _link(target.parent):
        raise ValueError("Signed target workspace must not follow links.")
    neg = options.get("signed_loss", {})
    if progress.flags() != (False, False):
        from core.runner import RequestedStop
        raise RequestedStop(Path(cfg["RESUME"]) if resuming else None)
    render_config = None
    if counts.signed:
        sampling = target_sampling(neg)
        if resuming:
            if read(target).get("render") != sampling:
                raise ValueError("Frozen target sampler settings do not match the verified manifest.")
        else:
            render_config = root/"target-config.json"
            if _link(render_config):
                raise ValueError("Signed target config must not follow links.")
            _atomic(render_config, cfg | sampling | {"SAMPLE_NEGATIVE": "", "SAMPLE_BATCH": 1,
                                                    "SAMPLE_COLUMNS": 0, "EDIT_SAMPLE_IMAGES": []})
        progress.update(info="Checking frozen signed targets" if resuming else "Preparing frozen signed targets")
    return execute(SimpleNamespace(
        config=config_path, caption_bank=bank_path, plan=plan_path,
        target_manifest=target if counts.signed and resuming else None,
        prepare_targets=target.parent if counts.signed and not resuming else None,
        render_config=render_config,
        mask_manifest=mask_manifest, prepare_masks=None,
        coefficient=neg.get("coefficient", SIGNED_COEFFICIENT), target_width=neg.get("target_width", SIGNED_TARGET_WIDTH),
        target_seed=neg.get("target_seed", SIGNED_TARGET_SEED), native_priority=native_priority,
        mask_strength=region["strength"] if region and mask_manifest else SUBJECT_BOOST_STRENGTH,
        start=True, claimed_job=True,
    ), progress=progress)
