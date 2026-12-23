"""Compose independently opted-in training policies at job translation."""
from pathlib import Path

from feature_presets import SUBJECT_BOOST_STRENGTH


def _online_defaults(draft, *, cache_for_all_text_modes=False):
    draft.setdefault("NUM_WORKERS", 0)
    draft.setdefault("TEXT_CACHE", "online")
    if (draft.get("OUTPUT_DIR") and draft.get("RUN_NAME") and
            (cache_for_all_text_modes or draft.get("TEXT_CACHE") == "online")):
        draft.setdefault("CACHE_DIR", str(Path(draft["OUTPUT_DIR"]) / draft["RUN_NAME"] / "cache"))


def _subject(datasets, draft, *, base, external_masks, unload_text):
    from subject_boost_job import job_policy

    if any(row.get("kohaku_subject_boost") is True for row in datasets):
        draft.setdefault("NUM_WORKERS", 0)
        draft.setdefault("TEXT_CACHE", "online")
        if unload_text:
            raise ValueError("Subject Boost requires the frozen text encoder to stay loaded.")
    rows = [
        {"kohaku_subject_boost_strength": SUBJECT_BOOST_STRENGTH} | row
        if row.get("kohaku_subject_boost") is True else row
        for row in datasets
    ]
    return job_policy(rows, draft, base=base, external_masks=external_masks)


def compose_training_policies(process, datasets, draft, *, base, external_masks,
                              unload_text, alternate_resume, trigger, priority_dataset_triggers, reviewed_full_base=False):
    """Keep feature validation local while composing known interactions explicitly.

    The caller owns the translated draft. Successful policies may add supporting
    runtime defaults but never enable another feature. Errors are returned in
    deterministic order for the same job across runs.
    """
    from scheduled_job import policy as scheduled_policy
    from caption_cuts import policy as caption_cuts_policy

    compat, errors = {}, []
    exact_resume = False

    try:
        subject = _subject(datasets, draft, base=base, external_masks=external_masks, unload_text=unload_text)
        if subject:
            compat["subject_boost"] = subject
            exact_resume = True
    except ValueError as exc:
        errors.append(str(exc))

    try:
        scheduled = scheduled_policy(process, draft, base=base, external_masks=external_masks)
        if scheduled:
            compat["scheduled_updates"] = scheduled
            exact_resume = True
            if unload_text or alternate_resume:
                raise ValueError("Scheduled updates require exact resume and an online frozen encoder.")
            _online_defaults(draft)
    except ValueError as exc:
        errors.append(str(exc))

    try:
        cuts = caption_cuts_policy(process.get("kohaku_caption_cuts_folder"), draft, base=base or reviewed_full_base)
        if cuts:
            compat["reviewed_caption_cuts"] = cuts
            _online_defaults(draft, cache_for_all_text_modes=True)
            exact_resume = True
            if unload_text or priority_dataset_triggers or trigger:
                raise ValueError("Reviewed caption cuts need online text and no automatically added caption trigger.")
    except ValueError as exc:
        errors.append(str(exc))

    return compat, exact_resume, errors
