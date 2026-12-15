"""Install picklable, per-loader caption policies before worker processes spawn."""
from contextlib import contextmanager
from functools import partial

from skins.live_tag_operations import render_occurrence
from kohakumoss_data.dataset import MossDataset
from skins.caption_priority_trigger import add_job_trigger
from skins.trigger_dropout import cached_trigger_online, triggers_for_batch


def priority_variants(dataset, row_id, *, trigger, dataset_triggers):
    rows = MossDataset.priority_variants(dataset, row_id)
    selected = trigger if dataset_triggers is None else dataset_triggers[int(dataset.catalog.source[row_id])]
    if selected:
        if dataset_triggers is not None or not rows['trigger']:
            rows['trigger'] = selected
        for name in ('full','condensed','tags'):
            rows[name] = add_job_trigger(rows[name], selected)
    return rows


def keep_priority_dropout(dataset, batch, captions, *, fill_text, trigger, dataset_triggers):
    if batch.priority_prompts:
        tokens = triggers_for_batch(dataset, batch, trigger, dataset_triggers)
        batch.priority_prompts = {
            name: [text if text.strip() else token for text,token in zip(values,tokens,strict=True)]
            for name,values in batch.priority_prompts.items()
        }
    return fill_text(dataset, batch, captions)


def configure(dataset, tag_ops, trigger='', dataset_triggers=None, priority=None):
    if not hasattr(dataset, 'occurrence_caption'):
        raise RuntimeError('Multi-worker caption processing needs the updated Kohaku MOSS trainer')
    if tag_ops:
        dataset.occurrence_caption = partial(render_occurrence, dataset)
    if priority:
        kw = {'trigger':priority['trigger'], 'dataset_triggers':priority['dataset_triggers']}
        dataset.priority_variants = partial(priority_variants, dataset, **kw)
        if priority['preserve']:
            dataset._fill_text = partial(keep_priority_dropout, fill_text=dataset._fill_text, **kw)
    if trigger or any(dataset_triggers or ()):
        # Native invokes this before lookup/encode. A top-level partial survives
        # Windows spawn; parent-only MossDataset method patches do not.
        dataset._fill_text = partial(
            cached_trigger_online, trigger=trigger, next_online=dataset._fill_text,
            dataset_triggers=None if dataset_triggers is None else tuple(dataset_triggers),
        )


@contextmanager
def worker_caption_policy(entry, tags, trigger='', dataset_triggers=None, priority=None):
    original = entry._inputs

    def inputs(k, built, device, loader, writer):
        configure(loader.dataset, tags, trigger, dataset_triggers, priority)
        return original(k, built, device, loader, writer)

    entry._inputs = inputs
    try:
        yield
    finally:
        entry._inputs = original
