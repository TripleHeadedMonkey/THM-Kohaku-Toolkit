"""AITK job trigger semantics for Kohaku's Prompt Poker caption branches."""
from contextlib import contextmanager

from kohakumoss.training import caption_priority as priority
from kohakumoss_data.dataset import MossDataset


def add_job_trigger(text, trigger):
    text = text.replace('[name]', trigger).replace('[trigger]', trigger)
    if trigger not in text:
        return f'{trigger} {text}'.rstrip()
    return text


def keep_dropped_variants(prompts, trigger):
    if prompts:
        return {key: [item if item.strip() else trigger for item in values]
                for key, values in prompts.items()}
    return prompts


@contextmanager
def caption_priority_trigger(job_trigger='', preserve=False, dataset_triggers=None):
    if dataset_triggers is not None:
        with dataset_priority_triggers(tuple(dataset_triggers), preserve):
            yield
        return
    if not job_trigger:
        yield
        return
    original_variants = priority.variants
    original_materialize = MossDataset.materialize

    def variants(caption, trigger=''):
        # Parse the original structured caption before decorating the output.
        rows = original_variants(caption, trigger or job_trigger)
        for key in ('full', 'condensed', 'tags'):
            rows[key] = add_job_trigger(rows[key], job_trigger)
        return rows

    def materialize(self, index, rank=0, world=1):
        batch = original_materialize(self, index, rank, world)
        if preserve and self.cfg.caption_priority_schedule:
            # Native priority variants are required to be nonempty before
            # dropout, so an empty selected variant identifies a dropped row.
            batch.priority_prompts = keep_dropped_variants(batch.priority_prompts, job_trigger)
        return batch

    priority.variants = variants
    MossDataset.materialize = materialize
    try:
        yield
    finally:
        priority.variants = original_variants
        MossDataset.materialize = original_materialize


@contextmanager
def dataset_priority_triggers(triggers, preserve):
    """Choose a trigger using the same source row as the native batch planner."""
    from skins.trigger_dropout import triggers_for_batch

    if not hasattr(MossDataset, 'priority_variants'):
        raise RuntimeError('Dataset caption priority needs the updated Kohaku MOSS trainer')
    original_variants, original_materialize = MossDataset.priority_variants, MossDataset.materialize

    def variants(dataset, row_id):
        rows = original_variants(dataset, row_id)
        trigger = triggers[int(dataset.catalog.source[row_id])]
        if trigger:
            rows['trigger'] = trigger
            for key in ('full', 'condensed', 'tags'):
                rows[key] = add_job_trigger(rows[key], trigger)
        return rows

    def materialize(dataset, index, rank=0, world=1):
        batch = original_materialize(dataset, index, rank, world)
        if preserve and batch.priority_prompts:
            values = triggers_for_batch(dataset, batch, '', triggers)
            batch.priority_prompts = {
                key: [prompt if prompt.strip() else trigger
                      for prompt,trigger in zip(prompts,values,strict=True)]
                for key,prompts in batch.priority_prompts.items()
            }
        return batch

    MossDataset.priority_variants, MossDataset.materialize = variants, materialize
    try:
        yield
    finally:
        MossDataset.priority_variants, MossDataset.materialize = original_variants, original_materialize
