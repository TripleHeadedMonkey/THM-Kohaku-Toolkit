"""Isolated AI Toolkit trigger/dropout compatibility at the training loader boundary."""
from contextlib import contextmanager
from functools import partial
from kohakumoss_data.dataset import MossDataset
from kohakumoss_common.log import get_logger

_original_text_online = MossDataset._text_online
_reported_cache_hit = False
_reported_reg_drop = False


def regularization_mask(dataset, batch, flags):
    return None if not flags else [flags[int(dataset.catalog.source[row])] for row in batch.ids.tolist()]


def replacement_mask(batch, regularization=None):
    global _reported_reg_drop
    dropped = batch.text_drop.tolist()
    regularization = regularization if regularization is not None else getattr(batch, 'aitk_regularization', None)
    if regularization is None:
        return dropped
    if len(regularization) != len(dropped):
        raise ValueError('Regularization mask does not match the caption batch')
    if not _reported_reg_drop and any(a and b for a, b in zip(dropped, regularization, strict=True)):
        get_logger(__name__).info('Regularization caption dropout remains blank')
        _reported_reg_drop = True
    return [drop and not reg for drop, reg in zip(dropped, regularization, strict=True)]


def triggers_for_batch(dataset, batch, trigger, dataset_triggers=None):
    if dataset_triggers is None:
        return [trigger] * len(batch.text_drop)
    if dataset is None:
        raise ValueError('Dataset-specific trigger preservation requires source information')
    return [dataset_triggers[int(dataset.catalog.source[row])] for row in batch.ids.tolist()]


def cached_trigger_online(dataset, batch, captions, trigger, next_online=None, regularization_flags=None, dataset_triggers=None):
    global _reported_cache_hit
    replaces = replacement_mask(batch, regularization_mask(dataset, batch, regularization_flags))
    triggers = triggers_for_batch(dataset, batch, trigger, dataset_triggers)
    replaces = [use and bool(value) for use,value in zip(replaces,triggers,strict=True)]
    captions = [value if use else prompt for prompt, value, use in zip(captions, triggers, replaces, strict=True)]
    if any(replaces):
        batch.aitk_caption_dropped=batch.text_drop.clone()
        batch.text_drop = batch.text_drop & ~batch.text_drop.new_tensor(replaces)
    result = (next_online or _original_text_online)(dataset, batch, captions)
    if getattr(batch, 'text', None) is not None and not _reported_cache_hit:
        get_logger(__name__).info('Trigger-preserving dropout is using cached caption embeddings')
        _reported_cache_hit = True
    return result


def preserve_trigger(batch, trigger):
    """Replace dropped captions before Kohaku's optional text encode-ahead stage."""
    replaces = replacement_mask(batch)
    triggers = getattr(batch, 'aitk_triggers', None)
    if triggers is None:
        triggers = [trigger] * len(replaces)
    if len(triggers) != len(replaces):
        raise ValueError('Dataset trigger count does not match the caption batch')
    replaces = [use and bool(value) for use,value in zip(replaces,triggers,strict=True)]
    if not any(replaces):
        return batch
    if batch.prompts is None or batch.text is not None:
        raise ValueError('Preserving a dropped trigger requires live prompt encoding')
    batch.aitk_caption_dropped=batch.text_drop.clone()
    batch.prompts = [value if use else prompt for prompt, value, use in zip(batch.prompts, triggers, replaces, strict=True)]
    batch.text_drop = batch.text_drop & ~batch.text_drop.new_tensor(replaces)
    return batch


class TriggerLoader:
    def __init__(self, loader, trigger):
        self.loader, self.trigger = loader, trigger

    def __iter__(self):
        for batch in self.loader:
            yield preserve_trigger(batch, self.trigger)

    def __getattr__(self, name):
        return getattr(self.loader, name)


@contextmanager
def trigger_dropout(entry, trigger, cached=False, regularization_flags=None, dataset_triggers=None):
    if not trigger and not any(dataset_triggers or ()):
        yield
        return
    if cached:
        original_online = MossDataset._text_online
        MossDataset._text_online = partial(cached_trigger_online, trigger=trigger, next_online=original_online,
                                           regularization_flags=regularization_flags, dataset_triggers=dataset_triggers)
        try:
            yield
        finally:
            MossDataset._text_online = original_online
        return
    original, materialize = entry._inputs, MossDataset.materialize

    def annotate(self, index, rank=0, world=1):
        batch = materialize(self, index, rank, world)
        batch.aitk_regularization = regularization_mask(self, batch, regularization_flags)
        if dataset_triggers is not None:
            batch.aitk_triggers = triggers_for_batch(self, batch, trigger, dataset_triggers)
        return batch

    def inputs(k, built, device, loader, writer):
        return original(k, built, device, TriggerLoader(loader, trigger), writer)

    entry._inputs = inputs
    if regularization_flags or dataset_triggers is not None:
        MossDataset.materialize = annotate
    try:
        yield
    finally:
        entry._inputs = original
        MossDataset.materialize = materialize
