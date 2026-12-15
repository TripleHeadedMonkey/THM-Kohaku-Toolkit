"""AI Toolkit differential preservation using Kohaku's DOP forward machinery."""
from contextlib import contextmanager
from functools import partial
from types import MethodType

import torch
from kohakumoss_data.dataset import MossDataset
from kohakumoss_common.log import get_logger
from skins.trigger_dropout import triggers_for_batch

_original_text_online = MossDataset._text_online
_reported_cache_hit = False
_reported_dropout = False


def text_online_with_prompts(dataset, batch, captions):
    global _reported_cache_hit
    batch.aitk_raw_prompts = list(captions)
    result = _original_text_online(dataset, batch, captions)
    if batch.text is not None and not _reported_cache_hit:
        get_logger(__name__).info('Differential preservation is using cached caption embeddings')
        _reported_cache_hit = True
    return result


def add_dop_prompts(batch, trigger, replacement):
    global _reported_dropout
    prompts = batch.prompts if batch.prompts is not None else getattr(batch, 'aitk_raw_prompts', None)
    if prompts is None:
        raise ValueError('Differential preservation requires original captions alongside cached embeddings')
    if any(not prompt for prompt in prompts) and not _reported_dropout:
        get_logger(__name__).info('Differential preservation received a dropped blank caption')
        _reported_dropout = True
    per_row = getattr(batch, 'aitk_dop_triggers', None)
    if per_row is None:
        per_row = [trigger] * len(prompts)
    batch.dop_prompts = [prompt.replace(token, replacement) if token else prompt
                         for prompt, token in zip(prompts, per_row, strict=True)]
    batch.dop_hits = torch.ones(len(prompts), dtype=torch.float32)
    return batch


class DopLoader:
    def __init__(self, loader, trigger, replacement):
        self.loader, self.trigger, self.replacement = loader, trigger, replacement

    def __iter__(self):
        for batch in self.loader:
            yield add_dop_prompts(batch, self.trigger, self.replacement)

    def __getattr__(self, name):
        return getattr(self.loader, name)


def capture_worker_dop(dataset, batch, captions, *, fill_text, trigger, dataset_triggers):
    batch.aitk_raw_prompts = list(captions)
    if dataset_triggers is not None:
        batch.aitk_dop_triggers = triggers_for_batch(dataset, batch, trigger, dataset_triggers)
    return fill_text(dataset, batch, captions)


@contextmanager
def aitk_dop(entry, trigger='', replacement='', cached=False, dataset_triggers=None, workers=False):
    if not trigger:
        yield
        return
    from kohakumoss.training.step import TrainStep
    original_inputs, original_prepare, original_dop = entry._inputs, TrainStep.prepare, TrainStep.dop_loss
    original_online, original_materialize = MossDataset._text_online, MossDataset.materialize

    def materialize(dataset, index, rank=0, world=1):
        batch = original_materialize(dataset, index, rank, world)
        batch.aitk_dop_triggers = triggers_for_batch(dataset, batch, trigger, dataset_triggers)
        return batch

    if not workers:
        if dataset_triggers is not None:
            MossDataset.materialize = materialize
        if cached:
            MossDataset._text_online = text_online_with_prompts

    def inputs(k, built, device, loader, writer):
        if workers:
            from skins.dataset_dropout import datasets_of
            for dataset in datasets_of(loader.dataset):
                inner = dataset._fill_text
                # If the outer worker caption policy already installed dropout
                # preservation, record the prompts it actually sends for encoding.
                from skins.trigger_dropout import cached_trigger_online
                if isinstance(inner, partial) and inner.func is cached_trigger_online:
                    fill_text = inner.keywords["next_online"]
                    inner.keywords["next_online"] = partial(
                        capture_worker_dop, fill_text=fill_text, trigger=trigger, dataset_triggers=dataset_triggers)
                else:
                    dataset._fill_text = partial(
                        capture_worker_dop, fill_text=inner, trigger=trigger, dataset_triggers=dataset_triggers)
        return original_inputs(k, built, device, DopLoader(loader, trigger, replacement), writer)

    def prepare(self, batch, step):
        prepared = original_prepare(self, batch, step)
        if self.dop_weight:
            self._aitk_dop_prepared = prepared
        return prepared

    def dop(self, batch, step, denom):
        prepared = getattr(self, '_aitk_dop_prepared', None)
        if prepared is None:
            raise RuntimeError('Differential preservation has no matching training input')
        self._aitk_dop_prepared = None
        had_override = 'noise' in self.__dict__
        previous = self.__dict__.get('noise')
        self.noise = MethodType(lambda _self, _batch, _step: prepared, self)
        try:
            return original_dop(self, batch, step, denom)
        finally:
            if had_override:
                self.noise = previous
            else:
                del self.noise

    entry._inputs, TrainStep.prepare, TrainStep.dop_loss = inputs, prepare, dop
    try:
        yield
    finally:
        entry._inputs, TrainStep.prepare, TrainStep.dop_loss = original_inputs, original_prepare, original_dop
        MossDataset._text_online, MossDataset.materialize = original_online, original_materialize
