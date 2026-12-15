"""Opt-in per-source edit-reference caching for Kohaku's single worker."""
from contextlib import contextmanager
from functools import partial

import torch
from kohakumoss.training.step import DeviceBatcher
from kohakumoss_data.cache.writer import CacheWriter
from kohakumoss_data.dataset import MossDataset
from kohakumoss_common.log import get_logger
from skins.dataset_dropout import datasets_of


class _SkipReferenceKey(str):
    """Keep key-list positions aligned without performing a cache lookup."""


_SKIP = _SkipReferenceKey('disabled-reference')


class _ReferenceCacheView:
    def __init__(self, cache):
        self.cache = cache

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, 'cache'), name)

    def get(self, key):
        return None if isinstance(key, _SkipReferenceKey) else self.cache.get(key)


def _sizes(hw):
    return [int(h) * int(w) for h, w in hw.tolist()]


def reference_jobs(hb, latents):
    sizes = _sizes(hb.hw)
    keys = hb.reference_latent_keys
    if len(keys) != len(sizes) or latents.shape[0] != sum(sizes):
        raise ValueError('Edit reference keys and full grids do not match')
    return [('latent', key, part) for key, part in zip(keys, latents.split(sizes, 0))
            if not isinstance(key, _SkipReferenceKey)]


def round_references(full, hw, keys, as_cached):
    sizes = _sizes(hw)
    if len(keys) != len(sizes) or full.shape[0] != sum(sizes):
        raise ValueError('Edit reference precision policy and full grids do not match')
    enabled = [not isinstance(key, _SkipReferenceKey) for key in keys]
    if not any(enabled):
        return full
    rounded = as_cached(full, hw)
    if all(enabled):
        return rounded
    return torch.cat([low if active else raw for raw, low, active in
                      zip(full.split(sizes, 0), rounded.split(sizes, 0), enabled)], 0)


def reference_key(dataset, item, flags):
    """Per-source reference policy that is serializable with a spawned dataset."""
    source = int(dataset.catalog.source[item.row_id])
    return MossDataset.reference_latent_key(dataset, item) if flags[source] else _SKIP


@contextmanager
def mixed_edit_reference_cache(entry, flags, enabled):
    if not enabled or not flags:
        yield
        return
    old_inputs = entry._inputs
    old_write = CacheWriter.references
    old_batch = DeviceBatcher.__call__
    views = []

    def inputs(k, built, device, loader, writer):
        for dataset in datasets_of(loader.dataset):
            current = dataset.latents
            if not isinstance(current, _ReferenceCacheView):
                views.append((dataset, current, dataset.__dict__.get("reference_latent_key")))
                dataset.latents = _ReferenceCacheView(current)
                dataset.reference_latent_key = partial(reference_key, dataset, flags=tuple(flags))
        return old_inputs(k, built, device, loader, writer)

    def ref_write(self, hb, latents):
        keys = hb.reference_latent_keys or ()
        if not any(isinstance(key, _SkipReferenceKey) for key in keys):
            return old_write(self, hb, latents)
        if 'latent' not in self._paths:
            return
        self.raise_error()
        jobs = reference_jobs(hb, latents)
        if not getattr(self, '_aitk_ref_policy_reported', False):
            get_logger(__name__).info(f'Writing edit reference cache for {len(jobs)} of {len(keys)} samples in this batch')
            self._aitk_ref_policy_reported = True
        if jobs:
            self._queue.put(self._to_host(jobs))

    def convert(self, hb):
        keys = hb.reference_latent_keys or ()
        original_round = self.reference_round
        if original_round is None or not any(isinstance(key, _SkipReferenceKey) for key in keys):
            return old_batch(self, hb)
        self.reference_round = lambda full, hw: round_references(full, hw, keys, original_round)
        try:
            return old_batch(self, hb)
        finally:
            self.reference_round = original_round

    entry._inputs = inputs
    CacheWriter.references = ref_write
    DeviceBatcher.__call__ = convert
    try:
        yield
    finally:
        entry._inputs = old_inputs
        CacheWriter.references = old_write
        DeviceBatcher.__call__ = old_batch
        for dataset, cache, old_key in reversed(views):
            dataset.latents = cache
            if old_key is None:
                del dataset.reference_latent_key
            else:
                dataset.reference_latent_key = old_key
