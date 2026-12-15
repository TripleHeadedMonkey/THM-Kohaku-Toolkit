"""Per-dataset online latent-cache policy for Kohaku's native loader."""
from contextlib import contextmanager
from kohakumoss_data.dataset import MossDataset
from kohakumoss_data.cache.writer import CacheWriter
from kohakumoss_common.log import get_logger
from skins.dataset_dropout import datasets_of
from kohakumoss.training.step import OnlineLatents, gather_kept, _move
import torch


def mixed_online(dataset, batch, items):
    flags = [dataset.aitk_latent_cache_flags[int(dataset.catalog.source[it.row_id])] for it in items]
    batch.aitk_latent_cache_flags = flags
    keys = [dataset.latents.key(dataset.catalog[it.row_id], it) for it in items]
    batch.latent_keys = keys
    values = [dataset.latents.get(key) if enabled else None for key, enabled in zip(keys, flags)]
    seen = getattr(dataset, '_aitk_cache_reported', set())
    for enabled in set(flags):
        if enabled not in seen:
            get_logger(__name__).info(f'Per-dataset latent caching enabled={enabled}')
            seen.add(enabled)
    dataset._aitk_cache_reported = seen
    if flags and all(flags) and all(value is not None for value in values) and not getattr(dataset, '_aitk_hit_reported', False):
        get_logger(__name__).info('Per-dataset latent cache hit')
        dataset._aitk_hit_reported = True
    if any(value is None for value in values):
        dataset._latents_decode(batch, items)
    else:
        batch.latents = dataset._gather(values, batch.img_keep)


def mixed_jobs(writer, hb, latents):
    if hb.pixels is None or latents is None:
        return []
    full = (hb.hw[:, 0].long() * hb.hw[:, 1].long()).tolist()
    flags = getattr(hb, 'aitk_latent_cache_flags', None)
    if flags is None or len(flags) != len(full):
        raise ValueError('Missing per-dataset latent-cache policy on training batch')
    if not getattr(writer, '_aitk_mixed_reported', False):
        get_logger(__name__).info(f'Writing latent cache for {sum(flags)} of {len(flags)} samples in this batch')
        writer._aitk_mixed_reported = True
    keeps = hb.img_keep or [None] * len(full)
    if latents.shape[0] == sum(full):
        parts = latents.split(full, 0)
        return [('latent', key, part) for key, part, enabled in zip(hb.latent_keys, parts, flags) if enabled]
    sizes = [n if keep is None else int(keep.numel()) for n, keep in zip(full, keeps)]
    parts = latents.split(sizes, 0)
    return [('latent', key, part) for key, part, keep, enabled in zip(hb.latent_keys, parts, keeps, flags)
            if enabled and keep is None]


@torch.no_grad()
def mixed_encode(self, hb, device):
    """Round only opted-in latents to cache precision; keep other samples fresh."""
    flags = getattr(hb, 'aitk_latent_cache_flags', None)
    if flags is None:
        raise ValueError('Missing per-dataset latent-cache policy on training batch')
    if hb.latents is not None:
        from kohakumoss.training.step import _cached_latents
        return _cached_latents(hb, device)
    full = _move(self.source(hb.pixels, hb.hw), device)
    sizes = (hb.hw[:, 0].long() * hb.hw[:, 1].long()).tolist()
    if len(flags) != len(sizes):
        raise ValueError('Per-dataset latent-cache policy does not match batch size')
    if any(flags):
        cached = self.as_cached(full, hb.hw)
        kept_full = torch.cat([rounded if enabled else raw for raw, rounded, enabled in
                               zip(full.split(sizes, 0), cached.split(sizes, 0), flags)], 0)
    else:
        kept_full = full
    return gather_kept(kept_full, hb.hw, hb.img_keep), full


@contextmanager
def mixed_latent_cache(entry, flags):
    if not flags:
        yield
        return
    original_inputs, original_online, original_jobs, original_encode = entry._inputs, MossDataset._latents_online, CacheWriter._latent_jobs, OnlineLatents.__call__
    MossDataset._latents_online = mixed_online
    CacheWriter._latent_jobs = mixed_jobs
    OnlineLatents.__call__ = mixed_encode

    def inputs(k, built, device, loader, writer):
        for dataset in datasets_of(loader.dataset):
            dataset.aitk_latent_cache_flags = tuple(flags)
        return original_inputs(k, built, device, loader, writer)

    entry._inputs = inputs
    try:
        yield
    finally:
        entry._inputs, MossDataset._latents_online, CacheWriter._latent_jobs, OnlineLatents.__call__ = original_inputs, original_online, original_jobs, original_encode
