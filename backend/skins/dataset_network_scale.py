"""Per-dataset adapter residual scaling for the batch-one MOSS profile."""
from contextlib import contextmanager
from math import isfinite

from kohakumoss.training.step import TrainStep
from kohakumoss_common.log import get_logger


class SourceScaledBatcher:
    def __init__(self, batcher, catalog, scales):
        self.batcher = batcher
        self.catalog = catalog
        self.scales = tuple(scales)

    def __getattr__(self, name):
        return getattr(self.batcher, name)

    def __call__(self, host):
        if host.ids.numel() != 1:
            raise ValueError('Per-source network weight requires one sample per training batch')
        source = int(self.catalog.source[int(host.ids.item())])
        batch = self.batcher(host)
        batch.aitk_network_scale = self.scales[source]
        batch.aitk_network_source = source
        return batch


@contextmanager
def dataset_network_scale(entry, scales, packed=False):
    if packed and scales:
        from skins.packed_network_scale import packed_dataset_network_scale
        with packed_dataset_network_scale(entry, scales):
            yield
        return
    if not scales:
        yield
        return
    original_inputs = entry._inputs
    original_step = TrainStep.__call__
    active = None
    seen = set()

    def inputs(k, built, device, loader, writer):
        nonlocal active
        if active is not None:
            raise ValueError('Per-source network weight supports one active training loader')
        actual_loader, batcher = original_inputs(k, built, device, loader, writer)
        adapter = built.trainable
        if not callable(getattr(adapter, 'set_multiplier', None)) or not hasattr(adapter, 'multiplier'):
            raise ValueError('Per-source network weight requires a scalar-adjustable transformer adapter')
        prior = float(adapter.multiplier)
        end_step = adapter.end_step
        own_end = 'end_step' in vars(adapter)
        active = adapter, prior, end_step, own_end

        def end():
            try:
                return end_step()
            finally:
                if adapter.multiplier != prior:
                    adapter.set_multiplier(prior)

        adapter.end_step = end
        return actual_loader, SourceScaledBatcher(batcher, loader.dataset.catalog, scales)

    def step(self, batch, denom, *args, **kwargs):
        scale = getattr(batch, 'aitk_network_scale', None)
        if scale is not None:
            if active is None or self.composite or self.caption_priority is not None:
                raise ValueError('Per-source network weight does not support composite training')
            adapter, prior, _, _ = active
            value = prior * scale
            if not isfinite(value) or value == 0.:
                raise ValueError('Per-source network weight requires a nonzero finite scale')
            if adapter.multiplier != value:
                adapter.set_multiplier(value)
            source = batch.aitk_network_source
            if source not in seen:
                get_logger(__name__).info(f'Adapter residual scale for dataset {source}: {value}')
                seen.add(source)
        return original_step(self, batch, denom, *args, **kwargs)

    entry._inputs = inputs
    TrainStep.__call__ = step
    try:
        yield
    finally:
        entry._inputs = original_inputs
        TrainStep.__call__ = original_step
        if active is not None:
            adapter, prior, end_step, own_end = active
            if own_end:
                adapter.end_step = end_step
            else:
                del adapter.end_step
            if adapter.multiplier != prior:
                adapter.set_multiplier(prior)
