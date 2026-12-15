"""Packed MOSS LoRA residual scaling by the native token axis of each target."""
from contextlib import contextmanager

import torch
from kohakumoss.adapters.train.scope import rebind_owner
from kohakumoss.adapters.train.tlora import axis_of
from kohakumoss.training.step import TrainStep
from kohakumoss_common.log import get_logger


def weights_by_axis(scales, seq, device):
    weights = torch.as_tensor(scales, device=device, dtype=torch.float32)
    if weights.numel() != seq.batch:
        raise ValueError('Network scale count does not match the packed batch')
    return {'sample':weights, 'image':weights.index_select(0, seq.seg_img.long()),
            'text':weights.index_select(0, seq.seg_txt.long()),
            'joint':weights.index_select(0, seq.seg_joint.long())}


def scale_residual(base, delta, weights, axis):
    if delta.ndim == 0 or delta.shape[0] != weights.numel():
        raise ValueError(f'Packed LoRA {axis} axis does not match its residual rows')
    shape = (weights.numel(),) + (1,) * (delta.ndim - 1)
    return base + (delta * weights.to(dtype=delta.dtype).reshape(shape)).to(base.dtype)


class PackedSourceBatcher:
    def __init__(self, batcher, catalog, scales):
        self.batcher, self.catalog, self.scales = batcher, catalog, tuple(scales)

    def __getattr__(self, name):
        return getattr(self.batcher, name)

    def __call__(self, host):
        sources = [int(self.catalog.source[i]) for i in host.ids.tolist()]
        batch = self.batcher(host)
        batch.aitk_packed_scales = tuple(self.scales[i] for i in sources)
        batch.aitk_packed_sources = tuple(sources)
        return batch


def packed_forward(target, original, axis, state, multiplier):
    def forward(x):
        weights = state.get(axis)
        if weights is None:
            return original(x)
        lin = target.linear
        y = lin._impl(lin, x)
        delta = target.lyco.bypass_forward_diff(x, multiplier)
        return scale_residual(y, delta, weights, axis)
    return forward


@contextmanager
def packed_dataset_network_scale(entry, scales):
    old_inputs, old_step = entry._inputs, TrainStep.__call__
    state = {}
    restorations = []
    adapter = None
    original_end = None
    own_end = False
    seen = set()

    def inputs(k, built, device, loader, writer):
        nonlocal adapter, original_end, own_end
        if adapter is not None:
            raise ValueError('Packed LoRA scaling supports one active training loader')
        actual_loader, batcher = old_inputs(k, built, device, loader, writer)
        adapter = built.trainable
        if not getattr(adapter, 'targets', None) or getattr(adapter, 'norms', ()):
            raise ValueError('Packed weights require additive LoRA linear targets without norm adapters')
        for target in adapter.targets:
            if target.record.name != 'locon' or target.wd:
                raise ValueError('Packed weights require additive LoRA without DoRA')
            axis = axis_of(target.path)
            original = target.linear.forward
            restorations.append((target, original))
            target.linear.forward = packed_forward(target, original, axis, state, adapter.multiplier)
        rebind_owner(adapter.model)
        original_end = adapter.end_step
        own_end = 'end_step' in vars(adapter)

        def end():
            try:
                return original_end()
            finally:
                state.clear()

        adapter.end_step = end
        return actual_loader, PackedSourceBatcher(batcher, loader.dataset.catalog, scales)

    def step(self, batch, denom, *args, **kwargs):
        values = getattr(batch, 'aitk_packed_scales', None)
        if values is not None:
            if state or self.composite or self.caption_priority is not None:
                raise ValueError('Packed LoRA weights require one simple batch and backward at a time')
            state.update(weights_by_axis(values, batch.seq, batch.latents.device))
            sources = batch.aitk_packed_sources
            if sources not in seen:
                get_logger(__name__).info(f'Packed LoRA scales: sources={sources}, values={values}')
                seen.add(sources)
        return old_step(self, batch, denom, *args, **kwargs)

    entry._inputs, TrainStep.__call__ = inputs, step
    try:
        yield
    finally:
        entry._inputs, TrainStep.__call__ = old_inputs, old_step
        state.clear()
        for target, original in reversed(restorations):
            target.linear.forward = original
        if adapter is not None:
            if original_end is not None:
                if own_end:
                    adapter.end_step = original_end
                else:
                    del adapter.end_step
            if restorations:
                rebind_owner(adapter.model)
