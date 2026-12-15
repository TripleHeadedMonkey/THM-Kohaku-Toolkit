"""AI Toolkit's per-example loss scaling for ordinary packed image training."""
from contextlib import contextmanager
import torch


def per_example_weights(image_segments, weights):
    """Turn token sums into a mean of each sample's weighted token mean."""
    n = weights.numel()
    if n == 0:
        raise ValueError('Per-example loss needs at least one sample')
    counts = torch.bincount(image_segments.to(dtype=torch.int64), minlength=n)
    if counts.numel() != n or bool((counts == 0).any()):
        raise ValueError('Per-example loss needs a nonempty image segment for every sample')
    return weights / (counts.to(dtype=weights.dtype) * n)


@contextmanager
def per_example_loss(enabled, accumulation=1, *, dataset_masks=False):
    if not enabled:
        yield
        return
    if type(accumulation) is not int or accumulation < 1:
        raise ValueError('Loss accumulation must be positive')
    from kohakumoss.training.step import TrainStep
    original = TrainStep.loss

    def loss(self, pred, prepared, denom):
        if self.composite or self.caption_priority is not None or (prepared.mask is not None and not dataset_masks):
            raise ValueError('AI Toolkit per-example loss is not mapped for composite training')
        if self.normalizer.world_factor != 1:
            raise ValueError('AI Toolkit per-example loss requires one rank')
        weights = per_example_weights(prepared.seq.seg_img, prepared.weight.float())
        mask = prepared.mask
        if mask is not None:
            # Match AITK's whole-microbatch mask normalizer, then take
            # per-example means (including background pixels in their sizes).
            mask = mask.float()
            mean = mask.mean()
            # With an entirely blank zero-floor mask, contribute zero.
            mask = mask / torch.where(mean > 0., mean, torch.ones_like(mean))
        numerator = self.loss_fn(pred, prepared.target, prepared.seq.seg_img, weights, mask)
        # Average the per-microbatch means across native's fixed accumulation
        # group. Its token denominator would bias the larger grids.
        return self.normalizer(numerator, torch.full_like(denom, accumulation))

    TrainStep.loss = loss
    try:
        yield
    finally:
        TrainStep.loss = original
