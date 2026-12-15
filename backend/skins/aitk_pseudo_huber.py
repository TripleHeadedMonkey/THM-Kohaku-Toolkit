"""AI Toolkit’s c=.01 pseudo-Huber, not Kohaku’s piecewise exact Huber."""
import torch
from kohakumoss.diffusion.objective import LOSSES


class ToolkitPseudoHuber:
    def __init__(self, token_mse, masked=False):
        self.masked = masked

    def __call__(self, pred, target, segments, weights, mask):
        delta = pred.float() - target.float()
        c = .01
        err = (torch.sqrt(delta.square() + c*c) - c).mean(-1)
        w = weights.float().index_select(0, segments)
        if self.masked:
            if mask is None:
                raise ValueError('Pseudo-Huber with dataset masks requires one mask value per image token')
            w = w * mask.float()
        return (err * w).sum(dtype=torch.float32)


LOSSES.add('aitk_pseudo_huber', ToolkitPseudoHuber)
