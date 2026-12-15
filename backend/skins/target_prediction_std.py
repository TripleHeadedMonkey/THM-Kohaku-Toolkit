"""AI Toolkit per-channel prediction standard-deviation loss for packed MOSS."""
from contextlib import contextmanager

import torch


def prediction_std_loss(pred, seq, target):
    lengths = [int(h)*int(w) for h,w in seq.hw.detach().cpu().tolist()]
    if not lengths or min(lengths)<2 or sum(lengths)!=len(pred):
        raise ValueError('Prediction standard-deviation loss needs complete image grids with at least two tokens')
    return torch.stack([(x.float().std(dim=0,correction=1)-target).abs().mean()
                        for x in pred.split(lengths)]).mean()


@contextmanager
def target_prediction_std(target):
    if target is None:
        yield
        return
    from kohakumoss.training.step import TrainStep
    from kohakumoss_common.log import get_logger
    old = TrainStep.loss
    reported = False
    def loss(self,pred,p,denom):
        nonlocal reported
        if p.mask is not None:
            raise ValueError('Prediction standard-deviation loss is not verified with masks')
        extra = prediction_std_loss(pred,p.seq,target)
        if not reported:
            get_logger(__name__).info(f'AI Toolkit target prediction std {target:g}: penalty {extra.detach().item():.6g}')
            reported = True
        return old(self,pred,p,denom)+extra
    TrainStep.loss=loss
    try:
        yield
    finally:
        TrainStep.loss=old
