"""Explicit clean-latent training for nonquadratic AI Toolkit objectives."""
from contextlib import contextmanager
import torch


def reconstruct_x0(pred, noisy, sigma, segments):
    actual=sigma.float().clamp_min(.001)
    per_token=actual.index_select(0, segments).unsqueeze(-1)
    return noisy.float() - per_token * pred.float(), actual


@contextmanager
def aitk_x0_loss(config):
    if config is None:
        yield
        return
    from kohakumoss.training.step import TrainStep
    from kohakumoss_common.log import get_logger
    old_noise, old_loss=TrainStep.noise,TrainStep.loss
    reported=False

    def noise(self,batch,step):
        p=old_noise(self,batch,step)
        p.aitk_x0_clean=batch.latents.detach()
        return p

    def loss(self,pred,p,denom):
        nonlocal reported
        if p.mask is not None or p.seq.batch!=1:
            raise ValueError("Explicit clean-latent loss requires one unmasked Base image")
        x0,sigma=reconstruct_x0(pred,p.z,p.sigma,p.seq.seg_img)
        weight=p.weight.float()
        if config["equalize"]:
            weight=weight/sigma.clamp_min(.01).square()
        value=self.normalizer(self.loss_fn(x0,p.aitk_x0_clean,p.seq.seg_img,weight,None),denom)
        if not reported:
            get_logger(__name__).info(f"AI Toolkit explicit clean-latent {config['loss']}: {value.detach().item():.6g}; velocity weighting={config['equalize']}")
            reported=True
        return value

    TrainStep.noise,TrainStep.loss=noise,loss
    try:
        yield
    finally:
        TrainStep.noise,TrainStep.loss=old_noise,old_loss
