"""Packed MOSS implementation of AI Toolkit's orthonormal FFT magnitude loss."""
from contextlib import contextmanager
import torch


def fft_magnitude_loss(pred, noisy, clean, hw, sigma, equalize=False):
    h,w=map(int,hw)
    if pred.ndim!=2 or h*w!=len(pred) or pred.shape!=clean.shape or pred.shape!=noisy.shape:
        raise ValueError('FFT loss requires one complete MOSS latent grid')
    sigma=sigma.float().reshape(()).clamp_min(.001)
    def grid(x):
        return x.float().transpose(0,1).reshape(-1,h,w)
    predicted=grid(noisy)-sigma*grid(pred)
    target=grid(clean.detach())
    value=(torch.fft.rfft2(predicted,norm='ortho').abs()-torch.fft.rfft2(target,norm='ortho').abs()).square().mean()
    return value/sigma.clamp_min(.01).square() if equalize else value


@contextmanager
def aitk_fft_loss(config):
    if config is None:
        yield
        return
    from kohakumoss.training.step import TrainStep
    from kohakumoss_common.log import get_logger
    old_noise,old_loss=TrainStep.noise,TrainStep.loss
    reported=False
    def noise(self,batch,step):
        p=old_noise(self,batch,step)
        p.aitk_fft_clean=batch.latents.detach()
        return p
    def loss(self,pred,p,denom):
        nonlocal reported
        if p.mask is not None or p.seq.batch!=1:
            raise ValueError('FFT loss requires one unmasked Base image')
        extra=fft_magnitude_loss(pred,p.z,p.aitk_fft_clean,p.seq.hw[0].tolist(),p.sigma,config['equalize'])
        if not reported:
            get_logger(__name__).info(f'AI Toolkit FFT magnitude loss: {extra.detach().item():.6g} (velocity weighting={config["equalize"]})')
            reported=True
        return old_loss(self,pred,p,denom)+extra
    TrainStep.noise,TrainStep.loss=noise,loss
    try:
        yield
    finally:
        TrainStep.noise,TrainStep.loss=old_noise,old_loss
