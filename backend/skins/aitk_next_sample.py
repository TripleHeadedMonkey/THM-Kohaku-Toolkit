"""Train at the next noise level after a detached live-model Euler step."""
from contextlib import contextmanager

import torch
from kohakumoss.diffusion.timestep.shift import shift_sigma


def next_sample_step(clean,image,sigma,velocity,segments,table):
    schedule=table.to(sigma.device)
    indices=torch.searchsorted(-schedule,-sigma.contiguous()).clamp(max=len(schedule)-2)
    following=schedule.index_select(0,indices+1)
    delta=(following-sigma).index_select(0,segments).unsqueeze(-1)
    stepped=image.float()+delta*velocity.float()
    per_image=following.index_select(0,segments).unsqueeze(-1)
    next_noise=(stepped-(1.-per_image)*clean.float())/per_image
    return stepped,following,next_noise-clean


@contextmanager
def train_next_sample(options):
    if not options:
        yield
        return
    from kohakumoss.training.step import TrainStep
    old=TrainStep.noise
    table=shift_sigma(torch.linspace(1.,.001,options['steps']),options['shift'])
    def noise(self,batch,step):
        prepared=old(self,batch,step)
        self.pre_forward(prepared.sigma,prepared.seq,step)
        with torch.no_grad(),self.autocast():
            prediction=self._predict(prepared)
        prepared.z,prepared.sigma,prepared.target=next_sample_step(
            batch.latents,prepared.z,prepared.sigma,prediction,prepared.seq.seg_img,table)
        prepared.weight=self.weighting(prepared.sigma,batch.weight.float())
        return prepared
    TrainStep.noise=noise
    try:
        yield
    finally:
        TrainStep.noise=old
