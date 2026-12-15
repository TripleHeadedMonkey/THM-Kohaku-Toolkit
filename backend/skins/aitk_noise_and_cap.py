"""AI Toolkit training noise choices and loss ceiling."""
from contextlib import contextmanager
from dataclasses import replace

import torch


def adjust_noise(clean,eps,bounds,candidates,offset,generator):
    if abs(candidates)>1:
        chunks=[]
        for a,b in zip(bounds,bounds[1:]):
            signal,raw=clean[a:b],eps[a:b]
            direction=signal/torch.linalg.vector_norm(signal,dim=0,keepdim=True).clamp_min(1e-8)
            current=(raw*direction).sum(dim=0,keepdim=True)
            alternatives=torch.randn((raw.shape[-1],abs(candidates)),generator=generator,device=eps.device)
            picked=alternatives.amax(dim=-1)
            if candidates<0:
                picked=-picked
            chunks.append(raw+(picked-current)*direction)
        return torch.cat(chunks,dim=0)
    if offset:
        one_per_image=torch.randn((len(bounds)-1,eps.shape[-1]),generator=generator,device=eps.device)
        chunks=[eps[a:b]+offset*one_per_image[i] for i,(a,b) in enumerate(zip(bounds,bounds[1:]))]
        return torch.cat(chunks,dim=0)
    return eps


@contextmanager
def noise_and_cap(noise_config,loss_cap):
    if not noise_config and not loss_cap:
        yield
        return
    from kohakumoss.training.step import TrainStep
    from kohakumoss.diffusion.objective import noise_latents
    from kohakumoss_common.log import get_logger
    old_noise,old_call=TrainStep.noise,TrainStep.__call__
    log=get_logger(__name__)
    def noise(self,batch,step):
        prepared=old_noise(self,batch,step)
        if not noise_config:
            return prepared
        clean=batch.latents.float()
        base=prepared.target.float()+clean
        bounds=batch.seq.cu_img.detach().cpu().tolist()
        adjusted=adjust_noise(clean,base,bounds,noise_config['candidates'],noise_config['offset'],self.noise_gen)
        prepared.z,prepared.target=noise_latents(clean,adjusted,prepared.sigma,prepared.seq)
        return prepared
    def call(self,batch,denom,step=0):
        result=old_call(self,batch,denom,step)
        if not loss_cap:
            return result
        ceiling,debug=loss_cap['value'],loss_cap['debug']
        if debug and result.loss.detach().item()>ceiling:
            log.info(f'Training loss {result.loss.detach().item():.5g} clipped to {ceiling:g} at step {step+1}')
        return replace(result,loss=result.loss.clamp(max=ceiling))
    TrainStep.noise,TrainStep.__call__=noise,call
    try:
        yield
    finally:
        TrainStep.noise,TrainStep.__call__=old_noise,old_call
