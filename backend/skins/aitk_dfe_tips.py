
"""Stock DFE v7 feature metric for MOSS, using the local pinned TIPSv2 backbone."""
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

MODEL_SHA256 = '718757c7c816630bbe2a9ac9bdce4ee3ec22f2e1ddbb32c838ff569dc15f88a9'

def load_tips(weights, device, dtype=torch.bfloat16):
    from .vendor_tipsv2.tipsv2 import TIPSv2DPTModel
    model=TIPSv2DPTModel()
    # The pinned DPT asset already contains every vision and head tensor.
    state=load_file(str(weights),device='cpu')
    model.load_state_dict(state,strict=True)
    return model.eval().requires_grad_(False).to(device=device,dtype=dtype)

def features(model, image):
    x=((image.float()+1.)*.5).to(device=model.device,dtype=model.dtype)
    h,w=x.shape[-2:]
    scale=min(1.,math.sqrt((1024**2)/(h*w)))
    target_h=max(14,int(h*scale)//14*14)
    target_w=max(14,int(w*scale)//14*14)
    if (target_h,target_w)!=(h,w):
        x=F.interpolate(x,size=(target_h,target_w),mode='bilinear',align_corners=False)
    dpt=model._extract_intermediate(x)
    size=(target_h,target_w)
    return (torch.cat([r[1] for r in dpt],dim=1),
            model.depth_head(dpt,image_size=size),
            model.normals_head(dpt,image_size=size),
            model.segmentation_head(dpt,image_size=size))

def feature_loss(model,pixels,reference):
    if pixels.shape!=reference.shape:
        raise ValueError('TIPS perceptual loss requires matching decoded and target image shapes')
    with torch.no_grad():
        target=features(model,reference)
    a,b,c,d=features(model,pixels)
    return .25*(F.mse_loss(a.float(),target[0].float())+
                F.l1_loss(b.float(),target[1].float())+
                F.l1_loss(c.float(),target[2].float())+
                F.l1_loss(d.float(),target[3].float()))

def perceptual_tips(model,decoder,pred,noisy,original,sigma,hw):
    h,w=map(int,hw)
    if h*w!=len(pred):
        raise ValueError('TIPS perceptual loss requires a full image grid')
    z=(noisy.float()-sigma.float().reshape(())*pred.float()).transpose(0,1).reshape(1,-1,h,w)
    decoded=decoder(z)
    if not decoded.requires_grad:
        raise ValueError('TIPS perceptual loss needs the differentiable frozen VAE')
    return feature_loss(model,decoded,original)


def partial_step_pair(pred, noisy, target_velocity, sigma, step):
    # z_t=(1-t)*clean+t*noise, v=noise-clean, hence z_next=z_t+delta*v.
    with torch.no_grad():
        current=sigma.float().reshape(())
        following=(current-step).clamp_min(0.)
        delta=following-current
        target_next=noisy.float()+delta*target_velocity.float()
    return noisy.detach().float()+delta*pred.float(),target_next,following


def perceptual_tips_partial(model,decoder,pred,noisy,target_velocity,sigma,hw):
    h,w=map(int,hw)
    if h*w!=len(pred):
        raise ValueError('TIPS partial-step loss requires a full image grid')
    step=torch.rand_like(sigma.float().reshape(()))*.03+.02
    x,y,_=partial_step_pair(pred,noisy,target_velocity,sigma,step)
    grid=lambda t:t.transpose(0,1).reshape(1,-1,h,w)
    with torch.no_grad():
        target=decoder(grid(y))
    decoded=decoder(grid(x))
    if not decoded.requires_grad:
        raise ValueError('TIPS partial-step requires a differentiable frozen VAE')
    return 10.*feature_loss(model,decoded,target)
