
"""Shared NaFlex image feature loss for stock v4 and opt-in intended v5."""
import math
import torch
from torch.nn import functional as F

def latent_reconstruction(pred, noisy, sigma, *, velocity=None, next_sigma=None):
    s=sigma.detach().float().reshape(())
    z=noisy.detach().float()
    if next_sigma is None:
        if velocity is not None:
            raise ValueError('v5 recovery also needs the sigma 50 slots ahead')
        return z-s.clamp_min(.001)*pred.float()
    if velocity is None:
        raise ValueError('v5 needs the sampled target velocity to recover the original noise')
    following=next_sigma.detach().float().reshape(())
    with torch.no_grad():
        # z=(1-s)*clean+s*noise and velocity=noise-clean.
        sampled_noise=z+(1-s)*velocity.detach().float()
    return (z+(following-s)*pred.float()-following*sampled_noise)/(1-following)

def target_size(h,w,patch=16,budget=1024):
    if min(h,w,patch,budget)<1:
        raise ValueError('NaFlex image geometry must be positive')
    def snap(scale):
        return max(1,math.ceil(h*scale/patch)),max(1,math.ceil(w*scale/patch))
    a,b=snap(1.)
    if a*b>budget:
        lo,hi=0.,1.
        for _ in range(28):
            m=(lo+hi)*.5
            a,b=snap(m)
            if a*b<=budget:
                lo=m
            else:
                hi=m
        a,b=snap(lo)
    return a*patch,b*patch

def vision_inputs(rgb, *, patch=16, budget=1024):
    if rgb.ndim!=4 or rgb.shape[1]!=3:
        raise ValueError('NaFlex expects an NCHW RGB batch')
    h,w=target_size(*rgb.shape[-2:],patch,budget)
    if rgb.shape[-2:]!=(h,w):
        rgb=F.interpolate(rgb,size=(h,w),mode='bilinear',align_corners=False)
    # Preserve the channel-first patch ordering in stock v4.
    patches=F.unfold(rgb,kernel_size=patch,stride=patch).transpose(1,2).contiguous()
    return dict(pixel_values=patches,
                pixel_attention_mask=torch.ones(patches.shape[:2],dtype=torch.long,device=rgb.device),
                spatial_shapes=torch.tensor((h//patch,w//patch),dtype=torch.int32,device=rgb.device)
                    .expand(rgb.shape[0],2).contiguous())

def features(model,pixels,mean,std,*,patch=16,budget=1024):
    dtype=next(model.parameters()).dtype
    x=((pixels.float()+1)*.5).clamp(0.,1.)
    mu=x.new_tensor(mean).view(1,3,1,1)
    sd=x.new_tensor(std).view(1,3,1,1)
    data=vision_inputs(((x-mu)/sd).to(dtype),patch=patch,budget=budget)
    return model(**data,output_hidden_states=True).hidden_states[-2]

def loss(model,decoder,pred,noisy,original,sigma,hw,mean,std,*,velocity=None,next_sigma=None,patch=16,budget=1024):
    h,w=map(int,hw)
    if h*w!=len(pred):
        raise ValueError('NaFlex requires a complete MOSS latent grid')
    restored=latent_reconstruction(pred,noisy,sigma,velocity=velocity,next_sigma=next_sigma)
    image=decoder(restored.T.reshape(1,-1,h,w))
    if not image.requires_grad or image.shape!=original.shape:
        raise ValueError('NaFlex requires a differentiable decode and its matching target crop')
    with torch.no_grad():
        target=features(model,original,mean,std,patch=patch,budget=budget)
    got=features(model,image,mean,std,patch=patch,budget=budget)
    return F.mse_loss(got.float(),target.float())


def linear_recovery_sigma(sigma):
    # The guarded linear grid has 1000 scheduled samples and a terminal zero.
    slot=(1000.-1000.*sigma.detach().float()).round().to(torch.int64).clamp(0,1000)
    return (950-slot).clamp_min(0).float()/1000.


def load_local_naflex(weights,device):
    import json
    from pathlib import Path
    from safetensors.torch import load_file
    from transformers import Siglip2VisionConfig, Siglip2VisionModel
    weights=Path(weights)
    raw=json.loads(weights.with_name('config.json').read_text(encoding='utf-8'))
    vision=raw.get('vision_config',raw)
    if any(vision.get(k,16 if k=="patch_size" else None)!=v for k,v in dict(patch_size=16,hidden_size=1152,
            num_hidden_layers=27,num_attention_heads=16).items()):
        raise ValueError('Expected the SigLIP2 SO400M patch-16 NaFlex vision architecture')
    processor=json.loads(weights.with_name('preprocessor_config.json').read_text(encoding='utf-8'))
    mean,std=processor['image_mean'],processor['image_std']
    if mean!=[.5]*3 or std!=[.5]*3 or processor.get('patch_size')!=16:
        raise ValueError('Unexpected NaFlex normalization or patch size')
    model=Siglip2VisionModel(Siglip2VisionConfig(**vision))
    state=load_file(str(weights),device='cpu')
    expected=set(model.state_dict())
    if set(state)!=expected and all(k.startswith("vision_model.") for k in state):
        stripped={k.removeprefix("vision_model."):v for k,v in state.items()}
        if set(stripped)==expected:
            state=stripped
    if set(state)!=expected:
        raise ValueError("SigLIP2 vision tensor names do not match this installed model")
    model.load_state_dict(state,strict=True)
    return model.eval().requires_grad_(False).to(device=device,dtype=torch.bfloat16),mean,std
