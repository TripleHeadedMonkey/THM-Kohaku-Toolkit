"""Stock v9 Sapiens2 perceptual term, limited to a single MOSS image."""
from math import isqrt
import torch
from torch.nn import functional as F

def sapiens_v9_pixels(rgb, dtype, max_area=1024**2, patch=16):
    if rgb.ndim!=4 or tuple(rgb.shape[:2])!=(1,3):
        raise ValueError("V9 expects a single NCHW RGB crop")
    x=((rgb+1)*.5).to(dtype)
    mean=x.new_tensor((.485,.456,.406)).view(1,3,1,1)
    std=x.new_tensor((.229,.224,.225)).view(1,3,1,1)
    x=(x-mean)/std
    h,w=x.shape[-2:]
    if h*w>max_area:
        target_h=isqrt(h*max_area//w)
        target_w=isqrt(w*max_area//h)
    else:
        target_h,target_w=h,w
    out=(target_h//patch*patch,target_w//patch*patch)
    if not all(out):
        raise ValueError("V9 requires at least one patch along each axis")
    if out!=(h,w):
        x=F.interpolate(x,size=out,mode="bilinear",align_corners=False)
    return x

def sapiens_v9_loss(features, decode, pred, noisy, target, sigma, hw, *, dtype=torch.bfloat16):
    h,w=map(int,hw)
    if pred.ndim!=2 or pred.shape!=noisy.shape or len(pred)!=h*w or sigma.numel()!=1:
        raise ValueError("V9 needs a single complete MOSS latent grid and scalar sigma")
    s=sigma.detach().float().reshape(())
    z=(noisy.detach().float()-s*pred.float()).T.reshape(1,-1,h,w)
    image=decode(z)
    if image.shape!=target.shape or not image.requires_grad:
        raise ValueError("V9 requires a differentiable decode and matching target crop")
    with torch.no_grad():
        ref=features(sapiens_v9_pixels(target,dtype))
    feat=features(sapiens_v9_pixels(image,dtype))
    if feat.ndim!=3 or feat.shape!=ref.shape or feat.shape[0]!=1:
        raise ValueError("V9 expects one matching raw Sapiens2 token sequence")
    return (feat.float()-ref.detach().float()).square().mean()*s.clamp_min(.01).reciprocal().square()


MODEL_SHA256='c4b6314b95ed983ef620d5e952e06d24391151cfbdd793f74e1b212a8127dea6'

def load_sapiens2(weights,device,*,dtype=torch.bfloat16):
    from pathlib import Path
    from transformers import Sapiens2Config, Sapiens2Model
    p=Path(weights).resolve(strict=True)
    if p.name!='model.safetensors':
        raise ValueError("Use the local Meta Sapiens2 model.safetensors")
    config=Sapiens2Config.from_pretrained(str(p.parent),local_files_only=True)
    dims=(config.hidden_size,config.num_hidden_layers,config.num_attention_heads,
          config.num_register_tokens,config.patch_size,tuple(config.image_size))
    if dims!=(1536,40,24,8,16,(1024,768)):
        raise ValueError("V9 needs the Meta Sapiens2 1B pretrained backbone")
    net,info=Sapiens2Model.from_pretrained(str(p.parent),config=config,local_files_only=True,
                                          dtype=dtype,output_loading_info=True)
    if any(info.values()):
        raise ValueError(f"Sapiens2 weights did not match the verified backbone: {info}")
    return net.eval().requires_grad_(False).to(device=device)
