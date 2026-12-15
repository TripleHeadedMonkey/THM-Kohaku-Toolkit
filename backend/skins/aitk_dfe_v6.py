"""Frozen DINOv3 v6 perceptual term for single-image MOSS Base."""
from math import isqrt
import torch
from torch.nn import functional as F
MODEL_SHA256='3e1d4d18b9bfa9f28fad8e9de6a783f1313532d3460efa4cd0b12521d81d1a4d'

def dino_v6_pixels(rgb, mean, std, *, patch=16, max_area=512**2):
    if rgb.ndim!=4 or tuple(rgb.shape[:2])!=(1,3):
        raise ValueError("V6 expects one NCHW RGB crop")
    x=((rgb+1)*.5).clamp(0,1)
    h,w=x.shape[-2:]
    a,b=(isqrt(h*max_area//w),isqrt(w*max_area//h)) if h*w>max_area else (h,w)
    out=(a//patch*patch,b//patch*patch)
    if not all(out):
        raise ValueError("V6 needs one patch along each axis")
    if out!=(h,w):
        x=F.interpolate(x,size=out,mode='bilinear',align_corners=False)
    return (x-mean.to(x))/std.to(x)

def dino_v6_items(pred,target,num_register_tokens):
    if pred.ndim!=3 or pred.shape!=target.shape or type(num_register_tokens) is not int or not 0<=num_register_tokens<pred.shape[1]-1:
        raise ValueError("Expected matching [batch, CLS + registers + patches, channels]")
    target=target.detach().float()
    pred=pred.float()
    start=1+num_register_tokens
    patch=(1-F.cosine_similarity(pred[:,start:],target[:,start:],dim=-1)).mean(1)
    cls=1-F.cosine_similarity(pred[:,0],target[:,0],dim=-1)
    return patch+.1*cls

def dino_v6_loss(net,mean,std,decode,pred,noisy,target,sigma,hw):
    h,w=map(int,hw)
    if pred.ndim!=2 or pred.shape!=noisy.shape or len(pred)!=h*w or sigma.numel()!=1:
        raise ValueError("V6 requires one complete MOSS latent grid")
    s=sigma.detach().float().reshape(()).clamp_min(.001)
    image=decode((noisy.detach().float()-s*pred.float()).T.reshape(1,-1,h,w))
    if image.shape!=target.shape or not image.requires_grad:
        raise ValueError("V6 needs a differentiable decode and matching target crop")
    def feats(x):
        return net(pixel_values=dino_v6_pixels(x,mean,std)).last_hidden_state
    with torch.no_grad():
        ref=feats(target.to(mean.dtype))
    return dino_v6_items(feats(image),ref,net.config.num_register_tokens).mean()

def load_dino_v6(weights,device,*,dtype=torch.bfloat16):
    import json
    from pathlib import Path
    from transformers import DINOv3ViTConfig,DINOv3ViTModel
    p=Path(weights).resolve(strict=True)
    if p.name!='model.safetensors':
        raise ValueError("Use the local Meta DINOv3 model.safetensors")
    cfg=DINOv3ViTConfig.from_pretrained(str(p.parent),local_files_only=True)
    dims=(cfg.hidden_size,cfg.num_hidden_layers,cfg.num_attention_heads,cfg.num_register_tokens,cfg.patch_size)
    if dims!=(1280,32,20,4,16):
        raise ValueError("V6 needs the Meta DINOv3 ViT-H+/16 backbone")
    preprocess=json.loads(p.with_name('preprocessor_config.json').read_text(encoding='utf-8'))
    if preprocess.get('do_normalize') is not True or preprocess.get('image_mean')!=[.485,.456,.406] or preprocess.get('image_std')!=[.229,.224,.225]:
        raise ValueError("Use the official DINOv3 normalization config")
    model,info=DINOv3ViTModel.from_pretrained(str(p.parent),config=cfg,dtype=dtype,local_files_only=True,output_loading_info=True)
    if any(info.values()):
        raise ValueError(f"DINOv3 weights did not match this backbone: {info}")
    stats=tuple(torch.tensor(preprocess[key],device=device,dtype=dtype).reshape(1,3,1,1) for key in ('image_mean','image_std'))
    return (model.eval().requires_grad_(False).to(device=device),*stats)
