
"""Fixed-grid SigLIP + VGG v3 objective, independent of file loaders."""
import torch
from torch.nn import functional as F
from skins.aitk_dfe_v10 import vgg_features

def fixed_siglip_pixels(rgb, size=512, *, dtype=torch.float32):
    # Stock v3 interpolates normalized RGB without a second pixel rescale.
    if rgb.ndim!=4 or rgb.shape[1]!=3:
        raise ValueError("V3 expects NCHW RGB images")
    normalized01=(rgb.float()+1.)*.5
    x=F.interpolate(normalized01,size=(size,size),mode='bicubic',align_corners=False)
    return ((x-.5)/.5).to(dtype)

def fixed_siglip_features(model,rgb,size):
    dtype=next(model.parameters()).dtype
    return model(pixel_values=fixed_siglip_pixels(rgb,size,dtype=dtype)).last_hidden_state

def combine_v3_features(vgg_pred,vgg_target,siglip_pred,siglip_target):
    a,b=tuple(vgg_pred),tuple(vgg_target)
    if len(a)!=5 or len(b)!=5:
        raise ValueError("V3 requires five VGG layers")
    def mse(x,y):
        if x.shape!=y.shape:
            raise ValueError("V3 predicted/target feature shapes must match")
        return F.mse_loss(x.float(),y.detach().float())
    return 10*sum(mse(x,y) for x,y in zip(a,b,strict=True))+.1*mse(siglip_pred,siglip_target)

def v3_loss(vgg,siglip,decoder,pred,noisy,target,sigma,hw,*,size=512):
    h,w=map(int,hw)
    if pred.shape!=noisy.shape or pred.ndim!=2 or h*w!=len(pred):
        raise ValueError("V3 requires a complete MOSS latent grid")
    z=(noisy.detach().float()-sigma.detach().float().reshape(())*pred.float()).T.reshape(1,-1,h,w)
    image=decoder(z)
    if not image.requires_grad or image.shape!=target.shape:
        raise ValueError("V3 requires a differentiable decode and its matching target crop")
    with torch.no_grad():
        ref=tuple(vgg_features(vgg,target))
        ref_siglip=fixed_siglip_features(siglip,target,size)
    return combine_v3_features(vgg_features(vgg,image),ref,fixed_siglip_features(siglip,image,size),ref_siglip)


def load_fixed_siglip(weights,device):
    import json
    from pathlib import Path
    from transformers import SiglipVisionConfig, SiglipVisionModel
    from safetensors.torch import load_file
    f=Path(weights)
    cfg=json.loads(f.with_name('config.json').read_text())
    cfg=SiglipVisionConfig(**cfg.get('vision_config',cfg))
    if (cfg.image_size,cfg.patch_size,cfg.hidden_size,cfg.intermediate_size,
        cfg.num_hidden_layers,cfg.num_attention_heads)!=(512,16,1152,4304,27,16):
        raise ValueError('Expected the fixed 512 SigLIP2 SO400M vision architecture, not NaFlex')
    proc=json.loads(f.with_name('preprocessor_config.json').read_text())
    if proc.get('size')!={'height':512,'width':512} or proc.get('image_mean')!=[.5]*3 or proc.get('image_std')!=[.5]*3:
        raise ValueError('Expected the Google fixed 512 preprocessor settings')
    model=SiglipVisionModel(cfg)
    state=load_file(str(f),device='cpu')
    names=set(model.state_dict())
    if set(state)!=names and all(k.startswith('vision_model.') for k in state):
        state={k.removeprefix('vision_model.'):v for k,v in state.items()}
    if set(state)!=names:
        raise ValueError('Fixed SigLIP2 vision tensor keys do not match this Transformers version')
    model.load_state_dict(state,strict=True)
    return model.eval().requires_grad_(False).to(device=device,dtype=torch.bfloat16)
