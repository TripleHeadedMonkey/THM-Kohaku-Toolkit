"""AI Toolkit v7 and v10 whole-step feature losses for ordinary MOSS Base."""
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

VGG_STOPS = (4, 9, 16, 23, 30)


def vgg_features(net, images):
    shift=images.new_tensor([-.030,-.088,-.188]).view(1,3,1,1)
    scale=images.new_tensor([.458,.448,.450]).view(1,3,1,1)
    value=(images.float()-shift)/scale
    for i,layer in enumerate(net,1):
        value=layer(value)
        if i in VGG_STOPS:
            yield value/(value.square().sum(1,keepdim=True).sqrt()+1e-10)


def perceptual_term(net, decoder, pred, noisy, original, sigma, hw):
    h,w=map(int,hw)
    if h*w!=len(pred):
        raise ValueError('Perceptual loss needs a full MOSS image grid')
    s=sigma.float().reshape(())
    z0=(noisy.float()-s*pred.float()).transpose(0,1).reshape(1,-1,h,w)
    pixels=decoder(z0)
    if not pixels.requires_grad:
        raise ValueError('Perceptual loss requires a differentiable frozen VAE decode')
    if pixels.shape!=original.shape:
        raise ValueError('Perceptual loss needs the original training crop at decoded resolution')
    with torch.no_grad():
        ref=list(vgg_features(net,original))
    return sum(F.mse_loss(p,q) for p,q in zip(vgg_features(net,pixels),ref,strict=True))/s.clamp_min(.01).square()


@contextmanager
def aitk_dfe_v10(entry, config):
    if config is None:
        yield
        return
    from torchvision.models.vgg import make_layers,cfgs
    from safetensors.torch import load_file
    from kohakumoss.encoders.vae import FluxVae,to_pixels
    from kohakumoss.training.step import TrainStep
    from kohakumoss_common.log import get_logger
    old_input,old_noise,old_loss=entry._inputs,TrainStep.noise,TrainStep.loss
    live={}
    def inputs(k,built,device,loader,writer):
        vae=getattr(built.vae,'vae',None)
        if not isinstance(vae,FluxVae) or built.vae.placement.name!='resident':
            raise ValueError('VGG perceptual loss needs an uncompiled resident Kohaku Flux2 VAE')
        if config.get('variant') in ('v7','v8'):
            from skins.aitk_dfe_tips import load_tips
            net=load_tips(config['weights'],device)
        elif config.get('variant')=='v6':
            from skins.aitk_dfe_v6 import load_dino_v6
            net,mean,std=load_dino_v6(config['weights'],device)
            live.update(mean=mean,std=std)
        elif config.get('variant')=='v9':
            from skins.aitk_dfe_v9 import load_sapiens2
            net=load_sapiens2(config['weights'],device)
        elif config.get('variant') in ('v4','v5'):
            from skins.aitk_dfe_siglip import load_local_naflex
            net,mean,std=load_local_naflex(config['weights'],device)
            live.update(mean=mean,std=std)
        else:
            vgg_weights=config.get('vgg_weights',config['weights'])
            if config.get('variant')=='v3':
                from skins.aitk_dfe_v3 import load_fixed_siglip
                live['siglip']=load_fixed_siglip(config['weights'],device)
            net=make_layers(cfgs['D'])
            net.load_state_dict(load_file(vgg_weights),strict=True)
            net.eval().requires_grad_(False).to(device)
        live.update(net=net,decoder=lambda z: FluxVae.decode.__wrapped__(vae,z),device=device)
        return old_input(k,built,device,loader,writer)
    def noise(self,batch,step):
        p=old_noise(self,batch,step)
        if not batch.pixels or len(batch.pixels)!=1:
            raise ValueError('VGG perceptual loss needs original crops; disable disk latent caching')
        p.aitk_dfe_pixels=to_pixels(batch.pixels[0],live['device'],torch.float32)
        return p
    def loss(self,pred,p,denom):
        if p.mask is not None or p.seq.batch!=1:
            raise ValueError('VGG perceptual loss needs one unmasked Base image')
        if config.get('variant')=='v3':
            from skins.aitk_dfe_v3 import v3_loss
            extra=v3_loss(live['net'],live['siglip'],live['decoder'],pred,p.z,p.aitk_dfe_pixels,p.sigma,p.seq.hw[0].tolist())
            label='fixed SigLIP2 + VGG v3'
        elif config.get('variant') in ('v4','v5'):
            from skins.aitk_dfe_siglip import loss as siglip_loss, linear_recovery_sigma
            recovery=(dict(velocity=p.target,next_sigma=linear_recovery_sigma(p.sigma))
                      if config['variant']=='v5' else {})
            extra=siglip_loss(live['net'],live['decoder'],pred,p.z,p.aitk_dfe_pixels,p.sigma,
                              p.seq.hw[0].tolist(),live['mean'],live['std'],**recovery)
            label='SigLIP2 NaFlex '+config['variant']
        elif config.get('variant')=='v6':
            from skins.aitk_dfe_v6 import dino_v6_loss
            extra=dino_v6_loss(live['net'],live['mean'],live['std'],live['decoder'],pred,p.z,p.aitk_dfe_pixels,p.sigma,p.seq.hw[0].tolist())
            label='DINOv3 v6'
        elif config.get('variant')=='v9':
            from skins.aitk_dfe_v9 import sapiens_v9_loss
            features=lambda x: live['net'](pixel_values=x).last_hidden_state
            extra=sapiens_v9_loss(features,live['decoder'],pred,p.z,p.aitk_dfe_pixels,p.sigma,p.seq.hw[0].tolist())
            label='Sapiens2 v9'
        elif config.get('variant')=='v8':
            from skins.aitk_dfe_tips import perceptual_tips_partial
            extra=perceptual_tips_partial(live['net'],live['decoder'],pred,p.z,p.target,p.sigma,p.seq.hw[0].tolist())
            label='TIPSv2 v8'
        elif config.get('variant')=='v7':
            from skins.aitk_dfe_tips import perceptual_tips
            extra=perceptual_tips(live['net'],live['decoder'],pred,p.z,p.aitk_dfe_pixels,p.sigma,p.seq.hw[0].tolist())
            label='TIPSv2 v7'
        else:
            extra=perceptual_term(live['net'],live['decoder'],pred,p.z,p.aitk_dfe_pixels,p.sigma,p.seq.hw[0].tolist())
            label='VGG'
        if not live.get('reported'):
            get_logger(__name__).info(f'AI Toolkit {label} perceptual loss: {extra.detach().item():.6g}')
            live['reported']=True
        return old_loss(self,pred,p,denom)+config['weight']*extra
    entry._inputs,TrainStep.noise,TrainStep.loss=inputs,noise,loss
    try:
        yield
    finally:
        entry._inputs,TrainStep.noise,TrainStep.loss=old_input,old_noise,old_loss
