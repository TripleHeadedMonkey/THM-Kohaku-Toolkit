"""Per-prompt official MOSS edit previews in the native sampler."""
from types import SimpleNamespace

import torch

from kohakumoss.diffusion.sampling import sample_latents, unpack
from kohakumoss.encoders.text.aitk_edit_prompt import encode_reference_prompt
from kohakumoss.inference.pipeline import to_pil
from kohakumoss.training.edit_mode.aitk_preview_kv import PreviewReferenceKV
from skins.aitk_moss_multimodal import read_reference, pack_reference_latents, distinct_vision_rows


class EditProxy:
    def __init__(self,backbone,forward,refs,grids,isolate):
        self.cfg=backbone.cfg
        self.cache=PreviewReferenceKV() if isolate else None
        self.forward,self.refs,self.grids,self.isolate=forward,refs,grids,isolate

    def bind_forward(self,skip_layers=(),**kw):
        if kw.get('segment_skip_layers'):
            raise ValueError('Official MOSS edit previews use two-pass CFG')
        def run(img,text,sigma,seq):
            return self.forward(SimpleNamespace(z=img,text=text,sigma=sigma,seq=seq,reference_latents=self.refs,
                                official_reference_grids=(self.grids,),official_isolate_refs=self.isolate,
                                official_reference_cache=self.cache),
                                skip_layers=skip_layers)
        return run


@torch.no_grad()
def prefill_preview_text(encoder, vision, settings, vision_refs, options=None):
    """Frozen, per-process preview encodings, rebuilt from the current job on resume."""
    prompts=settings['prompts']
    negatives=settings['negative_prompts']
    if options:
        negatives=[o.get('neg',n) for o,n in zip(options,negatives,strict=True)]
    cache={}
    for prompt,negative,paths in zip(prompts,negatives,vision_refs,strict=True):
        keys=[(text,tuple(paths)) for text in dict.fromkeys((prompt,negative))]
        missing=[key for key in keys if key not in cache]
        if missing:
            images=distinct_vision_rows([read_reference(path) for path in paths])
            features=vision.encode(images)
            for key in missing:
                cache[key]=(encode_reference_prompt(encoder,key[0],features).detach().cpu(),len(images))
    return cache


class OfficialMossPreview:
    def __init__(self,built,device,vision,config,references,preview_text=None):
        self.built,self.device,self.vision,self.config,self.references=built,device,vision,config,references
        self.preview_text=preview_text

    @torch.no_grad()
    def __call__(self,prompts,negative_prompts,sizes,steps,cfg,shift,skip_layers,seeds,**kwargs):
        references=kwargs.get('official_edit_references',self.references)
        vision_refs=kwargs.get('official_edit_vision_references',references)
        if len(prompts)!=len(references) or len(prompts)!=len(vision_refs):
            raise ValueError('Each official edit preview needs a reference selection')
        dims=sizes if sizes and isinstance(sizes[0],(tuple,list)) else [sizes]*len(prompts)
        encoder,vae=self.built.text_encoder,self.built.vae
        output=[]
        sample_sigmas=kwargs.get("sample_sigmas")
        for prompt,negative,(h,w),seed,paths,vlm_paths in zip(prompts,negative_prompts,dims,seeds,references,vision_refs,strict=True):
            needed=paths if self.preview_text is not None else [*paths,*vlm_paths]
            loaded={path:read_reference(path) for path in dict.fromkeys(needed)}
            images=[loaded[path] for path in paths]
            if self.preview_text is None:
                unique_images=distinct_vision_rows([loaded[path] for path in vlm_paths])
                features=self.vision.encode(unique_images)
                pos,neg=[encode_reference_prompt(encoder,t,features) for t in (prompt,negative)]
                vision_count=len(unique_images)
            else:
                try:
                    pos,vision_count=self.preview_text[(prompt,tuple(vlm_paths))]
                    neg,_=self.preview_text[(negative,tuple(vlm_paths))]
                except KeyError as exc:
                    raise ValueError('Official edit preview changed after encoder release; restart from a checkpoint to refresh its cache') from exc
                pos,neg=pos.to(self.device),neg.to(self.device)
            refs,grids=pack_reference_latents(vae.encode_images,images,(h,w),self.config)
            proxy=EditProxy(self.built.backbone,self.built.edit_forward,refs.to(self.device),grids,self.config['kv_cache'])
            with torch.autocast(device_type=self.device.type,dtype=torch.bfloat16,enabled=self.device.type=='cuda'):
                sampled=sample_latents(proxy,[pos],[neg],size=(h,w),steps=steps,cfg=cfg,shift=shift,
                                       skip_layers=skip_layers,seeds=[seed],device=self.device,cfg_mode='two_pass',sample_sigmas=sample_sigmas)
            if proxy.cache is not None:
                from kohakumoss_common.log import get_logger
                get_logger(__name__).info(f'Official edit preview: reused {proxy.cache.hits} isolated reference K/V layers ({proxy.cache.bytes/1024**2:.1f} MiB)')
            latent=unpack(sampled.latents,sampled.hw)[0]
            sample=to_pil(vae.decode(latent))
            sample.info['_moss_vision_refs']=vision_count
            output.append(sample)
        return output
