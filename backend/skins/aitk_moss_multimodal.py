"""Guarded official AI Toolkit MOSS multi-reference adapter training."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from kohakumoss.encoders.text.aitk_edit_prompt import encode_reference_prompt
from kohakumoss.encoders.text.aitk_edit_vision import QwenEditVision, reference_size
from kohakumoss.training.edit_mode.batch_forward import EditBatchForward
from kohakumoss.training.edit_mode.forward import edit_forward
from kohakumoss.training.step import TrainStep

from skins.aitk_moss_control_folder import FolderReferencePool
from skins.flip_source import split_variant  # Registers the catalog source.
from kohakumoss_data.seeds import text_hash
from skins.aitk_moss_edit_cache import OfficialEditCache,asset_identity
from kohakumoss.training.edit_mode.aitk_controls import fingerprint_reference


def read_reference(path,color=(0,0,0),full_size=True):
    with Image.open(path) as raw:
        image=ImageOps.exif_transpose(raw)
        if image.mode in ('RGBA','LA') or 'transparency' in image.info:
            rgba=image.convert('RGBA')
            background=Image.new('RGBA',rgba.size,(*color,255))
            image=Image.alpha_composite(background,rgba)
        result=image.convert('RGB')
        return result if full_size else result.resize((512,512),Image.Resampling.BICUBIC)


def distinct_vision_rows(images):
    kept=[]
    previous=None
    for image in images:
        current=np.asarray(image)
        if previous is None or not np.array_equal(previous,current):
            kept.append(image)
            previous=current
    return kept


def pack_reference_latents(encode,images,target_hw,config):
    h,w=target_hw
    match=config['match_target_res']
    budget=h*w if match else config['control_image_max_pixels']
    grids,pixels=[],[]
    for image in images:
        width,height=reference_size(*image.size,budget,match=match,stride=16)
        image=image.resize((width,height),Image.Resampling.BILINEAR)
        pixels.append(torch.from_numpy(np.array(image,dtype=np.uint8)))
        grids.append((height//16,width//16))
    return encode(pixels,torch.tensor(grids,dtype=torch.int32)),tuple(grids)


class MultimodalBatcher:
    """Condition only the actual training row; do not mix text-only cache entries."""
    def __init__(self, base, dataset, encoder, vision, config, cache=None):
        self.base,self.catalog,self.encoder,self.vision,self.config=base,dataset.catalog,encoder,vision,config
        self.dataset,self.reference_pool=dataset,FolderReferencePool()
        self.cache=cache
        self.base.text=self._text

    def _text(self, host, device):
        chunks=[]
        dropped=getattr(host,'aitk_caption_dropped',host.text_drop).tolist()
        for prompt,(images,contents,_),caption_dropped in zip(host.prompts,host.aitk_raw_refs,dropped,strict=True):
            plain=self.config.get('dropout_text_only') and caption_dropped
            def encode():
                if plain:
                    return self.encoder.encode([prompt])[0]
                return self.embed_prompt(prompt,self.vision_features(images))
            encoded=self.cache.encode_text(prompt,() if plain else contents,encode) if self.cache else encode()
            chunks.append(encoded.to(device,non_blocking=True))
        lengths=torch.tensor([len(t) for t in chunks],dtype=torch.int32)
        host.text_len=lengths
        return torch.cat(chunks),lengths

    def vision_features(self,images):
        if self.vision is None:
            raise ValueError('A reference-conditioned embedding was not prefilled before Qwen release')
        return self.vision.encode(distinct_vision_rows(images))

    def embed_prompt(self,prompt,features):
        if self.encoder is None:
            raise ValueError('A reference-conditioned embedding was not prefilled before Qwen release')
        return encode_reference_prompt(self.encoder,prompt,features)

    def _reference_input(self,row_id,coordinates):
        row=self.catalog[row_id]
        source=int(self.catalog.source[row_id])
        paths=row.extra.get('aitk_edit_references',[])
        count=row.extra.get('aitk_same_folder_count',0)
        if count:
            if coordinates is None:
                raise ValueError('Same-folder random references cannot be statically prefilled')
            root=self.dataset.sources[source].path
            _, original = split_variant(row.locator)
            paths=self.reference_pool.paths(Path(root)/original,count,*coordinates)
        if self.config.get('require_two_references') and len(paths) != 2:
            raise ValueError('Each Intel XPU Edit target needs a matching image in both control folders')
        if not paths:
            raise ValueError('Official MOSS edit needs reference images for every training row')
        settings=self.config.get('source_reference_preprocessing') or {}
        color,full_size=settings.get(str(source),((0,0,0),True))
        refs=[read_reference(path,color,full_size) for path in paths]
        contents=[fingerprint_reference(path) for path in paths] if self.cache else []
        if tuple(color)!=(0,0,0) or not full_size:
            contents=[text_hash('reference-preprocessing-v1',key,tuple(color),full_size) for key in contents]
        return refs,contents,source

    def _encode_row_references(self,images,contents,source,target):
        flags=self.config.get('reference_cache_flags')
        if self.cache is None or not flags or not flags[source]:
            return pack_reference_latents(self.base.reference_encode,images,target,self.config)
        h,w=target; match=self.config['match_target_res']
        budget=h*w if match else self.config['control_image_max_pixels']
        parts=[]; grids=[]
        for image,content in zip(images,contents,strict=True):
            width,height=reference_size(*image.size,budget,match=match,stride=16)
            def encode():
                return pack_reference_latents(self.base.reference_encode,[image],target,self.config)[0]
            parts.append(self.cache.encode_reference(content,(height,width),encode).to(self.base.device))
            grids.append((height//16,width//16))
        return torch.cat(parts),tuple(grids)

    def references_for_host(self,host):
        return [self._reference_input(row_id,(self.dataset.cfg.seed,host.index,host.rank,row_id))
                for row_id in host.ids.tolist()]

    @torch.no_grad()
    def __call__(self, host):
        if host.prompts is None or len(host.prompts)!=len(host.ids):
            raise ValueError('Official MOSS edit needs one live prompt per target')
        rows=self.references_for_host(host)
        host.aitk_raw_refs=rows
        try:
            batch=self.base(host)
            encoded=[self._encode_row_references(images,contents,source,(int(h)*16,int(w)*16))
                     for (images,contents,source),(h,w) in zip(rows,host.hw.tolist(),strict=True)]
            refs,grids=zip(*encoded,strict=True)
            host.aitk_reference_tokens=[len(part) for part in refs]
            host.aitk_isolate_refs=self.config['kv_cache']
            if not getattr(self,'_reported',False):
                from kohakumoss_common.log import get_logger
                get_logger(__name__).info(f'AITK MOSS edit: reference grids {grids}; conditioned text tokens {host.text_len.tolist()}')
                self._reported=True
            return replace(batch,reference_latents=torch.cat([part.to(self.base.device) for part in refs]),
                           official_reference_grids=tuple(grids),official_isolate_refs=self.config['kv_cache'])
        finally:
            del host.aitk_raw_refs


@contextmanager
def official_edit_runtime(entry, config, preview_controls=None,vision_controls=None,preview_options=None,first_preset=None):
    if not config:
        yield
        return
    old_inputs,old_ahead,old_forward,old_noise=entry._inputs,entry.build_ahead,EditBatchForward.__call__,TrainStep.noise
    old_callbacks=entry.build_callbacks
    local={}

    def inputs(k,built,device,loader,writer):
        from pathlib import Path
        from kohakumoss.training.build.model import component_path, TEXT, VAE
        from kohakumoss.training.knobs import run_name
        text_path=component_path(k,TEXT)
        vision=QwenEditVision(text_path,area_cap=config['vlm_max_pixels'])
        local['vision']=vision
        live,batcher=old_inputs(k,built,device,loader,writer)
        cache=None
        if config.get('cache_text') or config.get('reference_cache_flags'):
            folder=Path(k.get('CACHE_DIR') or Path(k['OUTPUT_DIR'])/run_name(k)/'cache')
            text_asset=asset_identity(text_path,built.text_encoder.encoder_spec)
            vae_path=component_path(k,VAE)
            vae_asset=asset_identity(vae_path,loader.dataset.cfg.latent_encoder_spec)
            cache=OfficialEditCache(folder,loader.dataset.cfg.cache_dtype,text_asset,vae_asset,config,k['LATENT_DRAW'])
        runtime=MultimodalBatcher(batcher,loader.dataset,built.text_encoder,vision,config,cache)
        if config.get('prefill_release'):
            if preview_controls and k.get('SAMPLE_EVERY',0):
                from kohakumoss.training.build.loop import sample_settings
                from skins.aitk_moss_edit_preview import prefill_preview_text
                from kohakumoss_common.log import get_logger
                local['preview_text']=prefill_preview_text(built.text_encoder,vision,sample_settings(k),
                                                            vision_controls or preview_controls,preview_options)
                if first_preset:
                    first=first_preset['settings']
                    first_controls=first.get('official_edit_vision_references') or first['official_edit_references']
                    local['preview_text'].update(prefill_preview_text(built.text_encoder,vision,first,
                                                                     first_controls,first_preset['options']))
                get_logger(__name__).info(f"Prepared {len(local['preview_text'])} frozen official edit preview embeddings")
            from skins.aitk_edit_prefill import prefill_edit_conditioning, prefill_edit_occurrences
            if config.get('occurrence_prefill'):
                prefill_edit_occurrences(runtime,built.text_encoder,loader,int(k['STEPS']))
            else:
                prefill_edit_conditioning(runtime,built.text_encoder)
            local['vision']=None
        return live,runtime

    def noise(step,batch,index):
        out=old_noise(step,batch,index)
        out.official_reference_grids=batch.official_reference_grids
        out.official_isolate_refs=batch.official_isolate_refs
        return out

    def forward(model,p,skip_layers=()):
        grids=getattr(p,'official_reference_grids',None)
        if not grids:
            return old_forward(model,p,skip_layers)
        if p.reference_latents is None:
            raise ValueError('Official MOSS edit batch has no encoded references')
        ib=p.seq.cu_img.detach().cpu().tolist()
        tb=p.seq.cu_txt.detach().cpu().tolist()
        consumed=0
        results=[]
        for i,((h,w),sample_grids) in enumerate(zip(p.seq.hw.tolist(),grids,strict=True)):
            count=sum(a*b for a,b in sample_grids)
            results.append(edit_forward(model.model,p.z[ib[i]:ib[i+1]],
                p.reference_latents[consumed:consumed+count],p.text[tb[i]:tb[i+1]],
                p.sigma[i:i+1],(h,w),sample_grids,edit_layers=model.layers,
                skip_layers=skip_layers,official_layout=True,isolate_refs=p.official_isolate_refs,
                reference_cache=getattr(p,'official_reference_cache',None)))
            consumed+=count
        if consumed!=len(p.reference_latents):
            raise ValueError('Official MOSS edit reference layout does not match encoded rows')
        return torch.cat(results)

    def callbacks(*args,**kwargs):
        runner=old_callbacks(*args,**kwargs)
        if preview_controls:
            from kohakumoss.training.callbacks.evaluate import SampleGrid
            from skins.aitk_moss_edit_preview import OfficialMossPreview
            ctx=args[0] if args else kwargs['ctx']
            for cb in runner.ordered:
                if isinstance(cb,SampleGrid):
                    cb.pipeline=OfficialMossPreview(ctx.built,ctx.device,local['vision'],config,preview_controls,local.get('preview_text'))
                    cb.settings.pop('edit_sample_images',None)
                    cb.settings['official_edit_references']=preview_controls
                    if vision_controls:
                        cb.settings['official_edit_vision_references']=vision_controls
        return runner

    entry._inputs,entry.build_ahead,entry.build_callbacks=inputs,lambda *_:None,callbacks
    EditBatchForward.__call__,TrainStep.noise=forward,noise
    try:
        yield
    finally:
        entry._inputs,entry.build_ahead,entry.build_callbacks=old_inputs,old_ahead,old_callbacks
        EditBatchForward.__call__,TrainStep.noise=old_forward,old_noise
