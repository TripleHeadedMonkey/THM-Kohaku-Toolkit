"""Separate persistent stores for reference-conditioned text and reference latents."""
from pathlib import Path
import torch
from kohakumoss.training.edit_mode.aitk_controls import conditioned_text_key,reference_latent_identity
from kohakumoss_data.cache.store import TensorStore, stored_value


def asset_identity(path, compute_spec):
    p=Path(path).resolve(strict=True)
    st=p.stat()
    return f'{p.as_posix()}/{st.st_size}/{st.st_mtime_ns}/{compute_spec}'


class OfficialEditCache:
    def __init__(self, folder, dtype, text_asset, vae_asset, config, draw):
        folder=Path(folder)
        folder.mkdir(parents=True,exist_ok=True)
        self.text=TensorStore(str(folder/'aitk_edit_text.kv'),dtype) if config.get('cache_text') else None
        self.refs=TensorStore(str(folder/'aitk_edit_reference.kv'),dtype) if config.get('reference_cache_flags') else None
        self.dtype,self.text_asset,self.vae_asset,self.config,self.draw=dtype,text_asset,vae_asset,config,draw
        self.reported=set()

    def _get_or_encode(self,store,key,factory,kind):
        existing=store.get(key)
        if existing is not None:
            if kind not in self.reported:
                from kohakumoss_common.log import get_logger
                get_logger(__name__).info(f'Official MOSS {kind} cache hit')
                self.reported.add(kind)
            return existing
        value=factory()
        store.put(key,value)
        return stored_value(value,self.dtype,out_dtype=torch.bfloat16)

    def encode_text(self,caption,content,factory):
        if self.text is None:
            return factory()
        key=conditioned_text_key(caption=caption,references=content,encoder_id=self.text_asset,
                storage=self.dtype,vision_area=self.config['vlm_max_pixels'],max_tokens=4096)
        return self._get_or_encode(self.text,key,factory,'conditioned text')

    def encode_reference(self,content,hw,factory):
        if self.refs is None:
            return factory()
        h,w=hw
        key=reference_latent_identity(content=content,width=w,height=h,encoder_id=self.vae_asset,
                storage=self.dtype,decoder_policy='rgb-black-exif-bilinear-v1',draw=self.draw)
        return self._get_or_encode(self.refs,key,factory,'reference latent')
