"""Use a frozen model's text-to-image outputs, not the source photographs, on selected steps."""
import json, math
from pathlib import Path

def fill_generated(ds,batch,items,images):
    import torch
    from PIL import Image
    assert len(items)==1 and batch.img_keep==[None]
    item,=items
    stem=Path(ds.catalog[item.row_id].locator).stem
    path=images[stem]
    with Image.open(path) as im:
        w,h=im.size
    th,tw=item.target_hw
    if w*th>h*tw:
        crop=max(1,round(h*tw/th))
        box=((w-crop)//2,0,(w-crop)//2+crop,h)
    else:
        crop=max(1,round(w*th/tw))
        box=(0,(h-crop)//2,w,(h-crop)//2+crop)
    batch.pixels=[torch.from_numpy(ds.decode(path.read_bytes(),box,item.target_hw,item.flip))]
    batch.latents=None
    batch.latent_keys=[]  # never write generated latents into the normal dataset cache

def make_target_fill(images):
    """The native loader calls fill(dataset, batch, items), including dataset explicitly."""
    from functools import partial
    return partial(fill_generated,images=images)

def matched_noise(self,original,batch,step,proof=None):
    """Separate per-slot generators keep both coefficients on the same draw."""
    import torch
    assert self.static_noise is None
    original_sigma,original_noise,fixed=self.sigma_gen,self.noise_gen,self.fixed_image_noise
    self.sigma_gen=torch.Generator().manual_seed(183701+2*step)
    self.noise_gen=torch.Generator(device=self.device).manual_seed(183702+2*step)
    self.fixed_image_noise=False
    if proof is not None:
        mirror=torch.Generator(device=self.device)
        mirror.set_state(self.noise_gen.get_state())
        draw=torch.randn(batch.latents.shape,generator=mirror,device=self.device,dtype=torch.float32)
        proof['raw_noise']=fingerprint(draw)
    try:
        return original(self,batch,step)
    finally:
        self.sigma_gen,self.noise_gen,self.fixed_image_noise=original_sigma,original_noise,fixed

def fingerprint(*values):
    import hashlib
    digest=hashlib.sha256()
    for value in values:
        data=value.detach().float().cpu().contiguous().numpy()
        digest.update(str(data.shape).encode('ascii'))
        digest.update(data.tobytes())
    return digest.hexdigest()
