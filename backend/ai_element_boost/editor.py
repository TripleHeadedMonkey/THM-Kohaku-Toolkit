from datetime import datetime
import gc, json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from helpers import atomic, png, trim_detached
d=Path(sys.argv[1]).resolve()
settings=json.loads((d/"settings.json").read_text(encoding="utf-8"))
paths={"diffusion":Path(settings["editor_diffusion"]),
       "clip":Path(settings["editor_encoder"]),
       "vae":Path(settings["editor_vae"])}
sys.path.insert(0,settings["comfy_root"])
# Do not expose Toolkit's positional argument to Comfy's CLI parser.
sys.argv[:]=sys.argv[:1]
import torch
import comfy.sd as sd
import comfy.utils, comfy.model_management, comfy.sample, comfy.samplers
from comfy_extras.nodes_qwen import TextEncodeQwenImage21, QwenImage21Cache
if not torch.cuda.is_available(): raise RuntimeError("The experimental editor currently requires a supported NVIDIA CUDA setup.")
if "--imports-only" in sys.argv:
    print("ALPHA_RUNNER_IMPORT_PASS",torch.__version__,flush=True)
    sys.exit(0)
assert all(p.is_file() for p in paths.values()),paths
seed=424242
sigmas=[1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0]
def render(data,prompt,size):
    positive,negative,latent=TextEncodeQwenImage21.execute(clip,prompt,"",vae=vae,resolution=0,images={"image_1":data}).result
    sample=latent["samples"]
    noise=comfy.sample.prepare_noise(sample,seed)
    sampler=comfy.samplers.sampler_object("euler")
    result=comfy.sample.sample_custom(model,noise,1.0,sampler,torch.tensor(sigmas),positive,negative,sample,seed=seed,disable_pbar=True)
    decoded=vae.decode(result).detach().float().cpu()[0].clamp(0,1).numpy()
    if decoded.ndim!=3 or decoded.shape[-1]!=4 or tuple(decoded.shape[:2][::-1])!=size:
        raise ValueError((decoded.shape,size))
    return Image.fromarray(np.round(decoded[:,:,3]*255).astype(np.uint8))
start=time.perf_counter()
with torch.inference_mode():
    try:
        model_path=paths["diffusion"]
        if model_path.suffix.lower()==".safetensors":
            model=sd.load_diffusion_model(str(model_path))
        elif model_path.suffix.lower()==".json":
            parts=json.loads(model_path.read_text(encoding="utf-8"))["parts"]
            state,metadata={},None
            for name in parts:
                if Path(name).name!=name or Path(name).suffix.lower()!=".safetensors":
                    raise ValueError("Only sibling safetensors shards are supported.")
                part,md=comfy.utils.load_torch_file(str(model_path.parent/name),return_metadata=True)
                if metadata is not None and metadata!=md: raise ValueError("Different model metadata")
                if state.keys() & part.keys(): raise ValueError("Repeated tensor key")
                metadata=md
                state.update(part)
            model=sd.load_diffusion_model_state_dict(state,metadata=metadata)
            del state,part
        else:
            raise ValueError("Use a model safetensors file or a JSON manifest of safetensors shards.")
        if model is None:
            raise RuntimeError("Could not load the configured Qwen Image 2.1 editing model.")
        clip=sd.load_clip([str(paths["clip"])],clip_type=sd.CLIPType.QWEN_IMAGE)
        vae=sd.VAE(sd=comfy.utils.load_torch_file(str(paths["vae"])))
        vae.throw_exception_if_invalid()
        print("EDITOR_LOAD_SECONDS",round(time.perf_counter()-start,3),flush=True)
        for trial in json.loads((d/"manifest.json").read_text(encoding="utf-8")):
            p=d/trial["id"]
            if not (p/"hierarchy.json").is_file():continue
            tree=json.loads((p/"hierarchy.json").read_text())
            working=Image.open(p/"scene.input.png").convert("RGB")
            transform=json.loads((p/"scene.transform.json").read_text())
            native=Image.open(p/"scene.png").convert("RGB")
            for node in tree["regions"]:
                if settings["regions"]!="both" and node["kind"]!=settings["regions"]:
                    continue
                n=node["id"]; phrase=node["phrase"]
                saved=p/f"{n}.cutout.png"
                working=Image.open(p/"scene.input.png").convert("RGB")
                local_box=None
                if saved.is_file() and node["kind"]=="character":
                    continue
                if node["kind"]=="face":
                    x0,y0,x1,y1=node["head"];dx=x1-x0;dy=y1-y0
                    limit=(max(0,x0-round(.25*dx)),max(0,y0-round(.25*dy)),min(native.width,x1+round(.25*dx)),min(native.height,y1+round(.20*dy)))
                    if saved.is_file():
                        mask=np.asarray(Image.open(saved).getchannel("A"))>=128
                        if mask.any() and mask[limit[1]:limit[3],limit[0]:limit[2]].sum()/mask.sum()>=.85 and mask.sum()/max(1,dx*dy)<=1.55:
                            continue
                    local_box=(max(0,x0-round(.38*dx)),max(0,y0-round(.33*dy)),min(native.width,x1+round(.38*dx)),min(native.height,y1+round(.33*dy)))
                    crop=native.crop(local_box)
                    sz=tuple(max(1,round(x*512/max(crop.size))) for x in crop.size)
                    canvas=tuple((x+31)//32*32 for x in sz);off=tuple((a-b)//2 for a,b in zip(canvas,sz))
                    working=Image.new("RGB",canvas,(153,139,179));working.paste(crop.resize(sz,Image.Resampling.LANCZOS),off)
                torch.cuda.synchronize(); tick=time.perf_counter()
                data=torch.from_numpy(np.array(working).astype(np.float32)/255.0)[None,...]
                owner=node["anchor"]
                what=("only the complete visible person "+owner+", with their own hair, skin and clothing. Keep fingers that belong to them. Remove the other person, furniture, window, table, and background."
                      if node["kind"]=="character" else "only the visible facial skin, eye, eyebrow, nose, lips and chin of the single face in the centre of this close-up. Remove hair, neck, upper body, hands, the other person and all scenery. This is a face-only profile, not a portrait with hair.")
                if settings.get("subject_boost_mode")=="named" and node["kind"]=="character":
                    what=("only the single whole visible subject "+owner+". Keep that target's own visible anatomy and clothing if present, including wings, tails, tentacles, or other nonhuman features. "
                          "Remove all other creatures, people, unrelated objects and background.")
                prompt="This is an RGBA image with transparency. From <image1>, keep "+what+" Preserve actual silhouette and all visible occlusion boundaries, do not draw hidden areas. Keep it in exactly the original place and preserve the whole image canvas. Output a transparent alpha background."
                positive,negative,latent=TextEncodeQwenImage21.execute(clip,prompt,"",vae=vae,resolution=0,images={"image_1":data}).result
                sample=latent["samples"]
                noise=comfy.sample.prepare_noise(sample,seed)
                sampler=comfy.samplers.sampler_object("euler")
                result=comfy.sample.sample_custom(model,noise,1.0,sampler,torch.tensor(sigmas),positive,negative,sample,seed=seed,disable_pbar=True)
                decoded=vae.decode(result).detach().float().cpu()[0].clamp(0,1).numpy()
                if decoded.ndim!=3 or decoded.shape[-1]!=4 or tuple(decoded.shape[:2][::-1])!=working.size:
                    print("MASK_REJECT_CANVAS",n,decoded.shape,working.size,flush=True);continue
                a=Image.fromarray(np.round(decoded[:,:,3]*255).astype(np.uint8))
                png(p/f"{n}.working-alpha.png",a)
                if local_box:
                    x,y=off;w,h=sz
                    native_alpha=Image.new("L",native.size,0)
                    native_alpha.paste(a.crop((x,y,x+w,y+h)).resize(crop.size,Image.Resampling.BILINEAR),local_box[:2])
                else:
                    x,y=transform["offset"];w,h=transform["working"]
                    native_alpha=a.crop((x,y,x+w,y+h)).resize(native.size,Image.Resampling.BILINEAR)
                cutout=native.convert("RGBA");cutout.putalpha(native_alpha)
                assert cutout.convert("RGB").tobytes()==native.tobytes()
                png(p/f"{n}.cutout.png",cutout)
                torch.cuda.synchronize()
                dur=round(time.perf_counter()-tick,3)
                (p/f"{n}.mask-time.json").write_text(json.dumps({"seconds":dur}))
                print("MASK_BENCH",p.name,n,dur,working.size,native.size,phrase,flush=True)
                del result,decoded,positive,negative,latent,sample,noise
        manifest=json.loads((d/"dev-manifest.json").read_text())+json.loads((d/"manifest.json").read_text())
        from PIL import ImageFilter
        for row in manifest:
            p=d/row["id"]
            plan=json.loads((p/"hierarchy.json").read_text())
            src=Image.open(p/"scene.png").convert("RGB")
            W,H=src.size
            persons=[n for n in plan["regions"] if n["kind"]=="character"]
            def coverage(mask,b):
                x0,y0,x1,y1=b
                return float(mask[y0:y1,x0:x1].mean())
            for n in persons:
                k=n["id"]; f=p/(k+".cutout.png")
                if not f.exists():continue
                a=Image.open(f).getchannel("A")
                m=np.asarray(a)>=128
                others=[t["head"] for t in persons if t["id"]!=k]+plan["other_heads"]
                if not m.any() or not others or max(coverage(m,b) for b in others)<=.18:continue
                nearby=[b for b in others if coverage(m,b)>.18]
                x,y,z,t=a.point(lambda v:255 if v>=128 else 0).getbbox()
                dx,dy=max(12,z-x),max(12,t-y)
                box=(max(0,x-round(dx*.15)),max(0,y-round(dy*.08)),min(W,z+round(dx*.15)),min(H,t+round(dy*.08)))
                if (box[2]-box[0])*(box[3]-box[1])>.85*W*H:continue
                selection=np.zeros((H,W),np.uint8)
                ox,oy,oz,ot=n["head"]
                for bx,by,bz,bt in nearby:
                    mx,my=round((bz-bx)*.12),round((bt-by)*.12)
                    selection[by+my:bt-my,bx+mx:bz-mx]=255
                selection[max(0,oy-2):min(H,ot+2),max(0,ox-2):min(W,oz+2)]=0
                def render_with_guide(guide,mode):
                    crop=guide.crop(box)
                    w,h=(max(1,round(j*768/max(crop.size))) for j in crop.size)
                    tw,th=(w+31)//32*32,(h+31)//32*32
                    po=(tw-w)//2,(th-h)//2
                    work=Image.new("RGB",(tw,th),(153,139,179))
                    work.paste(crop.resize((w,h),Image.Resampling.LANCZOS),po)
                    data=torch.from_numpy(np.array(work).astype(np.float32)/255.0)[None,...]
                    q=("Make one transparent cutout from <image1>. Select EXACTLY ONE individual: "+n["anchor"]+". "
                       "Keep that individual's visible hair, body, clothes, hands and legs only. "
                       "If someone is touching or partly in front of that individual, follow the visible edges between their clothes and limbs; never keep the other person's body, arms, head, or clothing. "
                       "Preserve original pose and pixels, keep the original canvas and don't fill occluded parts. Everything else including any lavender markings should be completely transparent.")
                    if settings.get("subject_boost_mode")=="named":
                        q=("Make one transparent cutout from <image1>. Keep exactly the whole visible subject matching this locator: "+n["anchor"]+". "
                           "Keep its own visible body, including nonhuman features, but no other creature, person, or background. "
                           "Preserve the visible boundaries, original pixels, pose and canvas. Do not fill occluded parts. Everything else including lavender markings is transparent.")
                    torch.cuda.synchronize();tick=time.perf_counter()
                    a2=render(data,q,work.size)
                    out=Image.new("L",src.size)
                    out.paste(a2.crop((po[0],po[1],po[0]+w,po[1]+h)).resize(crop.size,Image.Resampling.BILINEAR),box[:2])
                    pic=src.convert("RGBA");pic.putalpha(out)
                    assert pic.convert("RGB").tobytes()==src.tobytes()
                    png(p/(k+"."+mode+".png"),pic)
                    mask=np.asarray(out)>=128
                    print("BODY_RETRY",p.name,k,mode,round(time.perf_counter()-tick,3),coverage(mask,n["head"]),max(coverage(mask,b) for b in others),flush=True)
                render_with_guide(src,"focused")
                if selection.any():
                    matte=Image.fromarray(selection).filter(ImageFilter.GaussianBlur(2))
                    guide=Image.composite(Image.new("RGB",src.size,(153,139,179)),src,matte)
                    render_with_guide(guide,"guided")
        for row in manifest:
            p=d/row["id"]
            plan=json.loads((p/"hierarchy.json").read_text(encoding="utf-8"))
            for n in plan["regions"]:
                if n["kind"]!="character":
                    continue
                f=p/(n["id"]+".cutout.png")
                if not f.is_file():
                    continue
                rgba=Image.open(f).convert("RGBA")
                prior=np.asarray(rgba.getchannel("A"))
                cleaned,removed=trim_detached(prior,n["head"])
                if removed:
                    rgba.putalpha(Image.fromarray(cleaned))
                    png(p/(n["id"]+".cleaned.png"),rgba)
                    print("BODY_DETACHED_CLEANUP",p.name,n["id"],removed,flush=True)
        print("BODY_RETRY_DONE",flush=True)

        atomic(d/"mask-stage-complete.json", b'{"complete":true}')
        print("MASK_STAGE_DONE",flush=True)
    finally:
        comfy.model_management.unload_all_models()
        gc.collect()
        comfy.model_management.soft_empty_cache(force=True)
        print("ALPHA_MODELS_UNLOADED",flush=True)
