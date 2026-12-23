"""Prepare verified local provider masks through the ordinary external-mask runtime."""
import hashlib
import json
import math
from pathlib import Path
from uuid import uuid4

from custom_components import is_custom, custom_settings
from ai_element_boost_cache import CACHE_FILE, CACHE_FORMAT, source_images, caption_for, digest, validate_cache


def policy(datasets,draft,training_features,*,base,external_masks,raw_train):
    selected=[d for d in datasets if d.get("mask_component") is not None]
    if not selected:
        if any(d.get("mask_component_params") for d in datasets):
            raise ValueError("Custom mask settings require a selected provider")
        return None
    if len(datasets)!=1 or len(selected)!=1:
        raise ValueError("Custom mask provider v1 needs one regular image folder")
    d=selected[0]
    name=d["mask_component"]
    if not is_custom(name):
        raise ValueError("Choose an installed custom mask provider")
    if (not base or external_masks or training_features.get("subject_boost") or training_features.get("scheduled_updates")
            or draft.get("PRECISION")!="bf16" or draft.get("BATCH_SIZE")!=1 or draft.get("GRAD_ACC")!=1
            or draft.get("LOSS")!="mse" or draft.get("TRAIN_QWEN_TEXT")
            or draft.get("NUM_WORKERS") not in (None,0) or draft.get("FUSED_STEP")
            or (raw_train.get("optimizer_params") or {}).get("fused")
            or any(raw_train.get(k) for k in ("do_cfg","t0_loss_target","target_norm_std","do_fft_loss","diffusion_feature_extractor_path","inverted_mask_prior"))
            or any(draft.get(k) for k in ("MASKED_TRAINING","ELEMENT_BOOST","DOP_ENABLED","SDA_ENABLED","BLANK_PRESERVE_WEIGHT","DISTILL_WEIGHT","CAPTION_PRIORITY_SCHEDULE","GROUPED_CAPTION_VIEWS","POSITIVE_CONTRAST_ENABLED","KANDINSKY_UPSCALE"))):
        raise ValueError("Custom mask provider v1 needs ordinary Base BF16 batch-one MSE without another mask, extra objectives or fused updates")
    src=(draft.get("DATASETS") or [{}])[0]
    if src.get("source")!="folder" or not src.get("path"):
        raise ValueError("Custom mask provider needs an ordinary image folder, not a custom source")
    ext=d.get("caption_ext") or "txt"
    if ext.lstrip(".")!="txt":
        raise ValueError("Custom mask provider v1 needs .txt captions")
    floor=d.get("mask_min_value",.1)
    if type(floor) not in (int,float) or not math.isfinite(floor) or not 0<=floor<=1:
        raise ValueError("Mask minimum weight must be between zero and one")
    options=custom_settings("mask",name,d.get("mask_component_params") or {})
    source_images(src["path"])  # read-only check for compatible layout
    draft.setdefault("NUM_WORKERS",0)
    draft["MASKED_TRAINING"]=True
    return {"name":name,"options":options,"dataset":src["path"],"extension":ext,"floor":float(floor)}


def prepare(settings, provider, progress):
    """Only the selected trusted provider is loaded on a new run; resumes reuse verified masks."""
    from PIL import Image, ImageOps
    from custom_component_runtime import load_mask_provider
    source=Path(provider["dataset"]).resolve()
    images=source_images(source)
    index={}
    for image in images:
        caption=caption_for(image,provider["extension"])
        index[image.name]={"image_sha256":digest(image),"caption_sha256":digest(caption) if caption.is_file() else None}
    fingerprint=hashlib.sha256(json.dumps({"provider":provider,"images":index},sort_keys=True).encode()).hexdigest()
    root=Path(settings["OUTPUT_DIR"]).resolve()/settings["RUN_NAME"]/".custom-mask-cache"
    if root==source or source in root.parents or root in source.parents:
        raise ValueError("Keep custom mask output outside the dataset")
    def linked(p):
        return p.is_symlink() or getattr(p,"is_junction",lambda:False)()
    out=root/fingerprint
    if any(linked(p) for p in (root.parent,root,out)):
        raise ValueError("Custom mask workspace must not follow links")
    if out.is_dir():
        receipt=validate_cache(out,source,provider["extension"])
    else:
        if settings.get("RESUME"):
            raise ValueError("Original custom mask cache missing or source changed; do not regenerate for resume")
        root.mkdir(parents=True,exist_ok=True)
        tmp=root/(fingerprint+"-"+uuid4().hex)
        tmp.mkdir(exist_ok=False)
        fn=load_mask_provider(provider["name"],provider["options"])
        progress.update(info="Preparing masks with selected local provider")
        count=0
        for image in images:
            caption=caption_for(image,provider["extension"])
            text=caption.read_text(encoding="utf-8-sig") if caption.is_file() else ""
            with Image.open(image) as opened:
                pixels=ImageOps.exif_transpose(opened).copy()
            alpha=fn(pixels,text)
            row=index[image.name]
            if alpha is None:
                row["mask"]=None
                continue
            if not isinstance(alpha,Image.Image) or alpha.mode!="L" or alpha.size!=pixels.size:
                raise ValueError(f"Custom mask for {image.name} must be a same-sized grayscale PIL image")
            mask=tmp/(image.stem+".png")
            alpha.save(mask)
            row.update(mask=mask.name,mask_sha256=digest(mask))
            count+=1
        if not count:
            raise ValueError("Custom provider returned no masks; training was not started")
        (tmp/CACHE_FILE).write_text(json.dumps({"format":CACHE_FORMAT,"images":index},sort_keys=True),encoding="utf-8")
        validate_cache(tmp,source,provider["extension"])
        tmp.rename(out)
        receipt=validate_cache(out,source,provider["extension"])
    return [{"folder":str(out),"floor":provider["floor"],"alpha":False,"invert":False,
             "ai_element_boost_cache_sha256":receipt}]
