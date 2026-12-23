"""Resolve, cache and run automatic Subject Boost before the native worker."""
from __future__ import annotations
import hashlib
import json
import math
import os
import signal
from pathlib import Path
import subprocess
from uuid import uuid4

from ai_element_boost_cache import caption_for, digest, source_images
from engines.host_settings import SETTINGS

MODEL_KEYS = ("vision_exe", "vision_model", "vision_projector", "editor_python",
              "comfy_root", "editor_diffusion", "editor_encoder", "editor_vae")
MANIFEST = "subject-boost-manifest.json"

def job_policy(datasets, draft, *, base, external_masks=False):
    flagged=[]
    for item in datasets:
        enabled=item.get("kohaku_subject_boost", False)
        if type(enabled) is not bool:
            raise ValueError("Subject Boost must be a boolean opt-in.")
        if enabled:
            flagged.append(item)
    if not flagged:
        return None
    if len(flagged)!=1 or len(datasets)!=1 or not base:
        raise ValueError("Subject Boost preview requires one ordinary MOSS Base training folder.")
    from subject_boost_runtime import supports_adapter
    if (not supports_adapter(draft) or draft.get("BATCH_SIZE",1)!=1 or draft.get("GRAD_ACC",1)!=1 or
        draft.get("LOSS","mse")!="mse" or draft.get("NUM_WORKERS",0)!=0 or draft.get("TEXT_CACHE")=="offline" or
        draft.get("COMPILE") not in (None,False,"off") or draft.get("GRAD_OFFLOAD") or (draft.get("OPTIMIZER_KWARGS") or {}).get("fused") or
        (draft.get("OPTIMIZER_KWARGS") or {}).get("in_backward") or
        draft.get("OPTIMIZER") == "automagicexperiment" or external_masks or
        any(draft.get(k) for k in ("MASKED_TRAINING","ELEMENT_BOOST","GROUPED_CAPTION_VIEWS",
             "RESOLUTION_SCHEDULE","KANDINSKY_UPSCALE","TRAIN_QWEN_TEXT","TRAIN_TEXT_REFINER","FUSED_STEP",
             "ENCODE_DEVICES","EDIT_TRAINING","STREAM_LOSS","CONCENTRATION_LOSS"))):
        raise ValueError("Subject Boost preview requires Base LoRA or nonfused Automagic3 LoHa, MSE, batch and accumulation one, frozen "
                         "online text, zero loader workers, and no other mask source, grouped views or fused updates.")
    src=(draft.get("DATASETS") or [{}])[0]
    if src.get("source") != "folder" or not src.get("path"):
        raise ValueError("Subject Boost requires a regular image folder with caption sidecars.")
    strength=flagged[0].get("kohaku_subject_boost_strength",.25)
    if type(strength) not in (int,float) or not math.isfinite(strength) or not 0<strength<=1:
        raise ValueError("Subject Boost strength must be greater than zero and at most one.")
    ext=flagged[0].get("caption_ext") or "txt"
    if ext.lstrip(".")!="txt":
        raise ValueError("Subject Boost preview expects .txt caption sidecars.")
    return {"dataset":src["path"],"caption_ext":"txt","strength":float(strength)}

def host_models(*, settings_file=SETTINGS, env=None):
    environ=os.environ if env is None else env
    raw=environ.get("KOHAKU_SUBJECT_BOOST_MODELS","").strip()
    if not raw and Path(settings_file).is_file():
        data=json.loads(Path(settings_file).read_text(encoding="utf-8-sig"))
        if not isinstance(data,dict):raise ValueError("Kohaku host settings must be an object.")
        raw=data.get("subject_boost_models","")
    if not isinstance(raw,str) or not raw:
        raise ValueError("Subject Boost needs a local model configuration. Set subject_boost_models in "
                         "kohaku_host_settings.json or KOHAKU_SUBJECT_BOOST_MODELS. Do not provide masks manually.")
    loc=Path(raw).expanduser()
    if not loc.is_absolute() or not loc.is_file():
        raise ValueError("Subject Boost model config must be an existing absolute local file.")
    data=json.loads(loc.read_text(encoding="utf-8-sig"))
    if not isinstance(data,dict):raise ValueError("Subject Boost model config must be an object.")
    missing=[];assets=[]
    for k in MODEL_KEYS:
        v=data.get(k)
        if not isinstance(v,str) or not v.strip():
            missing.append(k);continue
        f=Path(v).expanduser()
        if not f.is_absolute(): f=loc.parent/f
        f=f.resolve()
        if not (f.is_dir() if k=="comfy_root" else f.is_file()):
            missing.append(k);continue
        assets.append(f)
        if k=="editor_diffusion" and f.suffix.lower()==".json":
            parts=json.loads(f.read_text(encoding="utf-8-sig"))
            shards=parts.get("parts") if isinstance(parts,dict) else None
            if not isinstance(shards,list) or not shards:
                missing.append("editor_diffusion parts")
                continue
            for shard in shards:
                if not isinstance(shard,str) or Path(shard).name!=shard or ":" in shard or not (f.parent/shard).is_file():
                    missing.append(f"editor_diffusion shard {shard!r}")
                else:assets.append((f.parent/shard).resolve())
    if missing:
        raise ValueError("Subject Boost mask preparation needs local assets: "+", ".join(missing)+". No training started.")
    return loc.resolve(),assets

def eligible_images(policy, images=None):
    from ai_element_boost.subject_identity import identity_input
    images = source_images(policy["dataset"]) if images is None else images
    ext = policy["caption_ext"]
    count=0
    for image in images:
        master=caption_for(image,ext)
        name=image.with_suffix(".name.txt")
        if any(p.is_symlink() or getattr(p,"is_junction",lambda:False)() for p in (image,master,name)):
            raise ValueError("Subject Boost inputs must not be symbolic links.")
        plain=master.read_text(encoding="utf-8-sig") if master.is_file() else ""
        labeled=name.read_text(encoding="utf-8-sig") if name.is_file() else None
        names,_=identity_input(plain,labeled)
        count+=bool(names)
    return count

def prepare(policy, output_root, progress, *, popen=subprocess.Popen, environ=None, preparer_path=None):
    """Called by the trusted local worker before the training model is loaded."""
    src=Path(policy["dataset"]).resolve()
    images=source_images(src)
    count=eligible_images(policy,images)
    if count==0:
        progress.update(info="Subject Boost: no verified names; training ordinary captions only")
        return None
    loc,assets=host_models(env=environ)
    ext=policy["caption_ext"]
    root=(Path(output_root).resolve()/".kohaku_subject_boost_cache")
    if root==src or root.is_relative_to(src):
        raise ValueError("Choose a training output folder outside the Subject Boost dataset.")
    base=Path(__file__).resolve().parent
    tool=Path(preparer_path) if preparer_path is not None else base/"prepare_subject_boost.py"
    pipeline=[base/"ai_element_boost"/item for item in
              ("subject_identity.py","vision.py","editor.py","quality.py","helpers.py")]
    key_data={"v":1,"src":str(src),"settings":digest(loc),
              "code":[digest(tool),digest(Path(__file__)),*[digest(p) for p in pipeline]],
              "assets":[(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in assets],
              "images":[(i.name,digest(i),digest(caption_for(i,ext)) if caption_for(i,ext).is_file() else None,
                         digest(i.with_suffix(".name.txt")) if i.with_suffix(".name.txt").is_file() else None) for i in images]}
    key=hashlib.sha256(json.dumps(key_data,ensure_ascii=True,sort_keys=True).encode()).hexdigest()
    root.mkdir(parents=True,exist_ok=True)
    out=root/key
    if (out/MANIFEST).is_file():
        progress.update(info="Subject Boost: checking cached named-subject masks")
        return out/MANIFEST
    if out.exists():
        raise ValueError("Subject Boost found an incomplete cache; move that incomplete cache out of the way before retrying.")
    stage=root/(key+".working-"+uuid4().hex)
    logs=root/(stage.name+".log")
    progress.update(info=f"Subject Boost: preparing masks for {count} named images")
    mask_python = (loc.parent / json.loads(loc.read_text(encoding="utf-8-sig"))["editor_python"]).resolve()
    cmd=[str(mask_python),"-B",str(tool),"--dataset",str(src),"--output",str(stage),
         "--models",str(loc),"--caption-ext",ext,"--regions","subject"]
    with logs.open("xb") as log:
        child=popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=(os.name!="nt"))
        while True:
            try:
                status=child.wait(timeout=2)
                break
            except subprocess.TimeoutExpired:
                if any(progress.flags()):
                    if os.name=="nt":
                        subprocess.run(["taskkill","/PID",str(child.pid),"/T","/F"],check=False,
                                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                    else:
                        try:os.killpg(child.pid,signal.SIGTERM)
                        except ProcessLookupError:pass
                    try:child.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        if os.name!="nt":
                            try:os.killpg(child.pid,signal.SIGKILL)
                            except ProcessLookupError:pass
                        else:child.kill()
                        child.wait()
                    from core.runner import RequestedStop
                    raise RequestedStop(None)
    if status or not (stage/MANIFEST).is_file():
        raise ValueError(f"Subject Boost mask preparation failed before training (code {status}); check {logs}.")
    if out.exists():
        if not (out/MANIFEST).is_file():raise ValueError("An incomplete Subject Boost cache appeared.")
    else:stage.rename(out)
    progress.update(info="Subject Boost: mask preparation finished; validating regions")
    return out/MANIFEST
