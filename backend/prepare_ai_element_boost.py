"""Offline, opt-in Qwen cache preparation. Run before starting the Toolkit job."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageOps

from ai_element_boost_cache import CACHE_FILE, CACHE_FORMAT, caption_for, digest, source_images, validate_cache

TOOLS = Path(__file__).resolve().parent / "ai_element_boost"


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path, help="New directory outside the dataset")
    cli.add_argument("--models", required=True, type=Path, help="Local model paths JSON (see docs)")
    cli.add_argument("--caption-ext", default="txt")
    cli.add_argument("--regions", choices=("face","character","both"), default="both")
    a = cli.parse_args()
    data, out = a.dataset.resolve(), a.output.resolve()
    if out.exists() or out == data or out in data.parents or data in out.parents:
        cli.error("Choose a new output folder outside the dataset.")
    inputs = source_images(data)
    settings = json.loads(a.models.read_text(encoding="utf-8-sig"))
    required = ("vision_exe","vision_model","vision_projector","editor_python","comfy_root","editor_diffusion","editor_encoder","editor_vae")
    for key in required:
        candidate = settings.get(key)
        if not isinstance(candidate, str):
            cli.error(f"Missing path in model config: {key}")
        p = Path(candidate).expanduser()
        if not p.is_absolute():
            p = a.models.resolve().parent / p
        p = p.resolve()
        if not (p.is_dir() if key=="comfy_root" else p.is_file()):
            cli.error(f"Not found: {key}: {p}")
        settings[key] = str(p)
    for key in ("editor_encoder","editor_vae"):
        if Path(settings[key]).suffix.lower()!=".safetensors":
            cli.error(f"{key} must be a safetensors file.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        settings["port"] = sock.getsockname()[1]
    settings["regions"] = a.regions
    out.parent.mkdir(parents=True, exist_ok=True)
    # Retain logs/receipts for reproducibility, not duplicate inputs or model weights.
    with tempfile.TemporaryDirectory(prefix=".element-boost-work-", dir=out.parent) as tmp:
        w = Path(tmp)
        write_json(w/"settings.json", settings)
        manifest, fingerprints = [], {}
        for i, file in enumerate(inputs):
            ident = f"image-{i:06d}"
            p=w/ident
            p.mkdir()
            caption = caption_for(file, a.caption_ext)
            cap = caption.read_bytes() if caption.is_file() else b""
            (p/"caption.txt").write_text(cap.decode("utf-8-sig"),encoding="utf-8")
            scene=ImageOps.exif_transpose(Image.open(file)).convert("RGB")
            scene.save(p/"scene.png")
            sw,sh=(max(1,round(d*768/max(scene.size))) for d in scene.size)
            tw,th=(sw+31)//32*32,(sh+31)//32*32
            ox,oy=(tw-sw)//2,(th-sh)//2
            canvas=Image.new("RGB",(tw,th),(153,139,179))
            canvas.paste(scene.resize((sw,sh),Image.Resampling.LANCZOS),(ox,oy))
            canvas.save(p/"scene.input.png")
            write_json(p/"scene.transform.json",{"working":[sw,sh],"offset":[ox,oy]})
            manifest.append(dict(id=ident,image=file.name))
            fingerprints[file.name]=dict(image_sha256=digest(file),caption_sha256=digest(caption) if caption.is_file() else None)
        write_json(w/"manifest.json",manifest)
        write_json(w/"dev-manifest.json",[])
        steps=((sys.executable,"vision.py","plan"),(settings["editor_python"],"editor.py",None),(sys.executable,"vision.py","review"))
        for program,script,stage in steps:
            if stage!="plan" and not any(
                any(a.regions=="both" or n["kind"]==a.regions for n in json.loads((w/item["id"]/"hierarchy.json").read_text())["regions"])
                for item in manifest
            ):
                if stage=="review":
                    write_json(w/"dataset-review.json",{item["id"]:{} for item in manifest})
                continue
            print(f"AI Element Boost: {stage or 'render'}",flush=True)
            cmd=[program,"-B","-u",str(TOOLS/script),str(w)]
            if stage:
                cmd.append(stage)
            if stage is not None:
                subprocess.run(cmd,check=True)
                continue
            # Prepare jobs are separate processes; never fill the system disk during model paging.
            system = Path.home().anchor
            if sys.platform == 'win32':
                time.sleep(15)  # let Windows release the caption model's commit before loading the editor
            try:
                with subprocess.Popen(cmd) as child:
                    try:
                        while child.poll() is None:
                            free = (shutil.disk_usage(w).free, shutil.disk_usage(system).free)
                            if min(free)<2_000_000_000:
                                child.terminate()
                                child.wait()
                                if (w/"mask-stage-complete.json").is_file():
                                    print("Mask files are complete; stopped editor cleanup to recover disk space.",flush=True)
                                    break
                                raise RuntimeError(f"AI Element Boost stopped for low disk space (workspace/system free bytes: {free}); free space and retry.")
                            time.sleep(1)
                    finally:
                        if child.poll() is None:
                            child.terminate()
                    if child.returncode and not (w/"mask-stage-complete.json").is_file():
                        raise subprocess.CalledProcessError(child.returncode,cmd)
                    if not (w/"mask-stage-complete.json").is_file():
                        raise RuntimeError("The editor did not finish writing its mask files.")
                    for _ in range(45):
                        if shutil.disk_usage(system).free>=4_000_000_000:
                            break
                        time.sleep(1)
                    else:
                        raise RuntimeError("Mask files were written, but the system still has too little free space for review.")
            except KeyboardInterrupt:
                raise SystemExit(130)
        review=json.loads((w/"dataset-review.json").read_text(encoding="utf-8"))
        publish=w/"complete"
        publish.mkdir()
        for i in manifest:
            ident,name=i["id"],i["image"]
            p=w/ident
            tree=json.loads((p/"hierarchy.json").read_text(encoding="utf-8"))
            with Image.open(p/"scene.png") as source:
                mask=np.zeros((source.height,source.width),dtype=bool)
            used=[]
            for node in tree["regions"]:
                key=node["id"]
                for tag in ("cleaned","cutout","focused","guided"):
                    check=review[ident].get(key if tag=="cutout" else f"{key}.{tag}")
                    # If cleanup was required, never fall back to the known detached-object original.
                    if tag=="cutout" and (p/f"{key}.cleaned.png").exists():
                        continue
                    if not check or not check["accepted"]:
                        continue
                    with Image.open(p/f"{key}.{tag}.png") as cutout:
                        mask |= np.asarray(cutout.getchannel("A"))>=128
                    used.append({"kind":node["kind"],"variant":tag,"phrase":node["phrase"]})
                    break
            row=fingerprints[name]
            row.update(mask=None,regions=used)
            if mask.any():
                destination=publish/(Path(name).stem+".png")
                Image.fromarray(mask.astype(np.uint8)*255).save(destination)
                row.update(mask=destination.name,mask_sha256=digest(destination))
            print(f"{name}: {len(used)} regions" if used else f"{name}: no accepted region; keep full image",flush=True)
        write_json(publish/CACHE_FILE,{"format":CACHE_FORMAT,"regions":a.regions,"images":fingerprints})
        validate_cache(publish,data,a.caption_ext)
        publish.rename(out)
        print(f"AI Element Boost cache ready: {out}",flush=True)


if __name__=="__main__":
    main()
