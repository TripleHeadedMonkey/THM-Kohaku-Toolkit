"""Generate missing signed targets on the frozen MOSS Base in a separate process."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from time import monotonic
from uuid import uuid4

from signed_target_manifest import caption_digest, load_signed_targets
from run_signed_subject_boost import read, sha, expected_slots


def target_inventory(slots, width, seed):
    """Keep identical full-caption targets reusable; isolate each name-only slot."""
    if not slots or type(width) is not int or width < 256 or width > 1536 or width % 32:
        raise ValueError("Target width must be a multiple of 32 from 256 to 1536")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Target seed must be a 32-bit nonnegative integer")
    unique, by_update = {}, {}
    for step, slot in sorted(slots.items()):
        fields = [seed, slot.stem, slot.kind, slot.caption, step if slot.kind == "name" else None]
        digest = hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode("utf-8")).hexdigest()
        key = f"target-{digest}"
        row = unique.setdefault(key, dict(key=key, file=key+".png", stem=slot.stem, kind=slot.kind,
                                          prompt=slot.caption, caption_sha256=caption_digest(slot.caption),
                                          seed=int(digest[:8],16), updates=[]))
        row["updates"].append(step)
        by_update[str(step)] = key
    return list(unique.values()), by_update


def _atomic(path, value, *, png=False):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        name = Path(tmp.name)
        try:
            if png:
                value.save(tmp, format="PNG")
            else:
                tmp.write(json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8"))
        except BaseException:
            tmp.close()
            name.unlink(missing_ok=True)
            raise
    try:
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def _bank(base, receipts, coefficient=-.5):
    by_key = {row["key"]: row for row in receipts}
    rows = []
    for step, key in base["by_update"].items():
        receipt = by_key[key]
        rows.append(dict(update=int(step), stem=receipt["stem"], file=receipt["file"], sha256=receipt["sha256"],
                         caption_kind=receipt["kind"], caption_sha256=receipt["caption_sha256"]))
    return dict(base, coefficient=coefficient, targets=receipts, rows=rows)


def render_config_digest(config):
    """Ignore job bookkeeping only; every setting that can affect targets stays bound."""
    recipe = {key: value for key, value in config.items()
              if key not in {"RUN_NAME", "OUTPUT_DIR", "CACHE_DIR", "RESUME"}}
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")).hexdigest()


def compatible_target_bank(previous, base, original_config_digest):
    if "render_config_sha256" in previous:
        return all(previous.get(k) == v for k, v in base.items())
    # Read older banks without rewriting their manifests or trusting relocated inputs.
    return previous.get("draft_config_sha256") == original_config_digest and all(
        previous.get(k) == v for k, v in base.items() if k != "render_config_sha256"
    )


def render_bank(config, slots, plan_path, config_path, output, width, seed, coefficient=-.5):
    from PIL import Image
    if type(coefficient) not in (int,float) or not math.isfinite(coefficient) or not -1 <= coefficient < 0:
        raise ValueError("Signed Loss coefficient must be at least -1 and below 0")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output).free < 10*2**30:
        raise ValueError("At least 10 GiB free is required in the target workspace")
    if config.get("VARIANT","base") != "base" or config.get("EDIT_TRAINING") or config.get("EDIT_SAMPLE_IMAGES"):
        raise ValueError("Signed target generation requires plain MOSS Base without references")
    wanted, updates = target_inventory(slots,width,seed)
    base = dict(source="frozen MOSS Base generator", source_sha256=sha(Path(config["WEIGHTS"])), adapter=None,
                text_encoder_sha256=sha(Path(config["TEXT_ENCODER"])), vae_sha256=sha(Path(config["VAE"])),
                slots_sha256=sha(plan_path), render_config_sha256=render_config_digest(config), resolution=[width,width],
                render={k:config.get(k) for k in ("SAMPLE_STEPS","SAMPLE_CFG","SAMPLE_SHIFT","SAMPLE_SKIP_LAYERS")},
                by_update=updates)
    manifest = output / "manifest.json"
    if manifest.exists():
        previous=read(manifest)
        if not compatible_target_bank(previous, base, sha(config_path)):
            raise ValueError("Existing target bank belongs to a different recipe; choose a new workspace")
        load_signed_targets(manifest,slots,source_sha256=base["source_sha256"],coefficient=coefficient)
        print(f"Reusing all {len(wanted)} verified signed targets.",flush=True)
        return
    provenance = hashlib.sha256(json.dumps(base,sort_keys=True).encode("utf-8")).hexdigest()
    receipts={}
    for spec in wanted:
        side=output/(spec["key"]+".json")
        if not side.exists():
            continue
        record=read(side)
        image=output/spec["file"]
        if (any(record.get(k)!=v for k,v in spec.items()) or record.get("provenance_sha256")!=provenance
            or not image.is_file() or sha(image)!=record.get("sha256")):
            raise ValueError(f"Refusing to reuse a damaged or stale target: {spec['file']}")
        with Image.open(image) as im:
            if im.size!=(width,width) or im.format!="PNG":
                raise ValueError("Existing target is not the expected PNG format")
            im.verify()
        receipts[spec["key"]]=record

    if len(receipts)!=len(wanted):
        # The frozen renderer is a fresh process. Reuse the queue's registry so
        # translated native configs can validate without inheriting their parent.
        from engines.kohaku import register_compatibility
        register_compatibility()
        import torch
        from kohakumoss.training import entry
        from kohakumoss.training.build.loop import PipelineImages, sample_settings
        from kohakumoss.inference.pipeline import MossPipeline
        preview=dict(config, OUTPUT_DIR=str(output.parent/"signed-generator-runs"),
                     CACHE_DIR=str(output.parent/"signed-generator-cache"), RUN_NAME="frozen-"+uuid4().hex,
                     INIT_FROM="", RESUME="", BLANK_PRESERVE_WEIGHT=0., TEACHER="", STEPS=1,
                     SAMPLE_EVERY=1, SAMPLE_AT_START=True, FINAL_CHECKPOINT=False, SAVE_FORMAT="none",
                     POSITIVE_CONTRAST_ENABLED=False, CAPTION_PRIORITY_SCHEDULE=[],
                     SAMPLE_PROMPTS=[wanted[0]["prompt"]], SAMPLE_SEEDS=[wanted[0]["seed"]],
                     SAMPLE_SIZE=[width,width])
        if "POSITIVE_CONTRAST_SCHEDULE" in preview:
            preview["POSITIVE_CONTRAST_SCHEDULE"]=None
        original=entry.build_model

        class StopBeforeTraining(Exception):
            pass

        def build(k,device,prec,*args,**kwargs):
            built=original(k,device,prec,*args,**kwargs)
            built.trainable.set_multiplier(0.)
            built.backbone.eval()
            pipe=MossPipeline.from_components(built.backbone,built.text_encoder,built.vae,
                    memory_plan=built.plan,weight_stream=built.engines.weight_stream)
            render=PipelineImages(pipe,entry.autocast_factory(prec,device),positive_contrast=None)
            opts=sample_settings(k,None)
            if "edit_sample_images" in opts or "static_noise_file" in opts:
                raise ValueError("Unexpected reference images or static noise in target generator")
            for i,spec in enumerate(wanted,1):
                key=spec["key"]
                if key in receipts:
                    continue
                if shutil.disk_usage(output).free < 2*2**30:
                    raise ValueError("Disk protection stopped target rendering")
                started=monotonic()
                with torch.no_grad():
                    images=render(**dict(opts,prompts=[spec["prompt"]],seeds=[spec["seed"]]))
                if len(images)!=1 or images[0].size!=(width,width):
                    raise ValueError("Unexpected frozen model output")
                path=output/spec["file"]
                _atomic(path,images[0].convert("RGB"),png=True)
                with Image.open(path) as image:
                    image.verify()
                receipt=dict(spec,provenance_sha256=provenance,sha256=sha(path),seconds=monotonic()-started)
                _atomic(output/(key+".json"),receipt)
                receipts[key]=receipt
                print(f"Frozen targets ready: {i}/{len(wanted)}",flush=True)
            raise StopBeforeTraining

        entry.build_model=build
        try:
            entry.run(preview)
        except StopBeforeTraining:
            pass
        else:
            raise RuntimeError("Frozen-target generation was not isolated from optimization")
        finally:
            entry.build_model=original

    _atomic(manifest,_bank(base,[receipts[x["key"]] for x in wanted],coefficient))
    load_signed_targets(manifest,slots,source_sha256=base["source_sha256"],coefficient=coefficient)
    print(f"Verified {len(wanted)} fresh targets for {len(slots)} signed updates.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("config","plan","caption-bank","output"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--width",required=True,type=int)
    p.add_argument("--coefficient",type=float,default=-.5)
    p.add_argument("--seed",required=True,type=int)
    a=p.parse_args()
    cfg,plan=read(a.config),read(a.plan)
    bank={p.stem:read(p) for p in a.caption_bank.glob("*.json")}
    render_bank(cfg,expected_slots(bank,plan),a.plan,a.config,a.output,a.width,a.seed,a.coefficient)


if __name__=="__main__":
    main()
