"""Prepare a local, reviewed named-subject mask cache without changing the dataset."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

from PIL import Image, ImageOps

from ai_element_boost_cache import caption_for, digest, source_images
from ai_element_boost.subject_identity import grounded, identity_input

FORMAT = "thm-named-subject-boost-v1"
MANIFEST = "subject-boost-manifest.json"
TOOLS = Path(__file__).resolve().parent / "ai_element_boost"
MODEL_KEYS = ("vision_exe", "vision_model", "vision_projector", "editor_python", "comfy_root",
              "editor_diffusion", "editor_encoder", "editor_vae")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2), encoding="utf-8")


def resolve_models(model_config):
    config = read_json(model_config)
    if not isinstance(config, dict):
        raise ValueError("Subject Boost model configuration must be an object.")
    settings = {}
    missing = []
    for key in MODEL_KEYS:
        raw = config.get(key)
        if not isinstance(raw, str) or not raw.strip():
            missing.append(key)
            continue
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = model_config.parent / path
        path = path.resolve()
        if not (path.is_dir() if key == "comfy_root" else path.is_file()):
            missing.append(f"{key}: {path}")
        settings[key] = str(path)
    if missing:
        raise ValueError("Missing local Subject Boost model/runtime assets: " + "; ".join(missing))
    for key in ("editor_encoder", "editor_vae"):
        if Path(settings[key]).suffix.lower() != ".safetensors":
            raise ValueError(f"{key} must be a local safetensors file.")
    diffusion = Path(settings["editor_diffusion"])
    if diffusion.suffix.lower() == ".json":
        shard_config = read_json(diffusion)
        parts = shard_config.get("parts") if isinstance(shard_config, dict) else None
        if not isinstance(parts, list) or not parts:
            raise ValueError("editor_diffusion shard manifest needs a nonempty parts array.")
        seen = set()
        for part in parts:
            if (
                not isinstance(part, str) or Path(part).name != part or ":" in part
                or Path(part).suffix.lower() != ".safetensors" or part.casefold() in seen
                or not diffusion.with_name(part).is_file()
            ):
                raise ValueError(f"Invalid or missing editor diffusion shard: {part!r}")
            seen.add(part.casefold())
    elif diffusion.suffix.lower() != ".safetensors":
        raise ValueError("editor_diffusion must be a local safetensors file or shard manifest.")
    return settings


def collect_rows(dataset, caption_ext):
    if not dataset.is_dir():
        raise ValueError("Subject Boost requires a regular dataset folder.")
    unsupported = sorted(p.name for p in dataset.iterdir() if p.is_file() and
                         p.suffix.lower() in {".tif", ".tiff", ".jxl", ".avif"})
    if unsupported:
        raise ValueError("Subject Boost preview supports JPEG, PNG, WebP, and BMP; unsupported: " +
                         ", ".join(unsupported[:5]))
    rows = []
    for index, image in enumerate(source_images(dataset)):
        cap = caption_for(image, caption_ext)
        if image.resolve().parent != dataset or (cap.exists() and cap.resolve().parent != dataset):
            raise ValueError(f"Input symlink points outside the dataset: {image.name}")
        caption = cap.read_text(encoding="utf-8-sig") if cap.is_file() else ""
        name_file = image.with_suffix(".name.txt")
        if name_file.exists() and name_file.resolve().parent != dataset:
            raise ValueError(f"Name-only caption points outside the dataset: {name_file.name}")
        name_caption = name_file.read_text(encoding="utf-8-sig") if name_file.is_file() else None
        names, source_text = identity_input(caption, name_caption)
        rows.append({
            "id": f"image-{index:06d}", "source": image, "caption_file": cap, "caption": caption,
            "source_text": source_text, "approved_names": names, "name_file": name_file,
            "name_fingerprint": digest(name_file) if name_file.is_file() else None,
            "fingerprint": {"image_sha256": digest(image), "caption_sha256": digest(cap) if cap.is_file() else None, "regions": []},
        })
    return rows


def stage_scene(source, work):
    with Image.open(source) as raw:
        scene = ImageOps.exif_transpose(raw).convert("RGB")
    scene.save(work / "scene.png")
    sw, sh = (max(1, round(d*768/max(scene.size))) for d in scene.size)
    tw, th = (sw+31)//32*32, (sh+31)//32*32
    ox, oy = (tw-sw)//2, (th-sh)//2
    canvas = Image.new("RGB", (tw, th), (153, 139, 179))
    canvas.paste(scene.resize((sw, sh), Image.Resampling.LANCZOS), (ox, oy))
    canvas.save(work / "scene.input.png")
    write_json(work / "scene.transform.json", {"working": [sw, sh], "offset": [ox, oy]})


def run_stages(work, settings, jobs):
    env = os.environ.copy()
    scratch = work / "scratch"
    scratch.mkdir()
    for key in ("TEMP", "TMP", "TMPDIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
        env[key] = str(scratch)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    vision = [sys.executable, "-B", "-u", str(TOOLS / "vision.py"), str(work)]
    editor = [settings["editor_python"], "-B", "-u", str(TOOLS / "editor.py"), str(work)]
    print("Subject Boost: locating named regions", file=sys.stderr, flush=True)
    subprocess.run(vision + ["plan"], check=True, env=env)
    if not any(read_json(work / job["id"] / "hierarchy.json")["regions"] for job in jobs):
        write_json(work / "dataset-review.json", {job["id"]: {} for job in jobs})
        return
    print("Subject Boost: building named-region masks", file=sys.stderr, flush=True)
    if sys.platform == "win32":
        time.sleep(15)
    system = Path.home().anchor or "/"
    with subprocess.Popen(editor, env=env) as child:
        try:
            while child.poll() is None:
                free = (shutil.disk_usage(work).free, shutil.disk_usage(system).free)
                if min(free) < 2_000_000_000:
                    raise RuntimeError(f"Subject Boost stopped for low disk space (workspace/system free bytes: {free}).")
                time.sleep(1)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, editor)
    if not (work / "mask-stage-complete.json").is_file():
        raise RuntimeError("The local image editor did not finish writing its mask files.")
    print("Subject Boost: reviewing cutout alignment and leakage", file=sys.stderr, flush=True)
    subprocess.run(vision + ["review"], check=True, env=env)


def reviewed_regions(row, work, output, receipts):
    if not row["approved_names"]:
        return []
    item = work / row["id"]
    tree = read_json(item / "hierarchy.json")
    checked = receipts.get(row["id"], {})
    used = []
    seen = set()
    with Image.open(item / "scene.png") as raw:
        source = raw.convert("RGB")
    for node in tree["regions"]:
        key = node["id"]
        if not re.fullmatch(r"person-[1-9][0-9]*", key) or key in seen or node["kind"] != "character":
            continue
        seen.add(key)
        name = grounded(row["approved_names"], node.get("name"), node.get("phrase"), row["source_text"])
        if not name:
            continue
        for tag in ("cleaned", "cutout", "focused", "guided"):
            if tag == "cutout" and (item / f"{key}.cleaned.png").exists():
                continue
            result = checked.get(key if tag == "cutout" else f"{key}.{tag}", {})
            if result.get("accepted") is not True or result.get("kind") != "character":
                continue
            path = item / f"{key}.{tag}.png"
            if not path.is_file():
                continue
            with Image.open(path) as cutout:
                if cutout.mode != "RGBA" or cutout.size != source.size or cutout.convert("RGB").tobytes() != source.tobytes():
                    continue
                mask = cutout.getchannel("A").point(lambda alpha: 255 if alpha >= 128 else 0)
            if not .0003 <= mask.histogram()[255] / (mask.width * mask.height) <= .90:
                continue
            relative = f"masks/{row['id']}-{key}.png"
            dest = output / relative
            mask.save(dest)
            used.append({"name": name, "caption": name, "mask": relative, "sha256": digest(dest)})
            break
    return used


def prepare(dataset, output, models, caption_ext="txt", *, check=False, stages=run_stages):
    dataset, output, models = Path(dataset).resolve(), Path(output).resolve(), Path(models).resolve()
    if output.exists() or output == dataset or output in dataset.parents or dataset in output.parents:
        raise ValueError("Choose a new output directory outside the dataset.")
    rows = collect_rows(dataset, caption_ext)
    selected = [row for row in rows if row["approved_names"]]
    report = {"images": len(rows), "named_images": len(selected)}
    settings = resolve_models(models) if selected else {}
    if check:
        return report
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".subject-boost-work-", dir=output.parent) as temporary:
        work = Path(temporary)
        prepared = work / "complete"
        (prepared / "masks").mkdir(parents=True)
        if selected:
            if min(shutil.disk_usage(work).free, shutil.disk_usage(Path.home().anchor or "/").free) < 2_000_000_000:
                raise RuntimeError("Subject Boost needs at least 2 GB free on both workspace and system drives.")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                settings["port"] = sock.getsockname()[1]
            settings.update(regions="character", subject_boost_mode="named")
            jobs = []
            for row in selected:
                job = {key: row[key] for key in ("id", "approved_names")}
                job["image"] = row["source"].name
                jobs.append(job)
                item = work / row["id"]
                item.mkdir()
                (item / "caption.txt").write_text(row["source_text"], encoding="utf-8")
                stage_scene(row["source"], item)
            write_json(work / "settings.json", settings)
            write_json(work / "manifest.json", jobs)
            write_json(work / "dev-manifest.json", [])
            stages(work, settings, jobs)
            receipts = read_json(work / "dataset-review.json")
        else:
            receipts = {}
        images = {}
        mask_counts = Counter()
        for row in rows:
            fp = row["fingerprint"]
            if (
                digest(row["source"]) != fp["image_sha256"] or
                (digest(row["name_file"]) if row["name_file"].is_file() else None) != row["name_fingerprint"] or
                (digest(row["caption_file"]) if row["caption_file"].is_file() else None) != fp["caption_sha256"]
            ):
                raise RuntimeError(f"Dataset changed during mask preparation: {row['source'].name}")
            fp["name_caption_sha256"] = row["name_fingerprint"]
            fp["regions"] = reviewed_regions(row, work, prepared, receipts)
            images[row["source"].name] = fp
            mask_counts["regions"] += len(fp["regions"])
            mask_counts["boosted_images"] += bool(fp["regions"])
        write_json(prepared / MANIFEST, {"format": FORMAT, "images": images})
        prepared.rename(output)
    return {**report, **mask_counts, "manifest": str(output / MANIFEST)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--caption-ext", default="txt")
    parser.add_argument("--regions", choices=("subject",), default="subject")
    parser.add_argument("--check", action="store_true", help="Validate model availability and count eligible images without preparing masks.")
    args = parser.parse_args()
    try:
        report = prepare(args.dataset, args.output, args.models, args.caption_ext, check=args.check)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Subject Boost preparation failed: {exc}\n")
    print(json.dumps(report, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
