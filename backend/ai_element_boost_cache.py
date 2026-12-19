"""Versioned, local AI Element Boost masks. A missing mask leaves loss uniform."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


CACHE_FILE = "element-boost-cache.json"
CACHE_FORMAT = "thm-qwen-element-boost-v1"
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def digest(path):
    with Path(path).open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def source_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError("AI Element Boost requires a regular dataset folder.")
    images = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES),
                    key=lambda p: p.name.casefold())
    if not images or len({p.stem.casefold() for p in images}) != len(images):
        raise ValueError("Use a flat dataset folder with at least one image and unique mask filenames.")
    if any(p.is_file() and p.suffix.lower() in IMAGE_TYPES
           for d in folder.iterdir() if d.is_dir() for p in d.rglob("*")):
        raise ValueError("AI Element Boost v1 supports flat dataset folders only.")
    return images


def caption_for(image, extension):
    extension = str(extension).lstrip(".")
    if not extension.isalnum():
        raise ValueError("AI Element Boost requires a simple caption file extension such as txt.")
    return image.with_suffix("." + extension)


def validate_cache(folder, source, extension="txt"):
    from PIL import Image, ImageOps
    cache, source = Path(folder).resolve(), Path(source).resolve()
    if cache == source or cache in source.parents or source in cache.parents:
        raise ValueError("Keep the AI Element Boost cache outside the dataset folder.")
    try:
        manifest = json.loads((cache / CACHE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError("Select a completed AI Element Boost cache folder.") from error
    if not isinstance(manifest, dict) or manifest.get("format") != CACHE_FORMAT:
        raise ValueError("AI Element Boost cache format is unsupported.")
    rows = manifest.get("images")
    if not isinstance(rows, dict):
        raise ValueError("AI Element Boost cache has no image index.")
    images = source_images(source)
    if set(rows) != {p.name for p in images}:
        raise ValueError("Dataset and AI Element Boost cache image lists differ; prepare the cache again.")
    expected_masks = set()
    for image in images:
        row = rows[image.name]
        if not isinstance(row, dict):
            raise ValueError("Invalid AI Element Boost cache entry.")
        caption = caption_for(image, extension)
        if row.get("caption_sha256") != (digest(caption) if caption.is_file() else None) or row.get("image_sha256") != digest(image):
            raise ValueError(f"Dataset image or caption changed since preparation: {image.name}")
        name = row.get("mask")
        if name is None:
            continue
        if name != image.stem + ".png":
            raise ValueError(f"Invalid AI Element Boost mask name for {image.name}.")
        expected_masks.add(name)
        mask = cache / name
        if not mask.is_file() or mask.is_symlink() or digest(mask) != row.get("mask_sha256"):
            raise ValueError(f"AI Element Boost mask was changed or is missing: {name}")
        try:
            with Image.open(image) as original, Image.open(mask) as alpha:
                if alpha.format != "PNG" or alpha.mode != "L" or alpha.size != ImageOps.exif_transpose(original).size:
                    raise ValueError(f"Invalid AI Element Boost mask dimensions or format: {name}")
        except OSError as error:
            raise ValueError(f"Unreadable AI Element Boost mask: {name}") from error
    if {f.name for f in cache.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_TYPES} != expected_masks:
        raise ValueError("AI Element Boost cache contains unexpected images or masks.")
    return digest(cache / CACHE_FILE)
