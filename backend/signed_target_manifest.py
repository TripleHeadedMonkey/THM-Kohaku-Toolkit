"""Portable, CPU-only contract shared by signed target producers and trainers."""
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
import json
import math
import re

_HEX = re.compile(r"[a-f0-9]{64}")

@dataclass(frozen=True)
class SignedSlot:
    stem: str
    kind: str
    caption: str


def caption_digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _target_path(root, filename):
    _require(type(filename) is str and bool(re.fullmatch(r"[A-Za-z0-9_.-]+\.png", filename)),
             "Signed target filename must be a plain PNG basename")
    path = (root / filename).resolve()
    _require(path.parent == root and path.is_file(), "Signed target is missing or outside its bank")
    return path


def load_signed_targets(manifest_path, slots, *, source_sha256, coefficient):
    """Validate an entire bank and return {one_based_update: PNG path}.

    The flattened rows carry caption digests; the full caption is in the
    corresponding unique target receipt. No caller should read row['prompt'].
    """
    manifest = Path(manifest_path).resolve(strict=True)
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    _require(type(data) is dict, "Signed target manifest must be an object")
    _require(isinstance(source_sha256, str) and _HEX.fullmatch(source_sha256)
             and data.get("source_sha256") == source_sha256 and "adapter" in data
             and (data["adapter"] is None or data["adapter"] is False),
             "Signed targets must come from the verified frozen base")
    _require(type(coefficient) in (int, float) and math.isfinite(coefficient) and -1 <= coefficient < 0
             and data.get("coefficient") == coefficient, "Signed loss coefficient differs from the recipe")
    _require(bool(slots) and all(type(k) is int and k >= 1 for k in slots), "Invalid expected signed slots")
    by_update, targets, rows = (data.get(key) for key in ("by_update", "targets", "rows"))
    _require(type(by_update) is dict and set(by_update) == {str(k) for k in slots}
             and type(rows) is list and type(targets) is list and len(rows) == len(slots),
             "Signed target manifest has missing or extraneous update slots")
    receipts = {}
    files = set()
    for target in targets:
        _require(type(target) is dict, "Invalid signed target receipt")
        key, name, digest = (target.get(f) for f in ("key", "file", "sha256"))
        _require(type(key) is str and key not in receipts and type(name) is str and name not in files
                 and isinstance(digest, str) and _HEX.fullmatch(digest), "Duplicate or invalid signed target receipt")
        path = _target_path(manifest.parent, name)
        _require(_digest(path) == digest, "Signed target image checksum differs")
        receipts[key] = (target, path)
        files.add(name)
    used = {}
    result = {}
    for row in rows:
        _require(type(row) is dict, "Invalid signed target slot row")
        step = row.get("update")
        _require(type(step) is int and step in slots and step not in result, "Missing, duplicate or invalid signed slot")
        key = by_update[str(step)]
        _require(type(key) is str and key in receipts, "Signed slot references a missing receipt")
        t, path = receipts[key]
        slot = slots[step]
        digest = caption_digest(slot.caption)
        _require(t.get("prompt") == slot.caption and slot.kind in ("name", "full")
                 and t.get("kind") == row.get("caption_kind") == slot.kind
                 and t.get("stem") == row.get("stem") == slot.stem
                 and t.get("caption_sha256") == row.get("caption_sha256") == digest
                 and t["file"] == row.get("file") and t["sha256"] == row.get("sha256"),
                 f"Signed target does not match the planned caption at update {step}")
        result[step] = path
        used.setdefault(key, []).append(step)
    _require(set(used) == set(receipts), "Unused receipt in signed target bank")
    for key, steps in used.items():
        saved = receipts[key][0].get("updates")
        _require(type(saved) is list and all(type(step) is int for step in saved)
                 and sorted(saved) == sorted(steps), "Receipt claims a different set of updates")
    return result
