"""Validation and composition of independently selected update features."""
from dataclasses import dataclass
import json
import math
from pathlib import Path


def _fraction(value, name, *, zero=False):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 or (not zero and value == 0):
        raise ValueError(f"{name} must be {'between zero and one' if zero else 'above zero and at most one'}.")
    return float(value)


def _options(raw, section):
    if raw is None:
        return None
    defaults = json.loads(Path(__file__).with_name("signed_subject_preset.json").read_text(encoding="utf-8"))[section]
    if not isinstance(raw, dict) or type(raw.get("enabled", False)) is not bool:
        raise ValueError(f"{section} must be an object with a boolean enabled setting.")
    unknown = raw.keys() - (defaults.keys() | {"enabled"})
    if unknown:
        raise ValueError(f"Unknown {section} options: {', '.join(sorted(unknown))}.")
    if not raw.get("enabled", False):
        return None
    return defaults | {key: value for key, value in raw.items() if key != "enabled"}


@dataclass(frozen=True)
class UpdateCounts:
    signed: int
    names: int
    overlap: int


def update_options(signed=None, names=None):
    """Return only enabled features, without mutating or inferring other settings."""
    negative = _options(signed, "signed_loss")
    name_only = _options(names, "name_only")
    if negative is not None:
        _fraction(negative["update_fraction"], "Signed Loss update fraction")
        coefficient = negative["coefficient"]
        if type(coefficient) not in (int, float) or not math.isfinite(coefficient) or not -1 <= coefficient < 0:
            raise ValueError("Signed Loss coefficient must be at least -1 and below 0.")
        width, seed = negative["target_width"], negative["target_seed"]
        if type(width) is not int or not 256 <= width <= 1536 or width % 32:
            raise ValueError("Signed Loss target width must be a multiple of 32 from 256 to 1536.")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Signed Loss target seed must be a nonnegative integer below 2^32.")
        steps = negative["target_steps"]
        cfg, shift, skip = (negative[key] for key in ("target_cfg", "target_shift", "target_skip_layers"))
        if type(steps) is not int or not 1 <= steps <= 200:
            raise ValueError("Signed target sampler steps must be an integer from 1 to 200.")
        for value, label, lower, upper in ((cfg, "CFG", 0, 30), (shift, "shift", 0.01, 100)):
            if type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"Signed target {label} must be between {lower} and {upper}.")
        if (not isinstance(skip, list) or len(skip) > 64 or
                any(type(layer) is not int or not 0 <= layer < 256 for layer in skip) or len(set(skip)) != len(skip)):
            raise ValueError("Signed target skip layers must be distinct nonnegative layer indices.")

    if name_only is not None:
        _fraction(name_only["update_fraction"], "Name-only update fraction")
        _fraction(name_only["signed_overlap_fraction"], "Overlap fraction of signed updates", zero=True)
    return {key: value for key, value in (("signed_loss", negative), ("name_only", name_only)) if value is not None}


def target_sampling(options):
    """Do not borrow settings from the unrelated job preview feature."""
    return {
        "SAMPLE_STEPS": options["target_steps"], "SAMPLE_CFG": options["target_cfg"],
        "SAMPLE_SHIFT": options["target_shift"], "SAMPLE_SKIP_LAYERS": options["target_skip_layers"],
    }


def update_counts(options, steps):
    if type(steps) is not int or steps < 1:
        raise ValueError("Training needs at least one update.")
    signed = options.get("signed_loss")
    names = options.get("name_only")

    def count(config):
        return min(steps, max(1, math.floor(steps * config["update_fraction"] + 0.5))) if config else 0

    negatives, named = count(signed), count(names)
    overlap = math.floor(negatives * names["signed_overlap_fraction"] + 0.5) if signed and names else 0
    if overlap > named or negatives + named - overlap > steps:
        raise ValueError("The Signed Loss and Name-only fractions do not fit this run. Adjust their fractions or overlap.")
    return UpdateCounts(negatives, named, overlap)
