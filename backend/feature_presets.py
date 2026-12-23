"""Shared data-backed defaults for CLI, queue, and job-form training features."""
from copy import deepcopy
import json
from pathlib import Path

_PRESETS = json.loads(Path(__file__).with_name("signed_subject_preset.json").read_text(encoding="utf-8"))


def tested_preset(feature):
    """Return a fresh preset so a job cannot change another job's defaults."""
    return deepcopy(_PRESETS[feature])


SIGNED_COEFFICIENT = _PRESETS["signed_loss"]["coefficient"]
SIGNED_TARGET_WIDTH = _PRESETS["signed_loss"]["target_width"]
SIGNED_TARGET_SEED = _PRESETS["signed_loss"]["target_seed"]
SUBJECT_BOOST_STRENGTH = _PRESETS["subject_boost"]["strength"]
