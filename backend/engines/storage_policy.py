"""Host storage reserves are separate from training recipes and checkpoints."""
import json
import math
from pathlib import Path
from shutil import disk_usage

from engines.host_settings import SETTINGS

_MINIMUM_GIB = {
    "scheduled_training": 20,
    "signed_target_workspace": 10,
    "signed_target_rendering": 2,
}


def reserve_gib(stage, *, settings_file=SETTINGS):
    floor = _MINIMUM_GIB[stage]
    try:
        config = json.loads(Path(settings_file).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return floor
    except (OSError, ValueError) as exc:
        raise ValueError("Cannot read Kohaku host storage settings.") from exc
    if not isinstance(config, dict):
        raise ValueError("Kohaku host settings must be an object.")
    overrides = config.get("storage_reserve_gib", {})
    if not isinstance(overrides, dict) or overrides.keys() - _MINIMUM_GIB.keys():
        raise ValueError("storage_reserve_gib must contain only known storage stages.")
    reserve = overrides.get(stage, floor)
    if type(reserve) not in (int, float) or not math.isfinite(reserve) or reserve < floor:
        raise ValueError(f"Host reserve for {stage} must be at least {floor} GiB.")
    return reserve


def require_free_space(path, stage, *, settings_file=SETTINGS):
    reserve = reserve_gib(stage, settings_file=settings_file)
    if disk_usage(path).free < reserve * 2**30:
        raise ValueError(f"{stage.replace('_', ' ').capitalize()} requires at least {reserve:g} GiB free.")
