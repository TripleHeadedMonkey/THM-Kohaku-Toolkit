"""Bridge to the opt-in native fixed contrast schedule; no local fallback."""
from importlib import import_module
from math import isfinite

OPTION = 'POSITIVE_CONTRAST_SCHEDULE'
CAPABILITY = 'positive_contrast_schedule_v1'
MISSING = ('Fixed positive contrast schedules require a KohakuMossTrainer build with '
           'the native contrast-schedule capability. The current pinned trainer does '
           'not provide it. Clear the keyframes to use the existing scalar contrast.')


def keyframes(raw):
    if raw is None or (isinstance(raw, (list, tuple)) and not raw):
        return None
    if not isinstance(raw, (list, tuple)) or not 1 <= len(raw) <= 64:
        raise ValueError('Fixed contrast schedule must contain 1 to 64 [checkpoint step, strength] pairs.')
    out = []
    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError('Each fixed contrast keyframe must be [checkpoint step, strength].')
        step, strength = row
        if type(step) is not int or (step != 0 if not out else step <= out[-1][0]):
            raise ValueError('Fixed contrast keyframes must start at step 0 and strictly increase.')
        if type(strength) not in (int, float) or not 0 <= strength <= 10 or not isfinite(strength):
            raise ValueError('Fixed contrast strength must be a finite number from 0 to 10.')
        out.append([step, float(strength)])
    return out


def require_native(settings):
    """Give an actionable failure before queue/model setup for a legacy trainer."""
    normalized = keyframes(settings.get(OPTION))
    if normalized is None:
        return None
    try:
        native = import_module('kohakumoss.training.contrast_schedule')
        knobs = import_module('kohakumoss.training.knobs')
    except ImportError as exc:
        raise ValueError(MISSING) from exc
    validate = getattr(native, 'schedule_problems', None)
    if getattr(native, 'KEY', None) != CAPABILITY or OPTION not in getattr(knobs, 'KNOWN', ()) or not callable(validate):
        raise ValueError(MISSING)
    # The native profile harness preflights the translated draft directly.
    # Its omitted DEVICES becomes [0] when native defaults are loaded; never
    # replace a deliberately supplied (possibly unsupported) selection.
    errors = validate({'DEVICES': [0], **settings, OPTION: normalized})
    if errors:
        raise ValueError('; '.join(errors))
    return normalized


def prepare_bridge(draft, arch, *, compile_model=False, edit_mode=False):
    normalized = keyframes(draft.pop(OPTION, None))
    if normalized is None:
        return False  # keep the key absent for older scalar trainers
    if arch != 'moss_image:base' or edit_mode:
        raise ValueError('Fixed contrast schedules require ordinary MOSS Base, not Edit or SFT.')
    if compile_model:
        raise ValueError('Fixed contrast schedules do not support model compilation.')
    # In this bridge every worker gets exactly one selected GPU and no other
    # encoding device. Validate the actual translated objective/plan here as well.
    candidate = {'DEVICES': [0], 'PARALLEL': 'none', 'DRIVER': 'native', **draft,
                 OPTION: normalized, 'VARIANT': 'base'}
    require_native(candidate)
    draft.update({OPTION: normalized, 'VARIANT': 'base'})
    return True
