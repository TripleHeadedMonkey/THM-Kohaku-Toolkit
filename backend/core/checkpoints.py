"""Single-GPU Kohaku checkpoint discovery, without loading tensor payloads."""
import json
from pathlib import Path
import re

_NAME = re.compile(r'^step_(\d{8})$')
_REQUIRED = ('state.json', 'trainable.safetensors', 'optim.pt', 'rng.0.pt')


def checkpoint_step(path):
    """Return the step for a structurally valid checkpoint, otherwise None.

    Treat missing, empty or inconsistent state as incomplete. Kohaku still
    owns validation and restoration of optimizer, tensor and RNG contents.
    """
    path = Path(path)
    match = _NAME.fullmatch(path.name)
    if match is None:
        return None
    step = int(match.group(1))
    try:
        if not path.is_dir() or any(not (path / name).is_file()
                                  or (path / name).stat().st_size == 0
                                  for name in _REQUIRED):
            return None
        state = json.loads((path / 'state.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict) or type(state.get('step')) is not int or state['step'] != step:
        return None
    return step


def is_complete(path):
    return checkpoint_step(path) is not None


def latest_complete(output_dir):
    """Return the newest structurally valid single-GPU checkpoint."""
    root = Path(output_dir) / 'checkpoints'
    if not root.is_dir():
        return None
    candidates = [(step, path) for path in root.iterdir()
                  if (step := checkpoint_step(path)) is not None]
    return max(candidates, default=(None, None), key=lambda item: item[0])[1]


def require_ema_state(checkpoint, settings):
    """A resumed EMA job needs its original shadow buffers, not a new average."""
    if 'EMA' not in settings:
        return
    spec=settings['EMA']
    file=Path(checkpoint)/'ema.safetensors'
    if not spec:
        if file.is_file():
            raise ValueError('The checkpoint uses EMA; keep EMA enabled when resuming')
        return
    if not file.is_file() or not file.stat().st_size:
        raise ValueError('The checkpoint has no EMA state; exact EMA resume is unavailable')
    if isinstance(spec,dict) and spec.get('kind')=='constant':
        decay=spec.get('decay')
    else:
        decay=spec
    if type(decay) not in (int,float):
        return  # Other native EMA formats are validated by their native loader.
    from safetensors import SafetensorError, safe_open
    try:
        with safe_open(str(file),framework='pt',device='cpu') as tensors:
            keys=tensors.keys()
    except (OSError,SafetensorError) as exc:
        raise ValueError('The checkpoint EMA state is unreadable') from exc
    expected=f'ema{decay:g}/'
    if not keys or not all(key.startswith(expected) for key in keys):
        raise ValueError('EMA decay does not match the checkpoint; keep the original decay when resuming')
