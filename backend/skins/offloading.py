"""Translate percentage-based offloading into Kohaku's block streaming plans."""
import json
import math
from pathlib import Path
from kohakumoss.types.arch import PRESETS


def slots(depth, percentage):
    if type(percentage) not in (float, int) or not math.isfinite(percentage) or not 0 <= percentage <= 1:
        raise ValueError('Offload percentage must be a finite number between 0 and 1')
    if percentage == 0:
        return 0
    return min(depth, max(2, math.ceil(depth * (1.0 - percentage))))


def text_depth(encoder, plato_config):
    if plato_config:
        config = Path(plato_config) / 'config.json'
    elif encoder and Path(encoder).is_dir():
        config = Path(encoder) / 'config.json'
    else:
        from kohakumoss.encoders.text.comfy_files import ASSETS
        config = ASSETS / 'config.json'
    with config.open(encoding='utf-8') as handle:
        data = json.load(handle)
    depth = data.get('text_config', data).get('num_hidden_layers')
    if type(depth) is not int or depth < 2:
        raise ValueError(f'Cannot determine encoder layer count from {config}')
    return depth


def plan(transformer_percent, text_percent, encoder='', plato_config=''):
    transformer_depth = PRESETS['base'].depth
    transformer_slots = slots(transformer_depth, transformer_percent)
    text_slots = slots(text_depth(encoder, plato_config), text_percent)
    return {
        'STREAM': 'ring' if transformer_slots else 'off',
        **({'STREAM_RESIDENT': transformer_slots} if transformer_slots else {}),
        'TEXT_ENCODE': {'memory':'ring', 'stream_resident':text_slots} if text_slots else {'memory':'resident'},
    }
