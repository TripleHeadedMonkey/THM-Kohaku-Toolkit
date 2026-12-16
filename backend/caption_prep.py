"""Read one pasted Prompt Poker caption from stdin; print two derived variants."""

from importlib.util import find_spec, module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

MAX_CAPTION_BYTES = 64 * 1024
MAX_BODY_BYTES = 512 * 1024


def load_parser():
    """Use the installed trainer's fixed pure-Python module without loading Torch."""
    package = find_spec('kohakumoss')
    if package is None or package.origin is None:
        raise ImportError('The pinned Kohaku trainer package is not installed')
    filename = Path(package.origin).resolve().parent / 'training' / 'caption_priority.py'
    spec = spec_from_file_location('_thm_caption_priority', filename)
    if spec is None or spec.loader is None:
        raise ImportError('The installed Kohaku trainer has no caption priority parser')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def preview(payload):
    if not isinstance(payload, dict) or set(payload) != {'caption'}:
        return {'error': 'Send one caption as text.'}
    caption = payload['caption']
    if not isinstance(caption, str) or not caption.strip():
        return {'error': 'Paste a structured Prompt Poker caption.'}
    try:
        too_long = len(caption.encode('utf-8')) > MAX_CAPTION_BYTES
    except UnicodeEncodeError:
        return {'error': 'The caption contains invalid Unicode.'}
    if too_long:
        return {'error': 'The caption exceeds 64 KiB.'}
    try:
        parser = load_parser()
    except (ImportError, OSError):
        return {'error': 'The pinned Kohaku trainer caption parser is unavailable.', 'unavailable': True}
    try:
        result = parser.variants(caption)
    except (ValueError, TypeError, RecursionError):
        return {'error': 'Use valid Prompt Poker JSON or labelled text with a Prompt and explicit tag fields such as Mode or Additional Tags.'}
    return {'condensed': result['condensed'], 'tags': result['tags']}


def main():
    data = sys.stdin.buffer.read(MAX_BODY_BYTES + 1)
    try:
        payload = json.loads(data) if len(data) <= MAX_BODY_BYTES else None
    except (ValueError, UnicodeError, RecursionError):
        payload = None
    print(json.dumps(preview(payload), ensure_ascii=True))


if __name__ == '__main__':
    main()
