"""Optional host defaults, separate from imported jobs and model-specific code."""
import json
import os
from pathlib import Path

SETTINGS = Path(__file__).resolve().parents[2] / 'kohaku_host_settings.json'


def default_convrot_text_encoder(settings_file=SETTINGS, environ=None):
    env = os.environ if environ is None else environ
    override = env.get('KOHAKU_CONVROT_TEXT_ENCODER', '').strip()
    if override:
        value = override
    else:
        try:
            data = json.loads(Path(settings_file).read_text(encoding='utf-8'))
        except FileNotFoundError:
            return ''
        except (OSError, ValueError) as exc:
            raise ValueError(f'Cannot read Kohaku host settings: {exc}') from exc
        if not isinstance(data, dict):
            raise ValueError('Kohaku host settings must contain a JSON object')
        value = data.get('convrot_text_encoder', '')
        if not isinstance(value, str):
            raise ValueError('Host ConvRot text encoder must be a path string')
        value = value.strip()
    if not value:
        return ''
    path = Path(value).expanduser()
    if not path.is_absolute() or not path.is_file():
        raise ValueError('Host ConvRot text encoder must be an existing absolute file path')
    return str(path.resolve())
