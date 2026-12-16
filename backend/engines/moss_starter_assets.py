"""Pinned, opt-in public Base ConvRot assets shared by the UI worker and installer."""
import json
import os
from pathlib import Path
import re
import shutil

CATALOG = json.loads(Path(__file__).with_suffix('.json').read_text(encoding='utf-8'))
REPO = CATALOG['repo']
REVISION = CATALOG['revision']
FILES = CATALOG['files']
PAGE = re.compile(r'https://huggingface\.co/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/?\Z', re.IGNORECASE)


def normalize_model_page(value):
    """Turn an HTTPS Hub model page into its repository ID; never fetch the supplied URL."""
    if not isinstance(value, str):
        return value
    value = value.strip()
    if '://' not in value:
        return value
    found = PAGE.fullmatch(value)
    if not found or any(part in ('.', '..') for part in found[1].split('/')):
        raise ValueError('Use a Hugging Face model page link (https://huggingface.co/owner/repo) or an existing local path, not a direct download URL')
    return found[1]


def setup_supported(value, compat):
    return (value == REPO and compat.get('model_asset_variant') == 'base'
            and compat.get('convrot_transformer') and compat.get('convrot_text')
            and not compat.get('official_moss_edit') and not compat.get('full_base_adafactor'))


def model_root():
    from engines.aitk_asset_resolver import find_comfy_root
    return find_comfy_root() or Path(__file__).resolve().parents[2] / 'models'


def asset_plan(settings, compat, *, configured=None, roots=None):
    """Read-only plan. Reuse matching local files and only the reviewed Hub revision."""
    from engines.aitk_asset_resolver import cache_roots
    if not setup_supported(settings.get('WEIGHTS'), compat):
        return None
    root = Path(configured) if configured is not None else model_root()
    folder = 'models--' + REPO.replace('/', '--')
    caches = cache_roots() if roots is None else roots
    candidates = [root, *(Path(r) / folder / 'snapshots' / REVISION for r in caches)]
    resolved = {**settings, 'VARIANT': 'base'}
    missing = []
    for knob, asset in FILES.items():
        if knob != 'WEIGHTS' and resolved.get(knob):
            continue  # explicit model component path or host default takes precedence
        relative = Path(asset['path'])
        folders = {'WEIGHTS': ('unet',), 'TEXT_ENCODER': ('clip',), 'VAE': ()}[knob]
        paths = (base / name for base in candidates
                 for name in (relative, *(Path(x) / relative.name for x in folders), Path(relative.name)))
        local = next((p for p in paths if complete_file(p, asset['bytes'])), None)
        if local is None:
            missing.append({**asset, 'knob': knob})
        else:
            resolved[knob] = str(local)
    return resolved, missing, root


def complete_file(path, size):
    return path.is_file() and path.stat().st_size == size


def browse_existing(root, knob):
    """Only model directories below the host-configured root; never expose arbitrary home contents."""
    root = root.resolve()
    folders = {'WEIGHTS': ('diffusion_models', 'unet'),
               'TEXT_ENCODER': ('text_encoders', 'clip'), 'VAE': ('vae',)}
    choices = []
    for sub in folders[knob]:
        folder = root / sub
        if not folder.is_dir() or folder.resolve().parent != root:
            continue
        for candidate in sorted(folder.glob('*.safetensors'), key=lambda p: p.name.casefold())[:200]:
            if candidate.is_file() and folder.resolve() in candidate.resolve().parents:
                choices.append({'path': str(candidate), 'label': candidate.relative_to(root).as_posix()})
    return choices


def download_assets(plan, authorized, *, fetch=None, report=None):
    """Download only the explicitly authorized missing entries, from the pinned repo."""
    settings, missing, root = plan
    if not missing:
        return settings
    if not isinstance(authorized, list) or any(a['path'] not in authorized for a in missing):
        raise ValueError('Public MOSS model files are missing. Choose Download missing files when starting the job, or browse for an existing local file.')
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    needed = sum(a['bytes'] for a in missing)
    if shutil.disk_usage(root).free < needed + 512 * 1024**2:
        raise ValueError(f'Not enough free disk space under {root} for the missing public MOSS files ({needed / 1e9:.2f} GB plus 512 MiB). Choose a larger models volume or reuse existing files.')
    if fetch is None:
        try:
            from huggingface_hub import hf_hub_download as fetch
        except ImportError as exc:
            raise ValueError('Install Hugging Face Hub via the Toolkit trainer setup, or select existing model files') from exc
    resolved = dict(settings)
    # Avoid writing downloads through a redirected model component folder or file.
    for asset in missing:
        destination = root / asset['path']
        if destination.parent.is_symlink() or destination.is_symlink():
            raise ValueError('The planned model destination is a symbolic link. Select the existing asset or configure a writable models folder.')
    for asset in missing:
        relative = asset['path']
        if report:
            report(f'Downloading public MOSS file {Path(relative).name} ({asset["bytes"] / 1e9:.2f} GB)')
        path = Path(fetch(repo_id=REPO, revision=REVISION, filename=relative,
                          local_dir=str(root), endpoint='https://huggingface.co', token=False))
        if path.resolve() != (root / relative).resolve() or not complete_file(path, asset['bytes']):
            raise ValueError(f'Download verification failed for {relative}; retry or select an existing file')
        resolved[asset['knob']] = str(path)
    return resolved
