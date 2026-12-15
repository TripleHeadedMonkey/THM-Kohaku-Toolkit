"""Resolve official AITK asset names against local caches and Comfy weights only."""
import os
from pathlib import Path
import re

from engines.host_settings import default_convrot_text_encoder
from engines.native_location import native_home

VENDOR = {
    'OpenMOSS-Team/MOSS-Image-Base':'base',
    'OpenMOSS-Team/MOSS-Image-SFT':'sft',
}
COMFY = 'Comfy-Org/MOSS-Image'
QWEN = 'Qwen/Qwen3.5-9B'
SFT_CONVROT = ('moss_image_sft_int8_convrot.safetensors','moss_image_sft_int8_convrot_attn.safetensors')
REPO = re.compile(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z')


def cache_roots():
    home = Path(os.environ.get('HF_HOME') or Path.home()/'.cache'/'huggingface')
    return [Path(os.environ.get('HF_HUB_CACHE') or home/'hub'),native_home()/'model_cache'/'hf'/'hub',
            Path.home()/'.cache'/'huggingface'/'hub']


def snapshot(repo, roots):
    """Use cached main, or a single unambiguous snapshot, never fetch implicitly."""
    folder='models--'+repo.replace('/','--')
    for root in roots:
        site=Path(root)/folder
        snap=site/'snapshots'
        if (site/'refs'/'main').is_file():
            rev=(site/'refs'/'main').read_text(encoding='utf-8').strip()
            if re.fullmatch(r'[0-9a-f]{7,64}',rev) and (snap/rev).is_dir():
                return snap/rev
        if snap.is_dir():
            choices=[p for p in snap.iterdir() if p.is_dir()]
            if len(choices)==1:
                return choices[0]
    return None


def alias_file(value):
    if not isinstance(value,str) or not value or Path(value).exists():
        return None,None
    parts=value.strip().split('/')
    if len(parts)<2 or not REPO.fullmatch('/'.join(parts[:2])) or any(p in ('.','..','') for p in parts):
        return None,None
    repo='/'.join(parts[:2]); file='/'.join(parts[2:])
    if repo not in (*VENDOR,COMFY,QWEN) and not file:
        return None,None  # unknown bare IDs must be explicit local paths
    if file and (not file.endswith('.safetensors') or any(not re.fullmatch(r'[A-Za-z0-9_+.-]+',part) for part in parts[2:])):
        return None,None
    return repo,file


def find_comfy_root():
    explicit=os.getenv('KOHAKU_COMFY_MODELS','')
    if explicit:
        path=Path(explicit)
        if path.is_absolute() and path.is_dir():
            return path
        raise ValueError('KOHAKU_COMFY_MODELS must name an existing absolute models directory')
    encoder=default_convrot_text_encoder()
    if encoder:
        parent=Path(encoder).parent
        if parent.name.lower() in ('text_encoders','clip'):
            return parent.parent
    return None


def first_local(root,names,subfolders):
    if root:
        for name in names:
            for sub in subfolders:
                file=Path(root)/sub/name
                if file.is_file():
                    return file
    return None


def resolve_assets(settings, compat, *, roots=None, comfy_root=None):
    """Preserve local paths and resolve verified MOSS aliases or a named cached Hub file."""
    out=dict(settings)
    roots=cache_roots() if roots is None else roots
    repo,file=alias_file(out.get('WEIGHTS'))
    te_repo,te_file=alias_file(out.get('TEXT_ENCODER'))
    vae_repo,vae_file=alias_file(out.get('VAE'))
    if not (repo or te_repo or vae_repo):
        return out
    root=comfy_root if comfy_root is not None else find_comfy_root()
    if repo:
        cached=snapshot(repo,roots)
        variant=VENDOR.get(repo,compat.get('model_asset_variant','sft'))
        names=[f'moss_image_{variant}_bf16.safetensors']
        if compat.get('convrot_transformer'):
            names[:0]=SFT_CONVROT if variant=='sft' else ('moss_image_base_int8_convrot.safetensors',)
        have=None
        if file:
            requested=Path(file).name
            if repo==COMFY:
                expected=f'moss_image_{variant}_'
                if not requested.startswith(expected):
                    raise ValueError(f'MOSS transformer alias {file} does not match the {variant.upper()} profile')
                aliases=[requested]+[other for other in SFT_CONVROT if requested in SFT_CONVROT and other!=requested]
                # The publisher renamed SFT ConvRot without changing its bytes.
                # Keep this exact alias pair; never probe the other MOSS variant.
                if cached:
                    have=next((cached/Path(file).parent/name for name in aliases
                               if (cached/Path(file).parent/name).is_file()),None)
                if have is None:
                    have=first_local(root,aliases,('diffusion_models','unet'))
            elif cached and (cached/file).is_file():
                have=cached/file
        else:
            if cached and any((cached/'transformer').glob('*.safetensors')) and not compat.get('convrot_transformer'):
                have=cached
            if have is None and repo==COMFY:
                have=first_local(cached,names,('diffusion_models','unet'))
            if have is None:
                have=first_local(root,names,('diffusion_models','unet'))
        if have is None:
            raise ValueError(f'No verified local copy found for {out["WEIGHTS"]}; select the matching local MOSS weights')
        out['WEIGHTS']=str(have)
        if repo in (*VENDOR,COMFY):
            out['VARIANT']=variant

    for knob,source,relative,folders,names,component in (
        ('TEXT_ENCODER',te_repo,te_file,('text_encoders','clip'),
         ('qwen3.5_9b_int8_convrot.safetensors','qwen3.5_9b_bf16.safetensors'),'text_encoder'),
        ('VAE',vae_repo,vae_file,('vae',),('flux2-vae.safetensors','flux2-vae_small.safetensors'),'vae'),
    ):
        current=out.get(knob)
        if current and not source:
            continue
        if not source and not repo:
            continue
        cached=snapshot(source,roots) if source else None
        if relative:
            candidate=cached/relative if cached else None
            found=candidate if candidate and candidate.is_file() else None
            if found is None and source in (*VENDOR,COMFY,QWEN):
                found=first_local(root,[Path(relative).name],folders)
        elif cached and (cached/'config.json').is_file() and component=='text_encoder' and not compat.get('convrot_text'):
            found=cached
        elif component=='vae' and Path(out.get('WEIGHTS','')).is_dir() and (Path(out['WEIGHTS'])/'vae').is_dir():
            found=None  # native resolves the VAE in the verified snapshot
        elif component=='text_encoder' and Path(out.get('WEIGHTS','')).is_dir() and (Path(out['WEIGHTS'])/'text_encoder').is_dir() and not compat.get('convrot_text'):
            found=None
        else:
            found=first_local(root,names,folders)
        if found is not None:
            out[knob]=str(found)
        elif source:
            raise ValueError(f'No matching local {component} for {current}; select an existing component file')
    return out
