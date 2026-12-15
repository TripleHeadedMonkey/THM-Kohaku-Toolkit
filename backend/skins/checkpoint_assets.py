"""Cheap pinned-asset change detection for new strict checkpoints."""
from pathlib import Path


ASSET_KNOBS=('WEIGHTS','TEXT_ENCODER','VAE','PLATO_KEY','PLATO_CONFIG','STATIC_NOISE_FILE')


def fingerprint_assets(settings):
    entries={}
    for name in ASSET_KNOBS:
        raw=settings.get(name)
        if not isinstance(raw,(str,Path)) or not str(raw):
            continue
        p=Path(raw)
        if p.is_file():
            candidates=[p]
        elif p.is_dir():
            roots=[p,p/'transformer',p/'text_encoder',p/'vae']
            candidates=[f for d in roots if d.is_dir() for f in sorted(d.iterdir())
                        if f.is_file() and (f.name in ('config.json','model_index.json') or
                                            f.name.endswith(('.safetensors','.safetensors.index.json')))]
        else:
            continue
        stamps=[]
        for file in candidates:
            ident=file.stat()
            stamps.append([str(file.resolve()),ident.st_size,ident.st_mtime_ns])
        if stamps:
            entries[name]=stamps
    return entries


def require_same_assets(saved,current):
    changed=sorted(key for key in set(saved)|set(current) if saved.get(key)!=current.get(key))
    if changed:
        raise ValueError('Checkpoint model assets changed on disk: '+', '.join(changed)+'. Restore the original files before resuming.')
