"""Warm-start a matching MOSS LoRA from a plain safetensors export."""
from contextlib import contextmanager
import json
from pathlib import Path

import torch
from safetensors import safe_open
from kohakumoss_common.log import get_logger


def canonical_lora_tensors(source,expected):
    """Map public AITK dotted/PEFT names to the native adapter's exact keys."""
    base={}
    suffixes={'lora_A.weight':'lora_down.weight','lora_B.weight':'lora_up.weight',
              'lora_down.weight':'lora_down.weight','lora_up.weight':'lora_up.weight','alpha':'alpha'}
    for k,v in source.items():
        tail=next((end for end in suffixes if k.endswith('.'+end)),None)
        if tail is None:
            raise ValueError(f'Unsupported pretrained MOSS LoRA key: {k}')
        stem=k[:-(len(tail)+1)]
        for prefix in ('diffusion_model.','transformer.'):
            if stem.startswith(prefix):
                stem='lora_unet_'+stem[len(prefix):].replace('.','_')
                break
        key=stem+'.'+suffixes[tail]
        if key in base:
            raise ValueError(f'Ambiguous mixed LoRA key styles: {key}')
        base[key]=v
    candidates=sorted({k.split('.',1)[0] for k in base if '_proj_qkv.' in k and k.split('.',1)[0].endswith('_proj_qkv')})
    for stem in candidates:
        keys=[stem+'.'+suffix for suffix in ('lora_down.weight','lora_up.weight','alpha')]
        if all(key in expected for key in keys):
            continue
        if not all(key in base for key in keys):
            raise ValueError('Fused MOSS QKV warm start requires both LoRA matrices and alpha')
        down,up,alpha=[base.pop(key) for key in keys]
        if up.ndim!=2 or len(up)%3:
            raise ValueError('Fused QKV LoRA rows must split evenly into q, k and v')
        for index,part in enumerate(up.chunk(3,dim=0)):
            branch=stem[:-3]+'qkv'[index]
            for suffix,tensor in (('lora_down.weight',down),('lora_up.weight',part),('alpha',alpha)):
                key=branch+'.'+suffix
                if key in base:
                    raise ValueError(f'Mixed fused and split MOSS QKV LoRAs: {key}')
                base[key]=tensor
    return base


def import_adapter(adapter,path):
    source=Path(path)
    if source.suffix.lower()!='.safetensors' or not source.is_file():
        raise ValueError('Pretrained LoRA must be an existing safetensors file')
    if json.loads(adapter.state_metadata().get('kohakumoss_fold','null')) is not None:
        raise ValueError('Pretrained LoRA warm start currently requires an unfolded MOSS backbone')
    live=adapter._live()
    with safe_open(str(source),framework='pt',device='cpu') as handle:
        keys=set(handle.keys())
        metadata=handle.metadata() or {}
        if metadata.get('kohakumoss_adapter_state') or metadata.get('kohakumoss_full_state'):
            raise ValueError('Select a plain LoRA export, not a trainer state archive')
        raw={k:handle.get_tensor(k) for k in keys}
        converted=canonical_lora_tensors(raw,live) if keys!=set(live) else raw
        keys=set(converted)
        if keys!=set(live):
            raise ValueError(f'Pretrained LoRA key mismatch: {len(set(live)-keys)} missing, {len(keys-set(live))} extra')
        incoming={}
        for key in sorted(keys):
            value=converted[key]
            expected=live[key]
            if (value.shape!=expected.shape or not value.is_floating_point() or
                    not bool(torch.isfinite(value).all())):
                raise ValueError(f'Invalid shape, dtype or values in pretrained LoRA: {key}')
            if key.endswith('.alpha') and not torch.equal(value.float(),expected.detach().cpu().float()):
                raise ValueError(f'Pretrained LoRA alpha does not match the job: {key}')
            incoming[key]=value.clone()  # Do not retain a file-backed view after warm start.
    # No live tensors touched until the entire input is validated.
    adapter.load_state_dict(incoming)
    return len(incoming)


@contextmanager
def pretrained_lora(entry,path):
    if not path:
        yield
        return
    original=entry.init_weights

    def init(k,built,output_dir):
        if entry.resumed_from(k,output_dir) is not None:
            return original(k,built,output_dir)
        if original(k,built,output_dir):
            raise ValueError('Select either native checkpoint initialization or a pretrained LoRA, not both')
        count=import_adapter(built.trainable,path)
        built.engines.after_restore()
        get_logger(__name__).info(f'Warm-started {count} pretrained LoRA tensors; optimizer and data cursor start fresh')
        return True

    entry.init_weights=init
    try:
        yield
    finally:
        entry.init_weights=original
