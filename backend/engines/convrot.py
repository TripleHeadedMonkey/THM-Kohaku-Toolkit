"""Reusable ConvRot preparation using Kohaku's existing exporter."""
import hashlib
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

from safetensors import safe_open
from kohakumoss.quant.comfy_format import read_record

WORKER = Path(__file__).with_name('convrot_worker.py')


def has_convrot(path):
    """Check stored quantization records rather than trusting a filename."""
    try:
        with safe_open(str(path), framework='pt', device='cpu') as handle:
            found = False
            for key in handle.keys():
                if key.endswith('.comfy_quant'):
                    record = read_record(handle.get_tensor(key))
                    if not (record.get('format') == 'int8_tensorwise' and record.get('convrot') and int(record.get('convrot_groupsize', 0)) > 0):
                        return False
                    found = True
            return found
    except (OSError, ValueError, RuntimeError):
        return False
    return False


def has_w4a8(path):
    """Identify native ComfyUI W4A8 files by their stored quantization records."""
    try:
        with safe_open(str(path), framework='pt', device='cpu') as handle:
            found = False
            for key in handle.keys():
                if key.endswith('.comfy_quant'):
                    record = read_record(handle.get_tensor(key))
                    if record.get('format') != 'asym_w4a8_int8':
                        return False
                    found = True
            return found
    except (OSError, ValueError, RuntimeError):
        return False


def prepare_transformer(source, cache_dir, run=subprocess.run, *, cuda_device=0):
    """Return a validated ConvRot transformer, creating it atomically if necessary."""
    if type(cuda_device) is not int or cuda_device<0:
        raise ValueError('ConvRot conversion requires a valid CUDA device ordinal')
    source = Path(source).resolve(strict=True)
    if not source.is_file():
        raise ValueError('ConvRot preparation currently requires a single transformer file')
    if has_convrot(source):
        return source
    stat = source.stat()
    identity = json.dumps({'path': str(source), 'bytes':stat.st_size, 'mtime_ns':stat.st_mtime_ns,
                           'format':'kohaku_convrot_int8_v1', 'group':256}, sort_keys=True).encode()
    name = hashlib.sha256(identity).hexdigest()[:20]
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f'transformer_convrot_{name}.safetensors'
    if destination.exists():
        if not has_convrot(destination):
            raise ValueError(f'Existing ConvRot cache is invalid: {destination}')
        return destination
    partial = directory / f'.transformer_{name}_{uuid.uuid4().hex}.partial.safetensors'
    report = partial.with_suffix('.json')
    try:
        run([sys.executable,str(WORKER),'--cuda-device',str(cuda_device),str(source),str(partial)],check=True)
        if not has_convrot(partial):
            raise ValueError('Kohaku exporter did not produce a valid ConvRot file')
        os.replace(partial, destination)
        if report.exists():
            os.replace(report, destination.with_suffix('.json'))
        return destination
    finally:
        partial.unlink(missing_ok=True)
        report.unlink(missing_ok=True)
