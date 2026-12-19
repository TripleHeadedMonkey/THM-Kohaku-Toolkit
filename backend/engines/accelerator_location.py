"""Resolve the accelerator inside the worker's selected Python environment."""
import os

from engines.cuda_location import visible_cuda_device


def visible_worker_device(indices, device_count=None):
    kind = os.environ.get('KOHAKU_MOSS_ACCELERATOR', 'cuda').lower()
    if kind == 'cuda':
        return 'cuda', visible_cuda_device(indices, device_count)
    if kind != 'xpu':
        raise ValueError('Choose cuda or xpu in the Kohaku worker runtime')
    if (not isinstance(indices, (list, tuple)) or len(indices) != 1
            or type(indices[0]) is not int or indices[0] < 0):
        raise ValueError('Select exactly one nonnegative Intel XPU index')

    import torch
    if torch.cuda.is_available():
        raise ValueError('XPU requires a separate PyTorch XPU worker, not the CUDA environment')
    if not hasattr(torch, 'xpu') or not torch.xpu.is_available():
        raise ValueError('No Intel XPU is visible to the selected PyTorch worker')
    index = indices[0]
    if index >= torch.xpu.device_count():
        raise ValueError(f'Intel XPU device {index} is not visible to the Kohaku worker')
    return 'xpu', index


def require_supported_xpu(settings, compat):
    if compat.get('arc_xpu_edit'):
        from engines.arc_edit import validate_profile
        validate_profile(settings, compat)
    if compat.get('arc_xpu_full'):
        from engines.arc_full_probe import validate_profile
        validate_profile(settings, smoke=bool(compat.get('arc_xpu_full_probe')))
    elif compat.get('full_base_adafactor') or settings.get('ALGO') == 'full':
        raise ValueError('The initial XPU path does not support Full Model training')
    if compat.get('convrot_transformer'):
        raise ValueError('CUDA transformer conversion is unavailable in the XPU worker')
    if settings.get('TRAIN_ATTENTION_BACKEND', 'preset') in ('efficient', 'efficient_strict', 'cudnn'):
        raise ValueError('That attention backend requires CUDA')
    if settings.get('PARALLEL') not in (None, 'none') or settings.get('ENCODE_DEVICES'):
        raise ValueError('The initial XPU path requires one device and no separate encoder GPU')
