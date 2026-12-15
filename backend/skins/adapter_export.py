"""Use Kohaku's adapter writer with the dtype selected in the skin."""
from contextlib import contextmanager


@contextmanager
def export_dtype(dtype,style=None):
    if (not dtype or dtype == 'bf16') and not style:
        yield
        return
    import torch
    from kohakumoss.adapters.train.adapter_set import LycoAdapterSet
    chosen = {'fp16': torch.float16, 'fp32': torch.float32}.get(dtype)
    original = LycoAdapterSet.export

    def export(self, path, fmt, metadata=None, **kwargs):
        if chosen is not None:
            kwargs['dtype'] = chosen
        if style and fmt=='comfy':
            kwargs['style']=style
        return original(self, path, fmt, metadata, **kwargs)

    LycoAdapterSet.export = export
    try:
        yield
    finally:
        LycoAdapterSet.export = original
