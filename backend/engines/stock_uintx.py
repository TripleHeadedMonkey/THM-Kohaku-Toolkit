"""Scoped portable UIntX backend using Kohaku placement and backward."""
from contextlib import contextmanager
from kohakumoss.memory import apply
from kohakumoss.quant import convert
from skins.stock_uintx_weights import UIntXWeight
from skins.stock_uintx_ring import uintx_ring

class BoundUIntXWeight(UIntXWeight):
    def bind(self, dtype, device=None):
        return None
    def nbytes(self):
        return sum(t.nbytes for t in self.buffers())
    def materialize(self):
        import torch
        return self.weight(torch.float32)

@contextmanager
def stock_uintx(bits):
    if bits is None:
        yield
        return
    if type(bits) is not int or bits not in range(2, 8):
        raise ValueError("Stock UIntX storage width must be 2–7")
    old_quantize = apply.quantize_model
    old_make = convert.make_base
    def quantize(backbone, fmt, *a, **kw):
        if fmt != 'int8':
            return old_quantize(backbone, fmt, *a, **kw)
        def make(w, f, recipe='row', dgrad=False):
            # fp8_dgrad is forwarded by the native caller even in ordinary int8.
            if f!='int8':
                raise ValueError(f'Expected the frozen INT8 plan shell, got {f}')
            return BoundUIntXWeight.from_weight(w,bits)
        convert.make_base = make
        try:
            result = old_quantize(backbone, fmt, *a, **kw)
            assert result['layers']>0
            print(f'Stock UIntX {bits}-bit frozen base: {result}',flush=True)
            return result
        except Exception:
            import traceback
            traceback.print_exc()
            raise
        finally:
            convert.make_base = old_make
    apply.quantize_model = quantize
    try:
        with uintx_ring():
            yield
    finally:
        apply.quantize_model = old_quantize
