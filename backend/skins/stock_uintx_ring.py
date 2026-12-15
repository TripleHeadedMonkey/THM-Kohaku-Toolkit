"""Attach UIntX storage to Kohaku's frozen weight ring."""
from contextlib import contextmanager
import torch
from kohakumoss.offload.weights.stream import WeightStream
from kohakumoss.offload.weights.streamed_weights import StreamedWeight
from skins.stock_uintx_weights import UIntXWeight

PARTS = ('packed', 'scale', 'zero')


class StreamedUIntXWeight(StreamedWeight):
    def __init__(self, ring, block, key, shape, bits):
        super().__init__(ring, block, key, shape)
        self.bits = bits

    def _restore(self, get, dtype):
        packed, scale, zero = (get(f"{self.key}:{name}") for name in PARTS)
        return UIntXWeight(self.bits, self.shape, packed, scale, zero).weight(dtype)

    def weight_now(self, dtype):
        return self._restore(lambda key: self.weight_stream.slot(self.block, key), dtype)

    def materialize(self):
        return self._restore(self.weight_stream.host[self.block].__getitem__, torch.float32)


@contextmanager
def uintx_ring():
    old_frozen = WeightStream._frozen_parts
    old_rebase = WeightStream._rebase

    def parts(name, lin, dtype):
        if not isinstance(lin.base, UIntXWeight):
            return old_frozen(name, lin, dtype)
        return [(f"{name}:{part}", t, t.dtype)
                for part in PARTS if (t := getattr(lin.base, part)) is not None]

    def rebase(ring, index, name, lin, dtype):
        storage = lin.base
        if not isinstance(storage, UIntXWeight):
            return old_rebase(ring, index, name, lin, dtype)
        lin.set_base(StreamedUIntXWeight(ring, index, name, storage.shape, storage.bits))

    WeightStream._frozen_parts = staticmethod(parts)
    WeightStream._rebase = rebase
    try:
        yield
    finally:
        WeightStream._frozen_parts = staticmethod(old_frozen)
        WeightStream._rebase = old_rebase
