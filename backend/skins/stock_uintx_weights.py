"""Portable frozen UIntX grouped storage for the AI Toolkit compatibility path.
"""
import torch
from torch import nn
from torch.nn import functional as F

GROUP = 64


def _slices(bits):
    if bits not in range(2, 8):
        raise ValueError("UIntX packs 2–7 bits; stock uint8 is a no-op")
    widths = [w for w in (4, 2, 1) if bits & w]
    return zip(widths, [sum(widths[:i]) for i in range(len(widths))])


def pack(codes, bits):
    flat = codes.reshape(-1).to(torch.uint8)
    if flat.numel() % GROUP:
        raise ValueError("UIntX storage requires complete groups")
    parts = []
    for width, offset in _slices(bits):
        vals = ((flat >> offset) & ((1 << width) - 1)).reshape(8 // width, -1)
        shifts = torch.arange(vals.shape[0], device=vals.device, dtype=torch.uint8) * width
        parts.append((vals << shifts[:, None]).sum(dim=0).to(torch.uint8))
    return torch.cat(parts)


def unpack(packed, bits, count):
    planes, start = [], 0
    for width, offset in _slices(bits):
        span = count * width // 8
        segment = packed[start : start + span]
        shifts = torch.arange(8 // width, device=packed.device, dtype=torch.uint8) * width
        vals = ((segment[None, :] >> shifts[:, None]) & ((1 << width) - 1)).flatten()
        planes.append(vals << offset)
        start += span
    if start != packed.numel():
        raise ValueError("UIntX packed size does not match declared geometry")
    return torch.stack(planes).sum(dim=0).to(torch.uint8)


class UIntXWeight(nn.Module):
    def __init__(self, bits, shape, packed, scale, zero):
        super().__init__()
        self.bits, self.shape = bits, tuple(shape)
        self.register_buffer("packed", packed)
        self.register_buffer("scale", scale)
        self.register_buffer("zero", zero)

    @classmethod
    @torch.no_grad()
    def from_weight(cls, w, bits):
        if bits not in range(2, 8):
            raise ValueError("UIntX packed storage width must be 2–7")
        if w.ndim != 2 or w.shape[1] % GROUP:
            raise ValueError("UIntX requires a matrix with complete 64-wide groups")
        rows = w.reshape(w.shape[0], -1, GROUP)
        qmax = (1 << bits) - 1
        lo = rows.amin(-1).clamp_max(0)
        hi = rows.amax(-1).clamp_min(0)
        scale = ((hi - lo) / qmax).clamp_min(torch.finfo(torch.float32).eps)
        zero = (-torch.round(lo / scale)).clamp(0, qmax).to(torch.uint8)
        q = (torch.round(rows * (1.0 / scale[..., None])) + zero[..., None]).clamp(0, qmax)
        return cls(bits, w.shape, pack(q, bits), scale, zero)

    def weight(self, dtype):
        q = unpack(self.packed, self.bits, self.shape[0] * self.shape[1])
        q = q.reshape(self.shape[0], -1, GROUP).to(self.scale.dtype)
        return (((q - self.zero[..., None]) * self.scale[..., None]).reshape(self.shape)).to(dtype)

    def linear(self, x, bias=None):
        return F.linear(x, self.weight(x.dtype), bias)
