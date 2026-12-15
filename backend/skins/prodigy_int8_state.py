"""Private candidate: reuse Prodigy's update with compact, plain-tensor state."""
import torch
import torch.nn.functional as F
from prodigyopt import Prodigy


class ProdigyInt8State(Prodigy):
    """Blockwise state at rest; ordinary Prodigy math on decoded state.

    This trades transient step memory for smaller persistent state and saves.
    Integer storage preserves scale bits through PyTorch's optimizer loader.
    """
    block_size = 256
    packed_fields = ('exp_avg', 'exp_avg_sq', 's', 'p0')

    @classmethod
    def _pack(cls, value, nonnegative):
        flat = value.detach().float().reshape(-1)
        blocks = F.pad(flat, (0, (-flat.numel()) % cls.block_size)).reshape(-1, cls.block_size)
        maxval = 255 if nonnegative else 127
        maxima = blocks.abs().amax(dim=1)
        scale = torch.where(maxima > 0, (maxima / maxval).clamp_min(torch.finfo(torch.float32).tiny), torch.ones_like(maxima))
        q = (blocks / scale[:, None]).round().clamp(0 if nonnegative else -127, maxval)
        q = q.to(torch.uint8 if nonnegative else torch.int8).flatten()[:flat.numel()].reshape(value.shape)
        return q, scale.view(torch.int32)

    @classmethod
    def _unpack(cls, q, scale_bits, dtype):
        flat = q.reshape(-1)
        scale = scale_bits.view(torch.float32)
        blocks = F.pad(flat, (0, (-flat.numel()) % cls.block_size)).reshape(-1, cls.block_size)
        return (blocks.float() * scale[:, None]).flatten()[:flat.numel()].reshape(q.shape).to(dtype)

    def load_state_dict(self, state_dict):
        # Standard torch optimizer restore casts every non-step tensor
        # to the parameter dtype, even integral compressed state.
        packed = {}
        clean = {**state_dict, 'state': {}}
        for idx, state in state_dict['state'].items():
            if not isinstance(state, dict):
                clean['state'][idx] = state
                continue
            reserved = {k: v for k,v in state.items() if k.endswith('_i8')}
            packed[idx] = reserved
            clean['state'][idx] = {k: v for k,v in state.items() if k not in reserved}
        super().load_state_dict(clean)
        for before, after in zip(state_dict['param_groups'], self.param_groups, strict=True):
            for idx, p in zip(before['params'], after['params'], strict=True):
                for k, (q, scale_bits) in packed.get(idx, {}).items():
                    if q.dtype not in (torch.uint8, torch.int8) or scale_bits.dtype != torch.int32:
                        raise ValueError('Invalid Prodigy compressed checkpoint')
                    if scale_bits.numel() != (q.numel() + self.block_size - 1)//self.block_size:
                        raise ValueError('Invalid Prodigy compressed block count')
                    self.state[p][k] = (q.to(p.device), scale_bits.to(p.device))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state.get(p, {})
                for field in self.packed_fields:
                    if field + '_i8' in state:
                        q, scale = state.pop(field + '_i8')
                        state[field] = self._unpack(q, scale, p.dtype)
        try:
            return super().step(closure)
        finally:
            for group in self.param_groups:
                for p in group['params']:
                    state = self.state.get(p, {})
                    for field in self.packed_fields:
                        if field in state:
                            state[field + '_i8'] = self._pack(state.pop(field), field == 'exp_avg_sq')

