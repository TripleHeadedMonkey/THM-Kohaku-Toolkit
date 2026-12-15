"""MIT-licensed ConvRot helper subset. See LICENSE and source.json."""
import torch

_hadamard_cache = {}


def _import_triton():
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
    return triton, tl, libdevice


def _triton_available():
    try:
        _import_triton()
    except ImportError:
        return False
    return True


def _cached(cache, key, build):
    if key not in cache:
        cache[key] = build()
    return cache[key]


def regular_hadamard(rot_size: int, device, dtype=torch.bfloat16) -> torch.Tensor:
    """The ConvRot rotation: Kronecker powers of the 4x4 regular Hadamard matrix,
    orthonormal. Symmetric and orthogonal, so it is its own inverse."""
    key = (rot_size, str(device), dtype)

    def build():
        # fp32, not fp64: entries stay exactly +-1 through the krons and rot_size
        # is a power of 4, so dividing by its (power-of-two) root is exact — this
        # build is bit-identical to an fp64 one at every supported rot_size, and
        # verified so. fp64 is not merely unnecessary here but harmful: MPS has no
        # float64, and on a cache miss inside a torch.compile trace inductor lifts
        # the matrix in as a graph constant and dies moving it to the device
        # ("Cannot convert a MPS Tensor to float64").
        r4 = torch.tensor(
            [[1.0, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
            dtype=torch.float32,
            device="cpu",
        )
        h = r4.clone()
        while h.shape[0] < rot_size:
            h = torch.kron(h, r4)
        if h.shape[0] != rot_size:
            raise ValueError(f"rot_size {rot_size} is not a power of 4")
        return (h / rot_size**0.5).to(device=device, dtype=dtype)

    return _cached(_hadamard_cache, key, build)


def rotate(x: torch.Tensor, rot_size: int) -> torch.Tensor:
    """Apply the block regular-Hadamard rotation along the last dim (self-inverse)."""
    if rot_size == 1:
        return x
    h = regular_hadamard(rot_size, x.device, x.dtype)
    shape = x.shape
    xb = x.reshape(-1, shape[-1] // rot_size, rot_size)
    return torch.matmul(xb, h).reshape(shape)


def pack_intn_rows(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack int8 codes in [-qmax, qmax] (rows, K) into a (rows, K//8*bits) uint8
    bitstream (K must be divisible by 8). Codes are stored offset by +qmax.
    int64 words may wrap for bits=8 but the fields are disjoint, so the
    shift/add/mask arithmetic stays bit-exact."""
    qmax = (1 << (bits - 1)) - 1
    rows, K = q.shape
    u = (q.to(torch.int64) + qmax).reshape(rows, K // 8, 8)
    shifts = torch.arange(8, device=q.device, dtype=torch.int64) * bits
    word = (u << shifts).sum(-1)
    byte_shifts = torch.arange(bits, device=q.device, dtype=torch.int64) * 8
    b = (word.unsqueeze(-1) >> byte_shifts) & 0xFF
    return b.to(torch.uint8).reshape(rows, K // 8 * bits)


def unpack_intn_rows(
    packed: torch.Tensor, bits: int, rows: int, cols: int
) -> torch.Tensor:
    """Inverse of pack_intn_rows: (rows, cols) int8 codes in [-qmax, qmax]."""
    qmax = (1 << (bits - 1)) - 1
    b = packed.reshape(rows, cols // 8, bits).to(torch.int64)
    byte_shifts = torch.arange(bits, device=packed.device, dtype=torch.int64) * 8
    word = (b << byte_shifts).sum(-1)
    shifts = torch.arange(8, device=packed.device, dtype=torch.int64) * bits
    mask = (1 << bits) - 1
    u = (word.unsqueeze(-1) >> shifts) & mask
    return (u - qmax).to(torch.int8).reshape(rows, cols)
