"""PyTorch operator. Only the selected layer's KV plane mutates; never the clock."""

from typing import Optional
import torch
from torch import Tensor
from torch.nn.functional import scaled_dot_product_attention

from .layout import D, H, Q, PAST, RING, DIRECT, SCALE, physical, exact_plan


def _check(x, shape, dtype, device, name):
    if (
        not isinstance(x, Tensor)
        or x.layout != torch.strided
        or x.is_nested
        or x.is_neg()
        or x.is_conj()
        or x.shape != shape
        or x.dtype != dtype
        or x.device != device
        or not x.is_contiguous()
        or x.requires_grad
    ):
        raise ValueError(f"{name}: expected contiguous inference {shape} {dtype} on {device}")


def _check_qkv(q, k, v, device):
    for name, x in zip("qkv", (q, k, v)):
        _check(x, (Q, H, D), torch.bfloat16, device, name)


def _no_alias(kv, *reads):
    lo = kv.data_ptr()
    for x in reads:
        if x is not None and x.data_ptr() < lo + kv.nbytes and lo < x.data_ptr() + x.nbytes:
            raise ValueError("input overlaps writable KV cache")


@torch.library.custom_op("audio_sass::attend", mutates_args=("kv",))
def attend(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    kv: Tensor,
    positions: Tensor,
    backend: str = "exact",
    slots: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
) -> Tensor:
    """Insert and attend at *one layer*. Data layout: [4,32,64] post-RoPE, BF16.

    `positions` is the trusted cache-owned [1,4] int64 device row vector. A caller
    using this low-level interface owns initialization, order, and clock advance.
    Optional `slots,bias` are the two shared per-tick SDPA metadata tensors.
    """
    if not torch.is_inference_mode_enabled():
        raise RuntimeError("audio_sass requires torch.inference_mode()")
    if backend not in ("exact", "sdpa", "cuda", "cuda2", "sass"):
        raise ValueError("use AttentionCache for the external paged controls")
    device = kv.device
    _check_qkv(q, k, v, device)
    _check(positions, (1, Q), torch.int64, device, "positions")
    capacity = RING if backend in ("sdpa", "exact") else DIRECT
    _check(kv, (2, H, capacity, D), torch.bfloat16, device, "kv")
    if backend not in ("sdpa", "exact"):
        if slots is not None or bias is not None:
            raise ValueError("direct kernels do not consume SDPA metadata")
        if device.type != "cuda":
            raise RuntimeError(f"{backend} requires Linux/NVIDIA; no CPU substitution")
        if any(x.data_ptr() % 16 for x in (q, k, v, kv)) or positions.data_ptr() % 8:
            raise ValueError("native BF16 vectors must be 16-byte aligned")
        _no_alias(kv, q, k, v, positions)
        from .driver import launch

        return launch(backend, q, k, v, kv, positions)

    if backend == "exact" and device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("exact fallback is eager; use Voxtral exact for a graph bank")
    if slots is None and bias is None:
        if backend == "exact":
            slots, bias = exact_plan(positions, min(PAST, int(positions[0, 0])))
        else:
            slots, mask = physical(positions, torch.arange(RING, device=device))
            bias = mask.view(1, 1, Q, RING)
    if bias is None or slots is None or bias.dtype not in (torch.bool, torch.bfloat16):
        raise ValueError("provide both physical slots and a boolean or BF16 bias, or neither")
    width = RING if backend == "sdpa" else slots.numel()
    if backend == "exact" and not Q <= width <= PAST + Q:
        raise ValueError("unexpected chronological width")
    _check(slots, (Q if backend == "sdpa" else width,), torch.int64, device, "slots")
    _check(bias, (1, 1, Q, width), bias.dtype, device, "bias")
    _no_alias(kv, q, k, v, positions, slots, bias)
    keys, values = kv.unbind()
    keys.index_copy_(1, slots[-Q:], k.transpose(0, 1))
    values.index_copy_(1, slots[-Q:], v.transpose(0, 1))
    if backend == "exact":
        keys, values = kv.index_select(2, slots).unbind()
    z = scaled_dot_product_attention(
        q.transpose(0, 1)[None],
        keys[None],
        values[None],
        attn_mask=bias,
        dropout_p=0.0,
        is_causal=False,
        scale=SCALE,
    )
    # The next real operation is o_proj on a contiguous [1,4,2048]. Charge packing.
    return z[0].transpose(0, 1).contiguous()


@attend.register_fake
def _fake(q, k, v, kv, positions, backend="exact", slots=None, bias=None):
    # A single meta argument can select this kernel even with real CPU KV.
    for x in (q, k, v, positions, slots, bias):
        if x is not None and x.device != kv.device:
            raise ValueError("all attend tensors must be on the same device")
    return q.new_empty((Q, H, D))
