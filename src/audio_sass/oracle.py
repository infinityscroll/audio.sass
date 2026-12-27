"""Untimed references independent of physical masking or device cache layouts."""

import torch
from .layout import D, H, Q, WINDOW


def chronological(q, old_k, old_v, k, v, *, dtype=torch.float32):
    """Explicit slice per query; prior and new rows all time-major. Round output once."""
    result = []
    keys = torch.cat((old_k, k)).to(dtype)
    values = torch.cat((old_v, v)).to(dtype)
    for i in range(Q):
        end = old_k.size(0) + i + 1
        span = slice(max(0, end - WINDOW), end)
        logits = torch.einsum("hd,thd->ht", q[i].to(dtype), keys[span]) / D**0.5
        result.append(torch.einsum("ht,thd->hd", logits.softmax(-1), values[span]))
    return torch.stack(result).bfloat16()


def rope(x, cos, sin):
    """Match HF split halves and the two BF16 products *before* the BF16 sum."""
    if x.shape != (Q, H, D) or cos.shape != sin.shape or cos.shape != (1, Q, D):
        raise ValueError("unexpected rotary tensors")
    if any(t.dtype != torch.bfloat16 for t in (x, cos, sin)):
        raise ValueError("BF16 inputs required")
    a, b = x.chunk(2, -1)
    return x * cos[0, :, None] + torch.cat((-b, a), -1) * sin[0, :, None]


def same_bits(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype == torch.bfloat16
        and bool(torch.isfinite(a).all())
        and torch.equal(a.view(torch.int16), b.view(torch.int16))
    )


def errors(a, b):
    if a.shape != b.shape or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise AssertionError("unexpected output contract")
    x, y = a.float(), b.float()
    if not bool(torch.isfinite(x).all() & torch.isfinite(y).all()):
        raise AssertionError("non-finite output")
    delta = (x - y).abs()
    ref_norm = float(y.norm())
    return dict(
        bit_mismatches=int((a.view(torch.int16) != b.view(torch.int16)).sum()),
        max_abs=float(delta.max()),
        rms=float(delta.square().mean().sqrt()),
        relative_l2=float(delta.norm()) / ref_norm if ref_norm else None,
        elements=a.numel(),
    )
