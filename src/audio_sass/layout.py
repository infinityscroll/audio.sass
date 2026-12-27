"""Device-only per-tick metadata. Positions refer to rows, not ticks or ring slots."""

import torch

LAYERS, H, D, Q = 32, 32, 64, 4
WINDOW = 750
PAST = WINDOW - 1
MAX_ROWS = 4 * 131072
RING = 768
DIRECT = 1024  # power of two, so CUDA and SM120 use exactly the same address arithmetic
FA_PAGE, FA_PAGES = 256, 4
FI_PAGE = 16
SCALE = D**-0.5
BACKENDS = ("sdpa", "flash_attn", "flashinfer", "cuda", "sass")
CONTROLS = BACKENDS[:3]
# Independent implementation choices. No runtime fallback or late auto-tuning.
VARIANTS = {
    "sdpa": ("bias", "bool"),
    "flash_attn": ("auto", "split1", "split4"),
    "flashinfer": ("page16", "page4"),
    "cuda": ("unroll1", "unroll2"),
    "sass": ("paired",),
}


def exact_plan(positions, retained):
    """Variable-width, chronological fallback. Never substitute this into graph timings."""
    if not 0 <= retained <= PAST:
        raise ValueError("bad retained length")
    columns = torch.arange(retained + Q, device=positions.device)
    first = positions.view(-1)[:1] - retained
    ages = positions.view(Q, 1) - (first + columns)
    return (first + columns).remainder(RING), ((ages >= 0) & (ages < WINDOW))[None, None]


def physical(positions, axis):
    """Audio8-style physical mask without gathering K or V. No persistent tag writes.

    Since all slots are written in order, the most recent absolute tag in slot j
    is end - ((end - j) mod R). Negative tags mean never written. The newest four
    tags already count: the layer will insert those exact rows before attention.
    """
    p = positions.view(Q)
    last = p[-1]
    tags = last - (last - axis).remainder(RING)
    delta = p[:, None] - tags
    return p.remainder(RING), (tags >= 0) & (delta >= 0) & (delta < WINDOW)


def fa_pages(positions, pages):
    """Rotate pages, not rows. The oldest page can include up to 255 masked keys."""
    seen = positions.view(-1)[:1].int()
    start = torch.div((seen - PAST).clamp_min(0), FA_PAGE, rounding_mode="floor")
    length = seen - start * FA_PAGE
    return (pages + start).remainder(FA_PAGES).view(1, FA_PAGES), length


def pack_mask(mask, weights):
    """FlashInfer's little-endian packed custom mask for one request."""
    return (mask.view(-1, 8).int() * weights).sum(dim=1, dtype=torch.int32).byte()
