"""Four-row, post-RoPE encoder attention for Voxtral Mini Realtime 2602."""

from .cache import AttentionCache
from .ops import attend
from .layout import BACKENDS, D, H, LAYERS, Q, WINDOW

from .graph import CapturedAttention
from .compact import CompactCache

__version__ = "1.0.0.dev6"
__all__ = [
    "AttentionCache",
    "CapturedAttention",
    "CompactCache",
    "attend",
    "BACKENDS",
    "D",
    "H",
    "LAYERS",
    "Q",
    "WINDOW",
]
