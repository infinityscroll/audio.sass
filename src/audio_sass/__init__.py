"""Four-row, post-RoPE encoder attention for Voxtral Mini Realtime 2602."""

from .cache import AttentionCache
from .ops import attend
from .layout import BACKENDS, D, H, LAYERS, Q, WINDOW

__version__ = "1.0.0.dev3"
__all__ = ["AttentionCache", "attend", "BACKENDS", "D", "H", "LAYERS", "Q", "WINDOW"]
