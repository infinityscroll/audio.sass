"""Opt-in chronological SDPA diagnostic, not a registered arm or fallback.

Derived from tools/compact.py. Use CompactCache(device=..., layers=...) under
inference_mode, or compact_graph(model) with the pinned Voxtral integration.
Like the CPU diagnostic this *does* gather KV; the one-layer scratch is reused.
A Python slice of a mirrored ring would freeze its start at graph capture.
"""

import torch
from torch.nn.functional import scaled_dot_product_attention

from .cache import AttentionCache
from .layout import D, H, LAYERS, PAST, Q, RING, SCALE

WIDTH = PAST + Q  # 753 logical columns, including all four incoming rows
_STRIDE = (WIDTH + 7) // 8 * 8  # align the bias rows, never extend the KV problem


class CompactPlan:
    """Shared metadata prepared once per tick, on the same device as the ring."""

    def __init__(self, device="cpu"):
        self.axis = torch.arange(WIDTH, device=device)
        self.retained = self.axis.new_empty(1)
        self.first = self.axis.new_empty(1)
        self.insert = self.axis.new_empty(Q)
        self.gather = torch.empty_like(self.axis)
        self.work = torch.empty((2, H, WIDTH, D), dtype=torch.bfloat16, device=device)

        # For m=min(seen,749) retained rows, query i sees columns j satisfying
        # i <= j + 749 - m <= i + 749. Index this fixed band *once*, including
        # during fill; no per-layer bool->bias conversion or stride padding.
        col = torch.arange(PAST + _STRIDE, device=device)
        row = torch.arange(Q, device=device)[:, None]
        self.band = self.work.new_zeros((Q, col.numel()))
        self.band.masked_fill_((col < row) | (col > row + PAST), -torch.inf)
        self.offsets = col[PAST:].clone()
        self.columns = torch.empty_like(self.offsets)
        self.padded = self.work.new_empty((Q, _STRIDE))

    @property
    def bias(self):
        return self.padded[:, :WIDTH]

    def prepare(self, positions):
        p = positions.view(Q)
        torch.clamp_max(p[:1], PAST, out=self.retained)
        torch.sub(p[:1], self.retained, out=self.first)
        torch.remainder(p, RING, out=self.insert)
        torch.add(self.axis, self.first, out=self.gather).remainder_(RING)
        torch.sub(self.offsets, self.retained, out=self.columns)
        torch.index_select(self.band, 1, self.columns, out=self.padded)

    def layer(self, q, k, v, kv, meta):
        kv[0].index_copy_(1, self.insert, k.transpose(0, 1))
        kv[1].index_copy_(1, self.insert, v.transpose(0, 1))
        torch.index_select(kv, 2, self.gather, out=self.work)
        z = scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            self.work[:1],
            self.work[1:],
            attn_mask=self.bias[None, None],
            dropout_p=0.0,
            is_causal=False,
            scale=SCALE,
        )
        return z[0].transpose(0, 1).contiguous()

    def check_coverage(self, seen):
        """Untimed, synchronizing diagnostic only; never call inside capture."""
        device = self.axis.device
        if not torch.equal(self.insert, torch.arange(seen, seen + Q, device=device) % RING):
            raise AssertionError("wrong insert slots")
        for i, bias in enumerate(self.bias):
            end = seen + i
            start = max(0, end - PAST)
            slots = torch.arange(start, end + 1, device=device) % RING
            left = start - max(0, seen - PAST)
            cols = slice(left, left + len(slots))
            if not torch.equal(self.gather[cols], slots):
                raise AssertionError("wrong chronological slots")
            expected = torch.full_like(bias, -torch.inf)
            expected[cols] = 0
            if not torch.equal(bias, expected):
                raise AssertionError("wrong sliding-window bias")


class CompactCache(AttentionCache):
    """Use reset() for zero history, or reset(HF_pairs) for 1..749 rows."""

    def __init__(self, layers=LAYERS, *, device="cpu"):
        super().__init__(device=device, layers=layers, backend="sdpa")
        # Borrow tick's prepare/layer dispatch and _RingState's tensor inventory.
        # It still owns the only clock: insert and gather are derived, not advanced.
        self._paged = CompactPlan(self.device)
        self.axis = self._paged.axis
        self.backend, self.variant = "compact", "chronological"

    def _head_major(self, layer):
        # Unlike the paged controls, keep HF prefix and ordered() head-major.
        return self.kv[layer]


def compact_graph(model):
    """Optional one-capture adapter. No changes to vox, the parser or BACKENDS.

    Requires the same CUDA model and native audio ops as VoxtralGraph. The HF
    prefix stays eager. The inherited _submit routes both fill and steady ticks
    through one replay and advances the host mirror once, outside the graph.
    """
    from vox.audio_graph import AudioGraph
    from vox.audio_ops import Ops
    from .voxtral import VoxtralGraph, _RingState

    class _CompactGraph(VoxtralGraph):
        def __init__(self, model):
            self.label = "diagnostic:compact:chronological"
            self.backend, self.variant = "compact", "chronological"
            AudioGraph.__init__(self, model)  # keep model, ownership and chain guards

        def state_type(self, model):
            cfg = model.model.audio_tower.config
            if (
                cfg.hidden_act,
                cfg.num_attention_heads,
                cfg.intermediate_size,
                cfg.rms_norm_eps,
            ) != (
                "silu",
                H,
                5120,
                1e-5,
            ):
                raise ValueError("wrong audio tower")
            return _RingState(model, CompactCache(device=model.device), Ops())

        def stats(self):
            s = super().stats()
            plan = self._state.cache._paged
            s.update(
                region="one 8-mel encoder + projector graph, chronological 753-column gather",
                chronological_scratch_bytes=plan.work.nbytes,
                gather_payload_bytes_per_layer_per_continuation=plan.work.nbytes,
                release_qualification=False,
            )
            return s

    return _CompactGraph(model)
