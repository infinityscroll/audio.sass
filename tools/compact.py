"""CPU-only chronological SDPA diagnostic for hf_cpu.py, not an operator backend."""

import torch
from audio_sass.cache import AttentionCache
from audio_sass.layout import D, H, PAST, Q, RING, SCALE


class CompactPlan:
    """Keep the physical ring. Reuse one left-aligned workspace across serial layers."""

    def __init__(self):
        width = PAST + Q
        self.axis = torch.arange(width)
        self.first = torch.empty(1, dtype=torch.long)
        self.insert = torch.empty(Q, dtype=torch.long)
        self.gather = torch.empty_like(self.axis)
        self.age = torch.empty(Q, width, dtype=torch.long)
        self.invalid = torch.empty_like(self.age, dtype=torch.bool)
        self.future = torch.empty_like(self.invalid)
        self.bias = torch.empty((Q, width), dtype=torch.bfloat16)
        self.work = torch.empty((2, H, width, D), dtype=torch.bfloat16)

    def prepare(self, positions):
        p = positions.view(Q)
        torch.sub(p[:1], PAST, out=self.first).clamp_min_(0)
        torch.remainder(p, RING, out=self.insert)
        torch.add(self.first, self.axis, out=self.gather)
        # Compute absolute ages BEFORE mapping the logical columns to ring slots.
        torch.sub(p[:, None], self.gather, out=self.age)
        self.gather.remainder_(RING)
        torch.gt(self.age, PAST, out=self.invalid)
        torch.lt(self.age, 0, out=self.future)
        self.invalid.logical_or_(self.future)
        self.bias.zero_().masked_fill_(self.invalid, -torch.inf)

    def layer(self, q, k, v, kv, meta):
        kv[0].index_copy_(1, self.insert, k.transpose(0, 1))
        kv[1].index_copy_(1, self.insert, v.transpose(0, 1))
        torch.index_select(kv, 2, self.gather, out=self.work)
        z = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            self.work[:1],
            self.work[1:],
            attn_mask=self.bias[None, None],
            scale=SCALE,
        )
        return z[0].transpose(0, 1).contiguous()

    def check_coverage(self, seen):
        """Untimed independent logical slices; seen is the pre-append clock."""
        if not torch.equal(self.insert, torch.arange(seen, seen + Q) % RING):
            raise AssertionError("wrong insert slots")
        for i, bias in enumerate(self.bias):
            end = seen + i
            expected = torch.arange(max(0, end - PAST), end + 1) % RING
            start = max(0, end - PAST) - max(0, seen - PAST)
            cols = slice(start, start + len(expected))
            if not torch.equal(self.gather[cols], expected):
                raise AssertionError("wrong chronological slots")
            expected_bias = torch.full_like(bias, -torch.inf)
            expected_bias[cols] = 0
            if not torch.equal(bias, expected_bias):
                raise AssertionError("wrong sliding-window bias")


class CompactCache(AttentionCache):
    def __init__(self, layers):
        super().__init__(device="cpu", layers=layers, backend="sdpa")
        # Borrow tick's prepare/layer dispatch and _RingState's buffer enumeration.
        # This is NOT paged storage: reset and ordered must still see [2,H,RING,D].
        self._paged = CompactPlan()

    def _head_major(self, layer):
        return self.kv[layer]
