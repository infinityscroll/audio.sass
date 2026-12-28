"""Standalone CPU tests; optional HF and CUDA checks require explicit opt-in.

Run with src on PYTHONPATH.
For AUDIO_SASS_COMPACT_HF=1 also add audio.sass and voxtral-megakernel roots.
AUDIO_SASS_COMPACT_CUDA=1 requires a real Linux BF16 device; never falls back.
AUDIO_SASS_COMPACT_STRICT=1 also gates on variable-width fill bits. This stricter
comparison is known to FAIL on torch 2.9.1 CPU (see cpu-width-negative.json).
"""

import os
import sys
import unittest
from unittest.mock import patch

import torch
from audio_sass import compact
from audio_sass.cache import AttentionCache
from audio_sass.layout import BACKENDS, D, H, MAX_ROWS, PAST, Q, RING, VARIANTS
from audio_sass.oracle import same_bits


def addresses(cache):
    return tuple(t.data_ptr() for t in (cache.kv, cache.positions, *vars(cache._paged).values()))


def prefix(layers, n, gen, device="cpu"):
    if not n:
        return None
    # Noncontiguous HF layout, deliberately not aligned to a tick boundary.
    x = torch.randn(layers, 2, 1, n, H, D, generator=gen, device=device)
    return x.bfloat16().transpose(3, 4)


class CompactTests(unittest.TestCase):
    @torch.inference_mode()
    def test_coverage_and_negative_controls(self):
        self.assertNotIn("compact", BACKENDS)
        self.assertNotIn("compact", VARIANTS)
        plan = compact.CompactPlan()
        pointers = [x.data_ptr() for x in vars(plan).values()]
        self.assertEqual(plan.bias.shape, (Q, 753))
        self.assertEqual(plan.bias.stride(), (760, 1))
        self.assertEqual(plan.work.shape, (2, H, 753, D))
        for seen in (*range(2 * RING + Q), MAX_ROWS - Q):
            plan.prepare(torch.arange(seen, seen + Q)[None])
            plan.check_coverage(seen)
        self.assertEqual([x.data_ptr() for x in vars(plan).values()], pointers)
        # A rotated but set-equivalent window must fail the chronology check.
        plan.gather.copy_(plan.gather.roll(1))
        plan.bias.copy_(plan.bias.roll(1, dims=1))
        with self.assertRaisesRegex(AssertionError, "chronological slots"):
            plan.check_coverage(seen)
        plan.prepare(torch.arange(seen, seen + Q)[None])
        plan.bias[0, -1] = 0  # unmask a future row for the first query
        with self.assertRaisesRegex(AssertionError, "sliding-window bias"):
            plan.check_coverage(seen)

    @torch.inference_mode()
    def test_cpu_fixed_width_bits_and_variable_width_diagnostic(self):
        layers = 2
        gen = torch.Generator().manual_seed(1729)
        cache = compact.CompactCache(layers=layers, device="cpu")
        exact = AttentionCache(layers=layers, device="cpu", backend="exact")
        pointers = addresses(cache)
        fill_differences = []
        for n in (1, 2, 3, 155, 156, 746, 747, 748, 749, 0):
            initial = prefix(layers, n, gen)
            cache.reset(initial)
            exact.reset(initial)
            # Prefix 749 splits the append at both seams; final reset tests erasure.
            ticks = 200 if n == 749 else 3
            for t in range(ticks):
                seen = n + t * Q
                x = torch.randn(layers, 3, Q, H, D, generator=gen).bfloat16()
                got, expected = cache.run(x), exact.run(x)
                for i, (a, b) in enumerate(zip(got, expected, strict=True)):
                    if seen < PAST:
                        # No wrap yet. Independently pad the original exact KV and
                        # use a boolean mask derived from absolute query positions.
                        kv = exact.kv[i, :, :, :753].contiguous()
                        delta = torch.arange(seen, seen + Q)[:, None] - torch.arange(753)
                        valid = (0 <= delta) & (delta < 750)
                        fixed = (
                            torch.nn.functional.scaled_dot_product_attention(
                                x[i, 0].transpose(0, 1)[None],
                                kv[:1],
                                kv[1:],
                                attn_mask=valid[None, None],
                                scale=0.125,
                            )[0]
                            .transpose(0, 1)
                            .contiguous()
                        )
                        self.assertTrue(same_bits(a, fixed), (n, t, i, "fixed-width"))
                        if not same_bits(a, b):
                            values = (a.view(torch.int16) != b.view(torch.int16)).nonzero()
                            idx = tuple(values[0].tolist())
                            fill_differences.append(
                                dict(
                                    prefix=n,
                                    tick=t,
                                    seen=seen,
                                    layer=i,
                                    mismatches=len(values),
                                    first=idx,
                                    compact=float(a[idx]),
                                    variable_width=float(b[idx]),
                                )
                            )
                    else:
                        # At saturation both paths use 753 columns. Require exact bits.
                        self.assertTrue(same_bits(a, b), (n, t, i, "saturated"))
                    self.assertTrue(a.is_contiguous())
                self.assertEqual(cache.positions.tolist(), [list(range(seen + Q, seen + 2 * Q))])
                cache._paged.check_coverage(seen)
                self.assertEqual(addresses(cache), pointers)
                if t in (0, ticks - 1) or seen % RING >= RING - Q:
                    for i in range(layers):
                        for a, b in zip(cache.ordered(i), exact.ordered(i), strict=True):
                            self.assertTrue(same_bits(a, b), (n, t, i, "ordered"))
                if not seen:
                    self.assertTrue(same_bits(got[-1][0], x[-1, 2, 0]))
                    self.assertFalse(cache._paged.work[:, :, Q:].count_nonzero())
        print("\nVariable-width fill bit mismatches:", fill_differences, file=sys.stderr)
        if os.getenv("AUDIO_SASS_COMPACT_STRICT") == "1":
            self.assertEqual(
                fill_differences, [], "not generally equivalent to variable-width SDPA"
            )

    @torch.inference_mode()
    def test_partial_tick_fails_closed(self):
        cache = compact.CompactCache(layers=2)
        x = torch.zeros(2, 3, Q, H, D, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "missing layer"):
            with cache.tick() as step:
                step(0, *x[0])
        self.assertEqual(cache.positions.tolist(), [[0, 1, 2, 3]])
        with self.assertRaisesRegex(RuntimeError, "partial tick"):
            cache.run(x)
        cache.reset()
        cache.run(x)
        self.assertEqual(cache.positions.tolist(), [[4, 5, 6, 7]])

    @unittest.skipUnless(os.getenv("AUDIO_SASS_COMPACT_HF") == "1", "optional pinned HF model")
    def test_pinned_hf_cpu(self):
        from tools.hf_cpu import exercise

        # Reuse the real trace/negative checks; substitute only the requested class.
        with patch.dict(sys.modules, {"tools.compact": compact}):
            for seed in (817, 818, 819):
                report = exercise(352, "compact", seed)
                self.assertEqual(report["strict_bits"], "PASS", report)
                self.assertEqual(report["compact"]["query_windows_checked"], 1408)
                self.assertEqual(set(report["compact"]["checks"].values()), {353})

    @unittest.skipUnless(os.getenv("AUDIO_SASS_COMPACT_CUDA") == "1", "opt-in CUDA replay test")
    @torch.inference_mode()
    def test_one_capture_vs_eager_compact(self):
        # Tests the captured operator, not the checkpoint or the external graph.
        device = torch.device("cuda", torch.cuda.current_device())
        gen = torch.Generator(device=device).manual_seed(1729)
        c, ref = [compact.CompactCache(device=device, layers=2) for _ in range(2)]
        x = torch.zeros(2, 3, Q, H, D, dtype=torch.bfloat16, device=device)
        pointers = addresses(c)
        stream = torch.cuda.Stream(device=device)
        with c.capture_stream(stream):
            for _ in range(3):
                c.run(x)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs = c.run(x)
            graph.replay()
        for n, ticks in ((156, 352), (749, 6), (0, 3)):
            initial = prefix(2, n, gen, device)
            c.reset(initial)
            ref.reset(initial)
            for t in range(ticks):
                x.normal_(generator=gen)
                graph.replay()
                expected = ref.run(x)
                seen = n + t * Q
                self.assertEqual(c.positions.tolist(), [list(range(seen + Q, seen + 2 * Q))])
                self.assertEqual(addresses(c), pointers)
                for i in range(2):
                    self.assertTrue(same_bits(outputs[i], expected[i]), (n, t, i))
                if t in (0, ticks - 1) or seen % RING >= RING - Q or 744 <= seen <= 756:
                    c._paged.check_coverage(seen)
                    for i in range(2):
                        for a, b in zip(c.ordered(i), ref.ordered(i), strict=True):
                            self.assertTrue(same_bits(a, b), (n, t, i, "ordered"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
