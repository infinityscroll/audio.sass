"""CPU-only diagnostic tests. No HF, Voxtral source tree or checkpoint required."""

import unittest

import torch
from audio_sass.layout import D, H, PAST, Q, RING
from audio_sass.oracle import same_bits
from tools.compact import CompactCache, CompactPlan


class CompactTests(unittest.TestCase):
    @torch.inference_mode()
    def test_every_query_through_second_wrap(self):
        plan = CompactPlan()
        addresses = {name: x.data_ptr() for name, x in vars(plan).items()}
        self.assertEqual(plan.work.shape, (2, H, PAST + Q, D))
        for seen in range(156, 156 + 352 * Q, Q):
            plan.prepare(torch.arange(seen, seen + Q)[None])
            plan.check_coverage(seen)
            self.assertEqual({name: x.data_ptr() for name, x in vars(plan).items()}, addresses)
        # Exercise the negative case: a correct visible set at the wrong offset
        # is not good enough for a chronological reduction.
        plan.gather.copy_(plan.gather.roll(1))
        plan.bias.copy_(plan.bias.roll(1, dims=-1))
        with self.assertRaisesRegex(AssertionError, "chronological slots"):
            plan.check_coverage(seen)

    @torch.inference_mode()
    def test_serial_workspace_insert_order_and_reset(self):
        cache = CompactCache(layers=2)
        plan = cache._paged
        tracked = [cache.kv, cache.positions, *vars(plan).values()]
        addresses = [t.data_ptr() for t in tracked]
        gen = torch.Generator().manual_seed(1729)
        prefix = torch.randn(2, 2, 1, H, PAST, D, generator=gen).bfloat16()
        # Start from an unaligned prefix to split one append across the seam.
        cache.reset(prefix)
        history = prefix[:, :, 0]
        for seen in range(PAST, RING + Q, Q):
            x = torch.randn(2, 3, Q, H, D, generator=gen).bfloat16()
            with cache.tick() as step:
                for layer in range(2):
                    step(layer, *x[layer])
                    expected = torch.cat((history[layer], x[layer, 1:].transpose(1, 2)), dim=2)
                    self.assertTrue(same_bits(plan.work, expected))
                    history[layer].copy_(expected[:, :, Q:])
            plan.check_coverage(seen)
            for layer in range(2):
                self.assertTrue(same_bits(torch.cat(cache.ordered(layer)), history[layer]))
        cache.reset()
        x = torch.randn(2, 3, Q, H, D, generator=gen).bfloat16()
        outputs = cache.run(x)
        for layer, output in enumerate(outputs):
            self.assertTrue(same_bits(output[0], x[layer, 2, 0]))
        self.assertFalse(plan.work[:, :, Q:].count_nonzero())
        plan.check_coverage(0)
        self.assertEqual(
            [t.data_ptr() for t in (cache.kv, cache.positions, *vars(plan).values())], addresses
        )
