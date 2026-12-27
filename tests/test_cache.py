import unittest
import torch
from audio_sass import AttentionCache, attend, H, D, Q, LAYERS
from audio_sass.layout import PAST, RING, MAX_ROWS
from audio_sass.oracle import chronological, errors, same_bits, rope


def samples(*shape, seed):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)).bfloat16()


class OperatorTests(unittest.TestCase):
    @torch.inference_mode()
    def test_schema_and_standalone_positions(self):
        q, k, v = samples(3, Q, H, D, seed=1)
        kv = torch.zeros(2, H, RING, D, dtype=torch.bfloat16)
        pos = torch.arange(4).view(1, Q)
        y = torch.ops.audio_sass.attend(q, k, v, kv, pos)
        self.assertTrue(same_bits(kv[0, :, :4], k.transpose(0, 1)))
        self.assertEqual(pos.tolist(), [[0, 1, 2, 3]])
        self.assertTrue(y.is_contiguous())
        self.assertTrue(same_bits(y[0], v[0]))
        self.assertEqual(errors(y, chronological(q, k[:0], v[:0], k, v))["elements"], 8192)
        self.assertIn("!", str(torch.ops.audio_sass.attend.default._schema))
        result = torch.library.opcheck(
            attend,
            (q, k, v, kv, pos, "sdpa"),
            test_utils=("test_schema", "test_faketensor", "test_autograd_registration"),
        )
        self.assertEqual(set(result.values()), {"SUCCESS"})

    @torch.inference_mode()
    def test_full_32_layer_tick_advances_once_and_rotates_buffers(self):
        a = AttentionCache(device="cpu")
        x = samples(LAYERS, 3, Q, H, D, seed=2)
        ptrs = {row.data_ptr() for row in a.kv}
        self.assertEqual(len(ptrs), LAYERS)
        y = a.run(x)
        self.assertEqual(a.positions.tolist(), [[4, 5, 6, 7]])
        for i in range(LAYERS):
            self.assertTrue(same_bits(y[i][0], x[i, 2, 0]))
            k, v = a.ordered(i)
            self.assertTrue(same_bits(k[0], x[i, 1].transpose(0, 1)))
            self.assertTrue(same_bits(v[0], x[i, 2].transpose(0, 1)))

    @torch.inference_mode()
    def test_hf_prefix_fill_boundary_wrap_and_overwrite(self):
        for variant in ("bias", "bool"):
            a = AttentionCache(device="cpu", backend="sdpa", layers=1, variant=variant)
            keys, vals = samples(2, 156, H, D, seed=3)
            a.reset([(keys.transpose(0, 1)[None], vals.transpose(0, 1)[None])])
            initial = (a.kv.data_ptr(), a.positions.data_ptr())
            for step in range(352):
                x = samples(1, 3, Q, H, D, seed=101 + step)
                q, k, v = x[0]
                (actual,) = a.run(x)
                if step in (0, 146, 147, 148, 149, 150, 152, 153, 154, 344, 345, 351):
                    ref = chronological(q, keys, vals, k, v, dtype=torch.float64)
                    torch.testing.assert_close(actual.float(), ref.float(), rtol=0.03, atol=0.003)
                keys, vals = (torch.cat((old, new))[-PAST:] for old, new in ((keys, k), (vals, v)))
                if step in (0, 147, 148, 149, 152, 153, 154, 344, 345, 351):
                    ck, cv = a.ordered(0)
                    self.assertTrue(same_bits(keys, ck[0].transpose(0, 1)))
                    self.assertTrue(same_bits(vals, cv[0].transpose(0, 1)))
            self.assertEqual((a.kv.data_ptr(), a.positions.data_ptr()), initial)
            self.assertEqual(a.positions.tolist(), [[1564, 1565, 1566, 1567]])

    @torch.inference_mode()
    def test_straddled_writes_and_absolute_position(self):
        cache = AttentionCache(device="cpu", backend="sdpa", layers=1)
        x = samples(1, 3, Q, H, D, seed=5)
        for seen in (RING - 2, MAX_ROWS - 4):
            old = samples(2, PAST, H, D, seed=seen)
            cache.positions.copy_(torch.arange(seen, seen + Q)[None])
            cache.kv[0, :, :, torch.arange(seen - PAST, seen) % RING] = old.transpose(1, 2)
            (out,) = cache.run(x)
            ref = chronological(x[0, 0], *old, x[0, 1], x[0, 2])
            torch.testing.assert_close(out.float(), ref.float(), rtol=0.03, atol=0.003)
            self.assertEqual(cache.positions[0, 0].item(), seen + Q)

    @torch.inference_mode()
    def test_independent_sessions_reset_poison_and_causality(self):
        a = AttentionCache(device="cpu", layers=2)
        b = AttentionCache(device="cpu", layers=2)
        self.assertNotEqual(a.kv.data_ptr(), b.kv.data_ptr())
        x = samples(2, 3, Q, H, D, seed=11)
        y = x.clone()
        y[:, 1:, -1] *= -100
        first = a.run(x)
        second = b.run(y)
        for left, right in zip(first, second):
            self.assertTrue(same_bits(left[:-1], right[:-1]))
        a.kv.fill_(float("nan"))
        a.reset()
        self.assertEqual(torch.count_nonzero(a.kv).item(), 0)
        for left, right in zip(a.run(x), first):
            self.assertTrue(same_bits(left, right))
        self.assertTrue(same_bits(b.ordered(0)[1], y[0, 2].transpose(0, 1)[None]))

    @torch.inference_mode()
    def test_bf16_rope_keeps_both_multiply_roundings(self):
        x = samples(Q, H, D, seed=23)
        c, s = samples(2, 1, Q, D, seed=32)
        a, b = x.chunk(2, -1)
        partner = torch.cat((-b, a), -1)
        left = x.float() * c[0, :, None].float()
        right = partner.float() * s[0, :, None].float()
        out = rope(x, c, s)
        self.assertTrue(same_bits(out, (left.bfloat16().float() + right.bfloat16().float()).bfloat16()))
        self.assertFalse(same_bits(out, (left + right).bfloat16()))

    @torch.inference_mode()
    def test_refuse_illegal_lifecycle_or_inputs(self):
        a = AttentionCache(device="cpu", layers=2)
        x = samples(2, 3, Q, H, D, seed=11)
        with self.assertRaisesRegex(ValueError, "missing layer"):
            with a.tick() as step:
                step(0, *x[0])
        self.assertTrue(a.failed)
        with self.assertRaisesRegex(RuntimeError, "partial"):
            a.run(x)
        a.reset()
        with self.assertRaisesRegex(ValueError, "in order"):
            with a.tick() as step:
                step(1, *x[0])
        a.reset()
        with self.assertRaisesRegex(RuntimeError, "nested"):
            with a.tick():
                a.run(x)
        a.reset()
        with a.tick() as step:
            for i in range(2):
                step(i, *x[i])
        with self.assertRaises(ValueError):
            step(0, *x[0])
        with self.assertRaises(ValueError):
            a.run(x.float())
        a.reset()
        with self.assertRaisesRegex(ValueError, "overlap"):
            q = a.kv.view(-1)[: Q * H * D].view(Q, H, D)
            attend(q, *x[0, 1:], a.kv[0], a.positions)
        with self.assertRaises(ValueError):
            attend(x[0, 0].transpose(0, 1), *x[0, 1:], a.kv[0], a.positions)
        with self.assertRaises(ValueError):
            a.reset([(x[0, 1], x[0, 2])])
        for backend in ("cuda", "sass", "flash_attn", "flashinfer"):
            with self.assertRaises(RuntimeError):
                AttentionCache(device="cpu", backend=backend, layers=1)

    def test_no_train_mode(self):
        a = AttentionCache(device="cpu", layers=1)
        with self.assertRaises(RuntimeError):
            a.reset()
        with self.assertRaises(ValueError):
            AttentionCache(device="cpu", backend="missing")


if __name__ == "__main__":
    unittest.main()
