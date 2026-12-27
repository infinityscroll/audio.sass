import unittest

import torch

from audio_sass import AttentionCache, D, H, Q, attend


class OperatorContractTests(unittest.TestCase):
    @torch.inference_mode()
    def test_indexed_cpu_matches_allocations(self):
        cache = AttentionCache(device="cpu:0", layers=1)
        x = torch.ones((1, 3, Q, H, D), dtype=torch.bfloat16, device="cpu:0")
        self.assertEqual(cache.device, x.device)
        self.assertTrue(torch.equal(cache.run(x)[0], x[0, 2]))
        cache.reset([cache.ordered(0)])

    @torch.inference_mode()
    def test_reset_rejects_sliced_storage_before_erasing(self):
        cache = AttentionCache(device="cpu", layers=1)
        cache.kv.fill_(3)
        # Different storage base, but the source still lies inside the ring.
        row_bytes = H * D * cache.kv.element_size()
        storage = cache.kv.untyped_storage()[row_bytes : 2 * row_bytes]
        k = torch.empty(0, dtype=torch.bfloat16).set_(storage).view(1, H, 1, D)
        self.assertEqual(k.data_ptr(), cache.kv.data_ptr() + row_bytes)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            cache.reset([(k, k)])
        self.assertTrue(cache.failed)
        self.assertTrue(torch.all(k == 3))
        # A disjoint, noncontiguous HF prefix is still valid and clears failure.
        prefix = torch.ones((2, 1, 2, H, D), dtype=torch.bfloat16).transpose(2, 3)
        cache.reset([tuple(prefix)])
        self.assertTrue(torch.equal(cache.ordered(0)[0], prefix[0]))

    @torch.inference_mode()
    def test_meta_cursor_cannot_bypass_real_kv_write(self):
        cache = AttentionCache(device="cpu", layers=1)
        x = torch.ones((3, Q, H, D), dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "same device"):
            attend(*x, cache.kv[0], cache.positions.to("meta"))
        self.assertFalse(cache.kv.any())

    @torch.inference_mode()
    def test_cpu_opcheck(self):
        x = torch.ones((3, Q, H, D), dtype=torch.bfloat16)
        for backend in ("exact", "sdpa"):
            with self.subTest(backend=backend):
                cache = AttentionCache(device="cpu", backend=backend, layers=1)
                args = (*x, cache.kv[0], cache.positions)
                if backend == "sdpa":
                    args += (backend, *cache._prepare())
                torch.library.opcheck(torch.ops.audio_sass.attend.default, args)


if __name__ == "__main__":
    unittest.main()
