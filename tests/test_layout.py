import unittest
import numpy as np
import torch
from audio_sass.layout import Q, RING, PAST, FA_PAGE, FA_PAGES, physical, fa_pages, pack_mask


class MaskTests(unittest.TestCase):
    def test_every_fill_residue_and_multiple_wraps(self):
        axis = torch.arange(RING)
        page_axis = torch.arange(FA_PAGES, dtype=torch.int32)
        weights = 1 << torch.arange(8, dtype=torch.int32)
        for seen in [*range(0, 2100), 45000, 524284]:
            positions = torch.arange(seen, seen + Q)[None]
            slots, mask = physical(positions, axis)
            table, length = fa_pages(positions, page_axis)
            self.assertTrue(torch.equal(slots, positions[0] % RING))
            self.assertEqual(table.dtype, torch.int32)
            self.assertEqual(length.dtype, torch.int32)
            self.assertLessEqual(int(length) + Q, FA_PAGES * FA_PAGE)
            packed = pack_mask(mask, weights).numpy()
            self.assertTrue(
                np.array_equal(np.unpackbits(packed, bitorder="little"), mask.view(-1).numpy())
            )
            for i in range(Q):
                pos = seen + i
                allowed = torch.arange(max(0, pos - PAST), pos + 1)
                expected = torch.zeros(RING, dtype=torch.bool)
                expected[allowed % RING] = True
                self.assertTrue(torch.equal(mask[i], expected), (seen, i))
                # FlashAttention sees logical pages, append + causal local mask.
                hi = int(length) + i
                active = torch.arange(max(0, hi - PAST), hi + 1)
                physical_rows = table[0, active // FA_PAGE] * FA_PAGE + active % FA_PAGE
                self.assertTrue(torch.equal(physical_rows, allowed % (FA_PAGES * FA_PAGE)))

    def test_logical_753_not_750(self):
        seen = 752
        p = torch.arange(seen, seen + Q)[None]
        _, mask = physical(p, torch.arange(RING))
        chronological = mask[:, torch.arange(seen - PAST, seen + Q) % RING]
        self.assertEqual(tuple(chronological.shape), (4, 753))
        for i, row in enumerate(chronological):
            self.assertEqual(torch.where(row)[0].tolist(), list(range(i, i + 750)))

    def test_fifteen_minute_480ms_clock_is_not_a_performance_test(self):
        # Boundaries for 900s, 16 kHz, 20ms packets; no PCM, waiting or EOS.
        frames = 900 * 16000
        live = [i for i in range(1, frames // 1280 + 1) if (6 + i) * 1280 + 1480 <= frames]
        self.assertEqual(len(live), 11242)
        self.assertEqual(sum(156 + (i - 1) * 4 < 749 for i in live), 149)
        self.assertEqual(156 + 4 * live[-1], 45124)
        self.assertEqual((frames + 1279) // 1280 + 10 - 1 - len(live), 17)
        self.assertEqual((6 + 1) * 1280 + 40, 9000)


if __name__ == "__main__":
    unittest.main()
