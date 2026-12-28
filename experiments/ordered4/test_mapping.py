"""CPU address, reduction-order and schedule checks. No simulation of HMMA precision."""

import struct
import random
import unittest

import torch

from audio_sass.oracle import chronological
from . import driver, pilot


class OrderedTests(unittest.TestCase):
    def test_one_warp_fragment(self):
        # Tag all 64 physical keys independently of the query-column mapping.
        panel, packed = {}, {}
        for warp in range(4):
            for r in range(16):
                dest = (r // 8) * 4 + (r // 2) % 4 + 8 * (r & 1)
                panel[warp, dest] = warp * 8 + 32 * (r // 8) + r % 8
            for lane in range(32):
                g, t = divmod(lane, 4)
                a = (panel[warp, g], panel[warp, g + 8])
                # C0 and C2 have N = 2*t; query = N//2.
                packed[warp, lane] = [(j, t) for j in a]
        self.assertEqual(sorted(panel.values()), list(range(64)))
        for lane in range(32):
            g, t = divmod(lane, 4)
            keys = [key for w in range(4) for key, query in packed[w, lane] if query == t]
            self.assertEqual(
                keys, [32 * (g // 4) + 2 * (g % 4) + j for j in (0, 1, 8, 9, 16, 17, 24, 25)]
            )
            for j in range(8):
                # Recover the two pairs of the col-major B fragment. N=g.
                col = 16 * (j >> 2) + 4 * t + (g >> 1)
                self.assertEqual(packed[j & 3, col], [(j * 8 + 2 * t + b, g >> 1) for b in (0, 1)])

    def test_value_transpose(self):
        shared = {}
        for i in range(4):
            for lane in range(32):
                shared[2 * i + lane // 16, lane % 2, (lane // 2) % 8] = (
                    16 * i + lane // 2,
                    (lane & 1) * 8,
                )
        self.assertEqual(len(shared), 128)
        for j in range(0, 8, 2):
            for lane in range(32):
                addr = j + (lane >> 4), (lane >> 3) & 1, lane & 7
                self.assertEqual(
                    shared[addr], (8 * j + lane % 8 + 8 * (lane // 16), (lane // 8) % 2 * 8)
                )

    def test_masks_all_offsets(self):
        for n in range(1024 * 2 + 1):
            m = min(n, 749)
            width = m + 4
            self.assertEqual(
                (width + 31) // 32, 2 * ((width - 1) // 64) + 1 + ((width - 1) % 64 >= 32)
            )
            first = n - m
            old = {(first + col) % 1024 for col in range(m)}
            fresh = {(n + i) % 1024 for i in range(4)}
            self.assertTrue(old.isdisjoint(fresh))
            self.assertEqual(len(old | fresh), width)
            for i in range(4):
                # Unsigned subtraction in score() masks both out-of-range tails.
                self.assertEqual(
                    [
                        first + j
                        for j in range(((width + 63) // 64) * 64)
                        if ((m + i - j) & 0xFFFFFFFF) <= 749
                    ],
                    list(range(max(n + i - 749, 0), n + i + 1)),
                )
            self.assertEqual(width > 736, (width + 31) // 32 == 24)

    def test_sum_order_is_observable(self):
        add = lambda a, b: struct.unpack("f", struct.pack("f", a + b))[0]
        rng = random.Random(817)
        changed = 0
        for _ in range(80):
            prev = rng.uniform(0, 17)
            row = [rng.random() for _ in range(64)]
            totals = []
            for g in range(8):
                s = 0.0
                for w in range(4):
                    i = 8 * w + 32 * (g // 4) + 2 * (g & 3)
                    s = add(add(s, row[i]), row[i + 1])
                totals.append(s)
            for xor in (1, 2):
                totals = [add(x, totals[k ^ xor]) for k, x in enumerate(totals)]
            self.assertEqual(len(set(totals[:4])), 1)
            self.assertEqual(len(set(totals[4:])), 1)
            serial = add(add(prev, totals[0]), totals[4])
            changed += serial != add(prev, add(totals[0], totals[4]))
        self.assertGreater(changed, 5)

    def test_synthetic_oracle_mask(self):
        gen = torch.Generator().manual_seed(3)
        for n in (0, 1, 60, 156, 748, 749):
            q = torch.zeros((4, 32, 64), dtype=torch.bfloat16)
            k, v = torch.randint(1, 8, (2, n + 4, 32, 64), generator=gen).bfloat16()
            ref = chronological(q, k[:n], v[:n], k[n:], v[n:])
            torch.testing.assert_close(pilot.reference(q, k, v), ref, atol=0.032, rtol=0)

    def test_selection(self):
        data = {
            k: [
                [30 if k == "v1" else 20] * pilot.FILL + [i + 1] * (pilot.PILOT - pilot.FILL)
                for _ in range(6)
            ]
            for i, k in enumerate(driver.VARIANTS)
        }
        self.assertEqual(pilot.winner(list(data), data)[0], "v1")
        data["v2"][0][200] = float("nan")
        with self.assertRaises(ValueError):
            pilot.winner(list(data), data)
        with self.assertRaises(ValueError):
            pilot.winner([], {})
        with self.assertRaises(ValueError):
            driver.OrderedCache(device="cpu", module=None)
