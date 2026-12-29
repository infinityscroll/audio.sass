"""CPU layout model and fail-closed checks. No emulation of NVIDIA numerics."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.ordered_next import build


def vrow(channel_slice, row):
    return row ^ (channel_slice << 2)


def pslot(lane):
    return lane ^ ((lane >> 2) & 2)


def conflicts(vectors):
    """Maximum distinct 32-bit words per bank in any 8-lane group of uint4s."""
    peak = 0
    for i in range(0, 32, 8):
        banks = [set() for _ in range(32)]
        for vector in vectors[i : i + 8]:
            for word in range(4 * vector, 4 * vector + 4):
                banks[word % 32].add(word)
        peak = max(peak, max(map(len, banks)))
    return peak


def stages(length, threshold=736):
    unrolled = length > threshold
    blocks = 12 if unrolled else (length + 63) // 64
    return [
        b * 64 + 8 * (j + k)
        for b in range(blocks)
        for j in range(0, 8, 2)
        if unrolled or j < 4 or b * 64 + 32 < length
        for k in (0, 1)
    ]


class Layout(unittest.TestCase):
    def test_v_copy_and_transpose(self):
        # Every logical (row, 8-channel slice) must survive cp.async -> LDSM.
        shared = {}
        for i in range(4):
            for lane in range(32):
                group, c, row = 2 * i + lane // 16, lane % 2, lane // 2 % 8
                addr = (group, c, vrow(c, row))
                self.assertNotIn(addr, shared)
                shared[addr] = (16 * i + lane // 2, c)
        self.assertEqual(len(shared), 128)
        for j in range(0, 8, 2):
            for lane in range(32):
                group, c, row = j + lane // 16, lane // 8 % 2, lane % 8
                expected = (8 * group + row, c)
                self.assertEqual(shared[group, c, vrow(c, row)], expected)
                if c:  # A missed inverse on just one side would rotate half the data.
                    self.assertNotEqual(shared[group, c, row], expected)

    def test_probability_pairs(self):
        packed = {}
        for lane in range(32):
            # Tags track the producer query and first column of each BF16 pair.
            q = lane % 4
            first = 32 * (lane // 16) + 2 * (lane // 4 % 4)
            packed[pslot(lane)] = [(q, first + 8 * j) for j in range(4)]
        self.assertEqual(set(packed), set(range(32)))
        for lane in range(32):
            g, t = divmod(lane, 4)
            for j in range(0, 8, 2):
                address = 16 * (j // 4) + pslot(4 * t + g // 2)
                u = packed[address]
                pair = u[2:4] if j & 2 else u[:2]
                expected = [(g // 2, 8 * (j + k) + 2 * t) for k in (0, 1)]
                self.assertEqual(pair, expected)
                self.assertNotEqual(pair[::-1], expected)
        self.assertNotEqual(packed[8], packed[pslot(8)])

    def test_local_bank_model(self):
        # Address grouping model, NOT a measured conflict counter.
        lanes = range(32)
        before = [16 * (l // 16) + 8 * (l % 2) + l // 2 % 8 for l in lanes]
        after = [addr ^ ((l % 2) << 2) for l, addr in enumerate(before)]
        self.assertEqual((conflicts(before), conflicts(after)), (2, 1))
        transposed = [8 * (l // 8) + vrow(l // 8 % 2, l % 8) for l in lanes]
        self.assertEqual(conflicts(transposed), 1)
        self.assertEqual(conflicts([pslot(l) for l in lanes]), 1)
        reads = [4 * (l % 4) + (l // 8) for l in lanes]
        self.assertEqual((conflicts(reads), conflicts([pslot(i) for i in reads])), (2, 1))

    def test_physical_k8_order_and_tail(self):
        for length in range(4, 754):
            self.assertEqual(stages(length), list(range(0, ((length + 31) // 32) * 32, 8)))
        self.assertEqual((len(stages(736)), len(stages(737))), (92, 96))
        self.assertNotEqual(stages(736, threshold=735), stages(736))

    def test_wrap_padding_and_causal_mask(self):
        # All fill widths, every possible saturated ring origin and a large clock.
        for n in [*range(749 + 1024), 524284]:
            m = min(n, 749)
            first, length = n - m, m + 4
            slots = [
                (first + j) % 1024 if j < length else None
                for j in range(64 * ((length + 63) // 64))
            ]
            self.assertEqual(len(set(slots[:length])), length)
            self.assertEqual(slots[m:length], [(n + t) % 1024 for t in range(4)])
            for t in range(4):
                visible = [slot for j, slot in enumerate(slots) if 0 <= m + t - j <= 749]
                self.assertEqual(visible, [i % 1024 for i in range(max(0, n + t - 749), n + t + 1)])

    def test_binding_and_freshness(self):
        base = build.driver.SOURCE.read_bytes()
        self.assertEqual(build.driver.VARIANTS["v1"], (("score8", 384, 128), ("value8", 128, 384)))
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            with self.assertRaisesRegex(ValueError, "not the measured"):
                build.generate(base + b" ", work)
            src = build.generate(base, work)
            with self.assertRaises(FileExistsError):
                build.generate(base, work)
            with self.assertRaisesRegex(ValueError, "fresh"):
                build.build(work)
            (work / "ordered.cubin").write_bytes(b"stale image")
            with self.assertRaisesRegex(ValueError, "candidate cubin"):
                build.check_next(work)
            src.write_bytes(src.read_bytes().replace(b"len>736", b"len>=736"))
            with self.assertRaisesRegex(ValueError, "candidate source"):
                build.check_next(work)
        self.assertEqual(build.driver.SOURCE.read_bytes(), base)


if __name__ == "__main__":
    unittest.main()
