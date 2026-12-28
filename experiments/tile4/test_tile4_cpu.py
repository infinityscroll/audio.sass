"""CPU-only executable indexing model of tile4.cu, not a GPU numerical test.

The LD/MMA helpers implement PTX register layouts; their callers model the
kernel's address expressions. Small integers stand in for exact BF16 values.
"""

from random import Random
import unittest


LANES = range(32)
H, D, Q, R, WINDOW = 32, 64, 4, 1024, 750


def ldmatrix(addresses, count=4, trans=False):
    """Lane 8*m+i supplies the eight contiguous elements of row i of tile m."""
    def element(m, lane, half):
        i, j = lane // 4, 2 * (lane % 4) + half
        if trans:
            i, j = j, i
        return addresses[8 * m + i][j]

    return [[[element(m, lane, half) for half in (0, 1)] for lane in LANES]
            for m in range(count)]


def mma(a, b, acc):
    """m16n8k16.row.col: recover logical A[row,k], B[k,col] for each D."""
    for lane in LANES:
        for i in range(4):
            row = lane // 4 + 8 * (i // 2)
            col = (lane % 4) * 2 + i % 2
            for k in range(16):
                tile, t, half = k // 8, (k % 8) // 2, k % 2
                x = a[2 * tile + row // 8][4 * (row % 8) + t][half]
                y = b[tile][4 * col + t][half]
                acc[lane][i] += x * y


def segment(row, j):
    return row[8 * j:8 * j + 8]


def cvt_bf16x2(first, second):
    # PTX packs first into bits 31:16, second into 15:0. Shared memory is LE.
    return [second, first]


class TestTile4(unittest.TestCase):
    def test_warp_fragments(self):
        rng = Random(412)
        def matrix(n):
            return [[rng.randrange(-15, 16) for _ in range(D)] for _ in range(n)]

        q, k, v = matrix(Q), matrix(16), matrix(16)
        scores = [[0] * 4 for _ in LANES]
        for j in (0, 2):
            b = ldmatrix([segment(q[l & 3], 2 * j + (l >> 3)) for l in LANES])
            for off in (0, 2):
                a = ldmatrix([segment(k[l & 15], 2 * j + off + (l >> 4)) for l in LANES])
                mma(a, b[off:off + 2], scores)

        # Replace softmax with distinct, exactly representable tokens so any
        # permutation of rows or BF16 halves is visible in the second MMA.
        prob = [[4 * r + c + 1 for c in range(Q)] for r in range(16)]
        p = [[None] * 8 for _ in range(16)]
        for lane in LANES:
            g, t = divmod(lane, 4)
            c = 2 * (t & 1)
            peers = {lane}
            for delta in (4, 8, 16):
                peers |= {peer ^ delta for peer in peers}
            self.assertEqual(peers, {4 * r + t for r in range(8)})
            for i, r in enumerate((g, g + 8)):
                for x in (0, 1):
                    expected = sum(a * b for a, b in zip(k[r], q[c + x]))
                    self.assertEqual(scores[lane][2 * i + x], expected)
                lo, hi = prob[r][c:c + 2]
                p[r][2 * t:2 * t + 2] = cvt_bf16x2(hi, lo)

        b = ldmatrix([p[l & 15] for l in LANES], count=2, trans=True)
        partial = [None] * (Q * D)
        for j in range(4):
            a = ldmatrix([segment(v[(l & 7) + 8 * (l >> 4)], 2 * j + ((l >> 3) & 1))
                          for l in LANES], trans=True)
            z = [[0] * 4 for _ in LANES]
            mma(a, b, z)
            for lane in LANES:
                g, t = divmod(lane, 4)
                if t < 2:
                    idx = 2 * t * D + 16 * j + g
                    for dst, value in zip((idx, idx + D, idx + 8, idx + 8 + D), z[lane]):
                        self.assertIsNone(partial[dst])
                        partial[dst] = value
        self.assertEqual(partial, [sum(prob[r][c] * v[r][d] for r in range(16))
                                   for c in range(Q) for d in range(D)])

    def test_causal_window_and_kv_ownership(self):
        # Per-head uint4 offsets. Both K and V repeat this identical schedule
        # in disjoint H*R*8 planes; head h adds h*R*8 to each offset.
        for w in (4, 8):
            for start in (0, 4, 745, 748, 749, 752, 768, 1020, 1022, 1024, 2048, 524284):
                with self.subTest(w=w, start=start):
                    newest = start + 3
                    writes, reads, loaded = {}, set(), set()
                    for split in range(48 // w):
                        for warp in range(w):
                            base = (split * w + warp) * 16
                            for lane in LANES:
                                row, seg = divmod(lane, 8)
                                for j in (0, 4, 8, 12):
                                    age = base + row + j
                                    dst = ((newest - age) & (R - 1)) * 8 + seg
                                    if age < 4:
                                        self.assertNotIn(dst, writes)
                                        writes[dst] = (3 - age, seg)
                                    else:
                                        reads.add(dst)  # include zero-byte copies too
                                        if not (age <= newest and age < 753):
                                            continue
                                        self.assertEqual(divmod(dst, 8), ((newest - age) % R, seg))
                                    loaded.add((age, seg))
                    self.assertTrue(reads.isdisjoint(writes))
                    self.assertEqual(writes, {((start + i) % R) * 8 + s: (i, s)
                                              for i in range(Q) for s in range(8)})
                    self.assertEqual(loaded, {(a, s) for a in range(min(newest + 1, 753))
                                              for s in range(8)})
                    for i in range(Q):
                        got = sorted(newest - a for a in range(768)
                                     if a <= newest and 3 - i <= a <= 752 - i)
                        end = start + i + 1
                        self.assertEqual(got, list(range(max(0, end - WINDOW), end)))

    def test_empty_warps_and_split_merges(self):
        # Scalar channel, real arithmetic: check normalization and the finite
        # sentinel convention separately from GPU BF16 and FP32 rounding.
        neg = -3.4028234663852886e38

        def merge(items):
            peak = max((p for p, _, _ in items), default=neg)
            mass = sum(m * 2.0 ** (p - peak) for p, m, _ in items)
            num = sum(n * 2.0 ** (p - peak) for p, _, n in items)
            return peak, mass, num

        def datum(pos):
            return (pos * 41 % 73 - 36) / 8, 1.0, (pos * 13 % 31) - 15

        for w in (4, 8):
            for start in (0, 12, 64, 128, 748, 1024):
                for i in range(Q):
                    newest = start + 3
                    warps = [merge([datum(newest - a) for a in range(base, base + 16)
                                    if a <= newest and 3 - i <= a <= 752 - i])
                             for base in range(0, 768, 16)]
                    parts = [merge(warps[j:j + w]) for j in range(0, 48, w)]
                    _, mass, num = merge(parts)
                    end = start + i + 1
                    history = [datum(pos) for pos in range(max(0, end - WINDOW), end)]
                    ref = sum(2.0 ** p * v for p, _, v in history) / sum(2.0 ** p for p, _, _ in history)
                    self.assertGreater(mass, 0)
                    self.assertAlmostEqual(num / mass, ref, places=11)

    def test_scratch_producers_and_consumers(self):
        for w in (4, 8):
            parts = 48 // w
            count = H * parts * Q
            scratch = [None] * (count * (D + 2))
            for block in range(H * parts):
                split, h = divmod(block, H)
                for tid in range(32 * w):
                    for index in range(tid, Q * D, 32 * w):
                        query, d = divmod(index, D)
                        key = (split * H + h) * Q + query
                        self.assertIsNone(scratch[key * D + d])
                        scratch[key * D + d] = (split, h, query, d)
                        if d == 0:
                            for s in range(2):
                                stat = count * D + 2 * key + s
                                self.assertIsNone(scratch[stat])
                                scratch[stat] = (split, h, query, D + s)
            self.assertNotIn(None, scratch)
            out = [None] * (H * Q * D)
            for block in range(H * Q):
                i, h = divmod(block, H)
                for j in range(parts):
                    key = (j * H + h) * Q + i
                    for d in range(D):
                        self.assertEqual(scratch[key * D + d], (j, h, i, d))
                    for s in range(2):
                        stat = count * D + 2 * key + s
                        self.assertEqual(scratch[stat], (j, h, i, D + s))
                for d in range(D):
                    out[(i * H + h) * D + d] = (i, h, d)
            self.assertEqual(out, [(i, h, d) for i in range(Q) for h in range(H) for d in range(D)])


if __name__ == '__main__':
    unittest.main()
