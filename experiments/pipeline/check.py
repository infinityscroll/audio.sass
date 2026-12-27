"""Run from audio.sass; PYTHONPATH=src, -B. CPU only, synthetic inputs."""

from pathlib import Path
from collections import Counter, defaultdict
from hashlib import sha256
import json, re, sys
import numpy as np

sys.path.insert(0, str(Path("tools").resolve()))
import simulate as s
import isa_forms as isa

s.torch.set_num_threads(1)
root = Path(__file__).resolve().parent
base, probe = s.SOURCE, root / "probe.sass"
if len(sys.argv) != 2:
    raise SystemExit("pass the pinned Cubit sm120.json.gz table")
table = Path(sys.argv[1])
assert (
    sha256(base.read_bytes()).hexdigest()
    == "4e0adb4f9323f3081775facae9bf69eb79cff9fca4120f805551f158ad1b63dc"
)
assert not sys.flags.optimize


def static(path):
    labels, ops = s.instructions(path)
    assert list(labels) == ["pair_loop"]
    lines = [
        (i, x.split("//")[0].strip())
        for i, x in enumerate(path.read_text().splitlines(), 1)
        if x.split("//")[0].strip().endswith(";")
    ]
    assert len(lines) == len(ops)
    a = labels["pair_loop"]
    b = next(j for j, (_, op, _) in enumerate(ops) if op == "BRA") + 1
    # A deliberately stricter-than-needed equivalence: per register, preserve
    # even read-read order. Expand wide pointers and 128-bit vectors in loop.
    timeline = defaultdict(list)
    for j, (guard, op, args) in enumerate(ops):
        x = lines[j][1]
        if not a <= j < b:
            timeline["outside"].append(x)
            continue
        regs = set(re.findall(r"\b[RP]\d+\b", x))
        if op in ("IMAD.WIDE.U32", "LDG.E.128"):
            for r, n in [(args[0], 4 if op.startswith("LDG") else 2), (args[-1].strip("[]"), 2)]:
                regs.update("R" + str(int(r[1:]) + k) for k in range(n))
        if op in ("UIADD3", "BRA", "LDG.E.128"):
            regs.add("memory_and_control")
        for reg in regs:
            timeline[reg].append(x)
    loop = lines[a:b]

    def dist(first, second):
        def find(prefix):
            [k] = [i for i, (_, x) in enumerate(loop) if x.startswith(prefix)]
            return k

        i, j = find(first), find(second)
        assert i < j
        return [loop[i][0], loop[j][0], j - i]

    pairs = [
        ("ISETP.LT.AND P2", "ISETP.GE.AND P2"),
        ("ISETP.GE.AND P2", "@P2 LDG.E.128 R36"),
        ("IMAD.WIDE.U32 R92", "@P2 LDG.E.128 R36"),
        ("@P3 LDG.E.128 R76", "IMAD.WIDE.U32 R92"),
        ("@P3 LDG.E.128 R76", "SHF.L.U32 R52, R76"),
        ("@P2 LDG.E.128 R40", "[B012345"),
    ]
    # Both halves use the same IMAD; select last one for P2.
    loop = [(i, ("odd " + x if i in (109, 110) else x)) for i, x in loop]
    dynamic = ops[:a] + ops[a:b] * 12 + ops[b:]
    print(
        json.dumps(
            dict(
                source=path.name,
                pre=a,
                body=b - a,
                tail=len(ops) - b,
                full_steps=len(dynamic),
                opcodes=Counter(o for _, o, _ in dynamic),
                line_distances={u + " -> " + v: dist(u, v) for u, v in pairs},
            ),
            indent=2,
        )
    )
    return timeline


assert static(base) == static(probe)
print("Per-register operation order and memory/drain/branch order: PASS")


class Trace(s.CTA):
    def gmem(self, op, args, mask):
        ptr = args[1 if op.startswith("LD") else 0][1:-1]
        digest.update(op.encode() + mask.tobytes() + self.addr(ptr)[mask].tobytes())
        super().gmem(op, args, mask)
        if op.startswith("ST"):
            r = int(args[1][1:])
            digest.update(self.reg[r : r + 4, mask].tobytes())
        if op == "LDG.E.128" and args[0] != "R32":
            c = counts[len(steps) // 4]
            for addr in self.addr(ptr)[mask].tolist():
                # Normalize head index to compare four sampled query CTAs as one head.
                h = self.block // 4
                if self.base[4] <= addr < self.base[4] + self.memory[4].nbytes:
                    addr -= h * 1024 * 128
                else:
                    addr -= h * 128
                c[addr] += 1

    def smem(self, op, args, mask):
        ptr = args[1 if op == "LDS" else 0][1:-1]
        r, imm = ptr.split("+")
        bank = ((self.u(r) + int(imm, 0)) // 4) % 32
        for v, m in zip(bank.reshape(8, 32), mask.reshape(8, 32)):
            banks[(op, int(m.sum()))] += 1
            assert len(np.unique(v[m])) == m.sum()
        super().smem(op, args, mask)

    def run(self):
        result = super().run()
        steps.append(result)
        return result


s.CTA = Trace
positions = (0, 30, 31, 32, 60, 61, 63, 64, 156, 745, 746, 748, 749, 750, 1022, 1024, 45000, 524284)
results = []
for src in (base, probe):
    s.SOURCE = isa.SOURCE = src
    form = isa.check(table)
    print(json.dumps(form))
    banks = Counter()
    steps = []
    counts = defaultdict(Counter)
    digest = sha256()
    run = s.simulate(positions)
    for j, t in enumerate(positions):
        if t >= 749:
            assert Counter(counts[j].values()) == {4: 747 * 16, 3: 32, 2: 32, 1: 32}
            assert steps[4 * j : 4 * j + 4] == [steps[-1]] * 4
    print(json.dumps(run))
    print(
        "steps by CTA",
        steps,
        "shared warp accesses",
        banks,
        "Global trace SHA256",
        digest.hexdigest(),
        "Full K/V packet multiplicities",
        Counter(counts[len(positions) - 1].values()),
    )
    results.append((run["cases"], banks, steps, digest.digest()))
assert results[0] == results[1]
print("PASS")
