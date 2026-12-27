#!/usr/bin/env python3
"""Functional interpreter for the exact instruction subset in ring_sm120.sass.

Checks register math, predication, addresses and the softmax algorithm. It knows
nothing about Cubit encoding, control words, scoreboard latency or silicon. MUFU
uses NumPy and FFMA uses double intermediates, not an SM120 bit oracle.
"""
from hashlib import sha256
import json
from pathlib import Path
import re
import numpy as np
import torch
from audio_sass import D, H, Q
from audio_sass.layout import DIRECT, PAST
from audio_sass.oracle import chronological

SOURCE = Path(__file__).resolve().parents[1] / "src/audio_sass/kernels/ring_sm120.sass"
N = 256
TID = np.arange(N, dtype=np.uint32)
ALL = np.ones(N, bool)


def instructions(path):
    labels = {}
    ops = []
    for line in path.read_text().splitlines():
        line = line.split("//")[0].strip()
        if not line or line.startswith("."):
            continue
        if line.endswith(":"):
            labels[line[:-1]] = len(ops)
            continue
        line = re.sub(r"^\[B[^]]+\]\s+", "", line)
        if not line.endswith(";"):
            raise ValueError(line)
        words = line[:-1].replace(",", " ").split()
        pred = words.pop(0)[1:] if words[0].startswith("@") else "PT"
        ops.append((pred, words[0], words[1:]))
    return labels, ops


def bits(x):
    return x.view(torch.int16).numpy().view(np.uint32).reshape(-1)


def bf16(x):
    u = x.view(np.uint32)
    return (u + 0x7FFF + ((u >> 16) & 1)) >> 16


class CTA:
    def __init__(self, block, memory, program):
        self.labels, self.ops = program
        self.block = block
        self.reg = np.zeros((104, N), dtype=np.uint32)
        self.pred = {"PT": ALL}
        self.shared = np.zeros(9600 // 4, np.uint32)
        self.written = set()
        self.barrier = False
        self.memory = memory
        # Each simulated allocation starts just below a 4 GiB carry boundary.
        self.base = [((i + 2) << 32) - 4096 for i in range(6)]
        self.reads = [set() for _ in memory]
        self.stores = [set() for _ in memory]

    def predication(self, p):
        return ~self.pred[p[1:]] if p.startswith("!") else self.pred[p]

    def u(self, a):
        if a == "RZ":
            return np.zeros(N, np.uint32)
        if a.startswith("R"):
            return self.reg[int(a[1:])]
        if a.startswith("-R"):
            return -self.u(a[1:])
        return np.full(N, int(a, 0) & 0xFFFFFFFF, dtype=np.uint32)

    def addr(self, a):
        i = int(a[1:])
        return (self.reg[i + 1].astype(np.uint64) << 32) | self.reg[i]

    def fl(self, a):
        x = self.u(a.lstrip("-")).view(np.float32)
        return -x if a.startswith("-") else x

    def gmem(self, op, args, mask):
        if not mask.any():
            return
        load = op.startswith("LD")
        reg, ptr = args if load else reversed(args)
        i = int(reg[1:])
        n = 4 if op.endswith("128") else 1
        addresses = self.addr(ptr[1:-1])[mask]
        if (addresses % (n * 4)).any() or i % n:
            raise AssertionError("unaligned global access")
        valid = np.zeros(addresses.size, bool)
        lanes = np.flatnonzero(mask)
        for j, (base, mem) in enumerate(zip(self.base, self.memory)):
            ix = (addresses >= base) & (addresses + n * 4 <= base + mem.nbytes)
            if not ix.any():
                continue
            offset = ((addresses[ix] - base) // 4).astype(int)
            targets = lanes[ix]
            if load:
                self.reads[j].update(offset.tolist())
                for k in range(n):
                    self.reg[i + k, targets] = mem[offset + k]
            else:
                if len(np.unique(offset)) != len(offset) or self.stores[j].intersection(offset):
                    raise AssertionError("duplicate global writer")
                self.stores[j].update(offset.tolist())
                for k in range(n):
                    mem[offset + k] = self.reg[i + k, targets]
            valid |= ix
        if not valid.all():
            raise AssertionError("global access outside backing tensors")

    def smem(self, op, args, mask):
        load = op == "LDS"
        reg, ptr = args if load else reversed(args)
        rb, imm = ptr[1:-1].split("+")
        a = self.u(rb)[mask] + int(imm, 0)
        if ((a < 0x400) | (a >= self.shared.nbytes) | (a % 4 != 0)).any():
            raise AssertionError("shared access outside user segment")
        offset = a // 4
        if load:
            if not self.barrier or not self.written.issuperset(offset):
                raise AssertionError("uninitialized shared load")
            self.u(reg)[mask] = self.shared[offset]
        else:
            if (
                self.barrier
                or len(np.unique(offset)) != len(offset)
                or self.written.intersection(offset)
            ):
                raise AssertionError("duplicate or late shared writer")
            self.written.update(offset.tolist())
            self.shared[offset] = self.u(reg)[mask]

    def run(self):
        pc = steps = 0
        while steps < 5000:
            pred, op, args = self.ops[pc]
            active = self.predication(pred)
            pc += 1
            steps += 1
            if op == "EXIT":
                return steps
            if op == "BRA":
                if active.any() != active.all():
                    raise AssertionError("loop continuation must be uniform")
                if active.all():
                    pc = self.labels[args[0]]
                continue
            if op == "UIADD3":  # explicit dependency drain, no live data
                continue
            if op == "BAR.SYNC.DEFER_BLOCKING":
                if not active.all():
                    raise AssertionError("divergent barrier")
                self.barrier = True
                continue
            if op in ("LDG.E", "LDG.E.128", "STG.E.128"):
                self.gmem(op, args, active)
                continue
            if op in ("LDS", "STS"):
                self.smem(op, args, active)
                continue
            d, *a = args
            u, f = self.u, self.fl
            if op.startswith("ISETP."):
                lhs, rhs = (u(x).view(np.int32) for x in a[1:3])
                test = {"LT": lhs < rhs, "GE": lhs >= rhs, "EQ": lhs == rhs}[op.split(".")[1]]
                self.pred[d] = test & self.predication(a[3])
                continue
            if op == "LDC.64":
                offset = int(a[0].split("[")[-1][:-1], 0)
                index, remainder = divmod(offset - 0x380, 8)
                if remainder or not 0 <= index < len(self.base):
                    raise AssertionError("invalid LDC.64 parameter offset")
                value = np.full(N, self.base[index], dtype=np.uint64)
            elif op == "S2R":
                value = TID if a[0] == "SR_TID.X" else np.full(N, self.block, np.uint32)
            elif op == "MOV":
                value = u(a[0])
            elif op == "SEL":
                value = np.where(self.predication(a[2]), u(a[0]), u(a[1]))
            elif op == "LOP3.LUT" and a[3] == "0xc0":
                value = u(a[0]) & u(a[1])
            elif op == "SHF.L.U32" and a[2] == "RZ":
                value = u(a[0]) << u(a[1])
            elif op == "SHF.R.U32.HI" and a[0] == "RZ":
                value = u(a[2]) >> u(a[1])
            elif op == "IMAD.WIDE.U32":
                value = u(a[0]).astype(np.uint64) * u(a[1]) + self.addr(a[2])
            elif op == "IMAD":
                value = u(a[0]) * u(a[1]) + u(a[2])
            elif op == "IADD3":
                value = u(a[2]) + u(a[3]) + u(a[4])
            elif op == "SHFL.BFLY" and a[3] == "0x1f":
                d = a[0]
                value = u(a[1])[TID ^ u(a[2])]
            elif op == "FADD":
                value = f(a[0]) + f(a[1])
            elif op == "FMUL":
                value = f(a[0]) * f(a[1])
            elif op == "FFMA":
                value = (f(a[0]).astype(np.float64) * f(a[1]) + f(a[2])).astype(np.float32)
            elif op == "FMNMX" and a[2] == "!PT":
                value = np.maximum(f(a[0]), f(a[1]))
            elif op == "MUFU.EX2":
                value = np.exp2(f(a[0]))
            elif op == "MUFU.RCP":
                value = np.reciprocal(f(a[0]))
            elif op == "F2FP.BF16.F32.PACK_AB":
                value = (bf16(f(a[0])) << 16) | bf16(f(a[1]))
            else:
                raise ValueError(f"unsupported instruction: {op} {args}")
            if value.dtype == np.uint64:
                i = int(d[1:])
                if i & 1:
                    raise AssertionError("odd register pair")
                self.reg[i + 1, active] = value[active] >> 32
                value = value.astype(np.uint32)
            self.u(d)[active] = value.view(np.uint32)[active]
        raise AssertionError("nonterminating assembly loop")


@torch.inference_mode()
def simulate(positions=(0, 31, 156, 748, 749, 1022, 45000, 524284)):
    rng = torch.Generator().manual_seed(42)
    program = instructions(SOURCE)
    cases = []
    ring = torch.empty(2, H, DIRECT, D, dtype=torch.bfloat16)
    for seen in positions:
        n = min(seen, PAST)
        old = torch.randn(2, n, H, D, generator=rng).bfloat16()
        q, k, v = torch.randn(3, Q, H, D, generator=rng).bfloat16()
        ring.fill_(float("nan"))
        ring[:, :, torch.arange(seen - n, seen) % DIRECT] = old.transpose(1, 2)
        y = torch.full_like(q, float("nan"))
        rows = torch.arange(seen, seen + Q)
        target = chronological(q, *old.unbind(), k, v, dtype=torch.float64)
        memory = [bits(t) for t in (y, q, k, v, ring)] + [rows.numpy().view(np.uint32)]
        peak = 0.0
        for i, h in enumerate((0, 7, 19, 31)):
            cta = CTA(h * Q + i, memory, program)
            steps = cta.run()

            # One 16-byte packet per eight dimensions. No read is allowed to
            # touch a simultaneous writer, stale history, or another head.
            def packets(first, end):
                return {
                    ((plane * H + h) * DIRECT + row % DIRECT) * 32 + d
                    for plane in range(2)
                    for row in range(first, end)
                    for d in range(0, 32, 4)
                }

            if (
                cta.reads[4] != packets(max(0, seen + i - PAST), seen)
                or cta.stores[4] != packets(seen + i, seen + i + 1)
                or cta.stores[0] != {(i * H + h) * 32 + d for d in range(0, 32, 4)}
                or any(cta.stores[j] for j in (1, 2, 3, 5))
            ):
                raise AssertionError("wrong address set")
            for plane, expected in enumerate((k, v)):
                if not torch.equal(ring[plane, h, (seen + i) % DIRECT], expected[i, h]):
                    raise AssertionError("fresh KV changed")
            torch.testing.assert_close(y[i, h].float(), target[i, h].float(), rtol=0.01, atol=0.001)
            peak = max(peak, (y[i, h].float() - target[i, h].float()).abs().max().item())
        cases.append(dict(seen=seen, ctas=4, last_cta_steps=steps, max_abs_vs_fp64_to_bf16=peak))
    return dict(
        scope="CPU functional model of handwritten text only; no assembly, scheduling, or hardware",
        source_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
        instructions=len(program[1]),
        status="PASS",
        cases=cases,
    )


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
