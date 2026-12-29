"""Symbolic register check of one pinned SM120 path; not a GPU or arithmetic emulator."""

from argparse import ArgumentParser
from pathlib import Path
import re
import subprocess

from audio_sass.evidence import required
from experiments.ordered_next.build import check_next


def check(body):
    # Production, addresses within a tile and numerical results are out of scope.
    # Tag loads by shared offset from the reviewed bases. Follow C.x/C.z (the
    # two outputs used), the FP32 sum, and their register moves to reciprocal.
    reg = {"Z": 0}
    c, mass, step = [0, 0], 0, 0
    for pc, op, args in re.findall(r"/\*([\da-f]+)\*/\s+(\S+)\s+([^;\n]*)", body):
        if not (0x1050 <= int(pc, 16) <= 0x2CE0 or int(pc, 16) == 0x2D30):
            continue  # skip slow-path call, just as in build._consumer
        if op not in (
            "LDS",
            "LDS.128",
            "LDSM.16.MT88.4",
            "MOV",
            "FMUL",
            "FADD",
            "HMMA.1688.F32.BF16",
            "MUFU.RCP",
        ):
            continue
        dst, *src = [int(a) if a != "Z" else a for a in re.findall(r"\bR(\d+|Z)\b", args)]
        if op.startswith("LDS"):
            offset = int((re.findall(r"0x[\da-f]+", args) or ["0"])[0], 16)
            if op == "LDS":
                required("[R0+UR5+" in args and offset % 16 == 0, "stats base")
                tag, base = ("factor", 0x78C0) if offset < 0x7980 else ("half", 0x7980)
                reg[dst] = (tag, (offset - base) // 16)
            elif op == "LDS.128":
                required("[R3+" in args and offset % 256 == 0, "P base")
                for i in range(4):
                    reg[dst + i] = ("P", (offset - 0x6000) // 256 * 4 + i)
            else:
                required(src == [2] and offset % 512 == 0, "V base")
                for i in range(4):
                    reg[dst + i] = ("V", offset // 256 + i // 2, i % 2)
        elif op == "MOV":
            reg[dst] = reg[src[0]]
        elif op in ("FMUL", "FADD"):
            reg[dst] = (op, reg[src[0]], reg[src[1]])
        elif op == "HMMA.1688.F32.BF16":
            a, b, carry = src
            if step % 8 == 0:
                factor = ("factor", step // 8)
                c = [("FMUL", value, factor) for value in c]
                mass = ("FMUL", mass, factor)
                for half in (0, 1):
                    mass = ("FADD", mass, ("half", step // 4 + half))
            required([reg[a], reg[a + 1]] == [("V", step, i) for i in range(2)], "V order")
            required(reg[b] == ("P", step), "P order")
            required([reg[carry], reg[carry + 2]] == c, "MMA carry")
            c = [("C", step, i) for i in range(2)]
            reg[dst], reg[dst + 2] = c
            step += 1
        else:
            required(step == 96 and [reg[12], reg[14]] == c, "final C")
            required(reg[src[0]] == mass, "ordered denominator")
            return
    raise ValueError("missing normal reciprocal")


def audit(folder):
    check_next(folder)
    sass = subprocess.check_output(["nvdisasm", "-c", folder / "ordered.cubin"], text=True)
    body = sass.split("\nvalue8:\n")[1].split("\n//--")[0]
    check(body)
    # Corrupt only in-memory text, never a source file or device image.
    for old, new, reason in (
        ("R20, R8, R12, R4", "R20, R8, R13, R4", "P order"),
        ("R0+UR5+0x7af0", "R0+UR5+0x7ae0", "ordered denominator"),
        ("R20, R10, R13, R20", "R20, R10, R13, R4", "MMA carry"),
    ):
        try:
            check(body.replace(old, new, 1))
        except ValueError as error:
            required(str(error) == reason, "wrong negative control")
        else:
            raise ValueError("accepted changed " + reason)
    print("PASS: full-path V, P, C and mass tags; rejected three mutated listings")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
