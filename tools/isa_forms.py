#!/usr/bin/env python3
"""Static vocabulary check against a pinned public Cubit table. Not an assembler."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re
from audio_sass.build import TABLE, CUBIT_REV, digest
from simulate import instructions, SOURCE


def form(arg):
    for pattern, label in [
        (r"-?R(?:Z|[0-9]+)", "R"),
        (r"URZ", "UR"),
        (r"!?P(?:T|[0-6])", "P"),
        (r"UPT", "UP"),
        (r"SR_\w+\.X", "L"),
        (r"c\[0x0\]\[0x[0-9a-f]+\]", "cAI"),
        (r"\[R[0-9]+(?:\+0x[0-9a-f]+)?\]", "ARI"),
        (r"-?0x[0-9a-f]+|pair_loop", "II"),
    ]:
        if re.fullmatch(pattern, arg):
            return label
    raise ValueError(arg)


def check(path):
    raw = path.read_bytes()
    if digest(raw) != TABLE:
        raise ValueError("wrong table bytes")
    table = json.loads(gzip.decompress(raw))["instructions"]
    counts = Counter()
    for guard, op, args in instructions(SOURCE)[1]:
        if not re.fullmatch("!?P[T0-6]", guard):
            raise ValueError("wrong predicate")
        name, *mods = op.split(".") if not op.startswith("BAR.") else [op]
        key = "_".join([name, *map(form, args)])
        if ",".join(sorted(mods)) not in table[key]["mod_groups"]:
            raise ValueError(f"unknown {key} modifiers {mods}")
        if op in ("STG.E.128", "LDG.E.128"):
            reg = args[1 if op.startswith("STG") else 0]
            if int(reg[1:]) % 4:
                raise ValueError("unaligned vector register")
        if op in ("IMAD.WIDE.U32", "LDC.64") and int(args[0][1:]) % 2:
            raise ValueError("unaligned register pair")
        counts[op] += 1
    return dict(
        status="PASS",
        scope="Mnemonic, modifier and operand families plus vector/pair alignment. "
        "Not grammar, encoding, hazards, assembly, loading or hardware.",
        cubit=CUBIT_REV,
        table_sha256=TABLE,
        source_sha256=digest(SOURCE.read_bytes()),
        instruction_count=sum(counts.values()),
        mnemonics=dict(sorted(counts.items())),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    print(json.dumps(check(p.parse_args().table), indent=2))
