#!/usr/bin/env python3
"""Recount encoded S fields on the full-window control path. Never a cycle estimate."""

from collections import Counter
from pathlib import Path
import re
from audio_sass.assembly import compare_instructions
from audio_sass.build import legality
from audio_sass.evidence import file_hash, load, required

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "results/dev4/assembly"


def count(rows):
    labels = {}
    stalls = []
    branch = None
    for row in rows.splitlines():
        if not row.startswith("L_") or not row.endswith(";"):
            continue
        name, code = row.split(": ", 1)
        labels[name] = len(stalls)
        stalls.append(int(re.search(r":S(\d+)\]", code)[1]))
        if " BRA " in code:
            required(branch is None, "unexpected extra branch")
            branch = (labels[code.split()[-2]], len(stalls))
    start, end = branch
    required((start, end, len(stalls)) == (78, 219, 378), "different control path")
    loop = stalls[start:end]
    full = stalls[:start] + loop * 12 + stalls[end:]
    required(len(full) == 1929, "wrong path length")
    return dict(
        static_stall_field_sum=sum(stalls),
        loop_field_sum=sum(loop),
        full_path_field_sum=sum(full),
        full_path_counts={str(k): v for k, v in Counter(full).items()},
    )


def main():
    rows = load(DIAG / "stall-fields.json")["rows"]
    for variant, record in zip(("ring", "interleaved", "latency-trial"), rows, strict=True):
        source = (
            ROOT / "experiments/pipeline/probe.sass"
            if variant == "interleaved"
            else ROOT / "src/audio_sass/kernels/ring_sm120.sass"
        )
        stem = variant if variant == "latency-trial" else variant + "-decoded"
        scheduled = DIAG / (stem + ".sass")
        check = variant if variant == "latency-trial" else variant + "-accepted"
        legality(load(DIAG / (check + ".jsonl")))
        required(file_hash(scheduled) == record["scheduled_sha256"], "different scheduled source")
        required(
            compare_instructions(source.read_text(), scheduled.read_text()) == 378,
            "different operands",
        )
        sums = count(scheduled.read_text())
        required(all(record[k] == v for k, v in sums.items()), "different S fields")
        print(
            variant,
            sums["static_stall_field_sum"],
            sums["loop_field_sum"],
            sums["full_path_field_sum"],
        )


if __name__ == "__main__":
    main()
