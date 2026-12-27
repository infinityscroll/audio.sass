"""Run Compute Sanitizer on the actual fused operator, outside all timing paths."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import torch
from .build import SYMBOLS
from .cache import AttentionCache
from .evidence import dump, file_hash, identity, load, required
from .layout import PAST, Q, H, D
from .oracle import chronological, same_bits

TOOLS = ("memcheck", "initcheck", "synccheck", "racecheck")
CASES = (0, 31, 156, 748, 749, 752, 1022, 1024, 45000, 524284)


@torch.inference_mode()
def exercise(op):
    host = identity(torch.device("cuda"))
    cache = AttentionCache(
        device="cuda",
        layers=1,
        backend="sass" if op == "sass" else "cuda",
        variant=dict(cuda="unroll1", cuda2="unroll2", sass="paired")[op],
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    g = torch.Generator(device="cuda").manual_seed(2602)
    for seen in CASES:
        x = torch.randn(1, 3, Q, H, D, device="cuda", generator=g).bfloat16()
        q, k, v = x[0]
        n = min(PAST, seen)
        old = torch.randn(2, n, H, D, device="cuda", generator=g).bfloat16()
        cache.kv.fill_(float("nan"))
        cache.kv[0, :, :, torch.arange(seen - n, seen, device="cuda") % cache.capacity] = old.transpose(
            1, 2
        )
        cache.positions.copy_(torch.arange(seen, seen + Q, device="cuda")[None])
        (y,) = cache.run(x)
        expected = chronological(q, *old, k, v)
        torch.testing.assert_close(y.float(), expected.float(), atol=0.016, rtol=0.02)
        for plane, got in enumerate(cache.ordered(0)):
            want = torch.cat((old[plane], x[0, plane + 1]))[-PAST:].transpose(0, 1)[None]
            required(same_bits(got, want), "ordered KV mismatch")
    torch.cuda.synchronize()
    return dict(status="PASS", op=op, native=cache.native, cases=list(CASES), identity=host)


def check_log(tool, text):
    pattern = (
        r"RACECHECK SUMMARY: 0 hazards displayed"
        if tool == "racecheck"
        else r"ERROR SUMMARY: 0 errors\b"
    )
    required(
        tool in TOOLS
        and re.search(pattern, text)
        and not re.search(
            r"No kernels were profiled|No attachable process|not supported|timed out", text, re.I
        ),
        f"inconclusive {tool} log",
    )


def launch(op, out):
    out.mkdir(parents=True, exist_ok=False)
    receipts = {}
    for tool in TOOLS:
        target = out / (tool + ".json")
        log = out / (tool + ".log")
        cmd = [
            "compute-sanitizer",
            "--tool",
            tool,
            "--error-exitcode",
            "99",
            "--kernel-name",
            f"kns={SYMBOLS[op]}",
            sys.executable,
            "-B",
            "-m",
            "audio_sass.sanitize",
            "--exercise",
            "--op",
            op,
            "--out",
            str(target),
        ]
        with log.open("x") as stream:
            subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=900)
        check_log(tool, log.read_text())
        r = load(target)
        required(
            r["status"] == "PASS" and r["op"] == op and r["cases"] == list(CASES), "wrong exercise"
        )
        receipts[tool] = dict(log_sha256=file_hash(log), exercise_sha256=file_hash(target))
    dump(out / "sanitizers.json", dict(status="PASS", op=op, tools=receipts))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--op", choices=SYMBOLS, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exercise", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.exercise:
        result = exercise(args.op)
        dump(args.out, result)
        print(json.dumps(result["cases"]))
    else:
        launch(args.op, args.out)
        print("PASS", args.op, *TOOLS)


if __name__ == "__main__":
    main()
