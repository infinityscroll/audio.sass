"""Run the wheel's native exercise with producer-aware Compute Sanitizer coverage."""

import argparse
from pathlib import Path
import subprocess
import sys

from audio_sass.build import SYMBOLS
from audio_sass.evidence import dump, file_hash, load, required
from audio_sass.sanitize import CASES, TOOLS, check_log


def launch(op, out):
    out.mkdir(parents=True, exist_ok=False)
    receipts = {}
    for tool in TOOLS:
        target = out / f"{tool}.json"
        log = out / f"{tool}.log"
        cmd = ["compute-sanitizer", "--error-exitcode", "99", "--tool", tool]
        # Initcheck must also see the PyTorch kernels that initialize the inputs.
        if tool != "initcheck":
            cmd.extend(["--kernel-name", f"kns={SYMBOLS[op]}"])
        cmd.extend(
            [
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
        )
        with log.open("x") as stream:
            subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=900)
        check_log(tool, log.read_text())
        result = load(target)
        required(
            result["status"] == "PASS" and result["op"] == op and result["cases"] == list(CASES),
            "wrong exercise",
        )
        receipts[tool] = dict(log_sha256=file_hash(log), exercise_sha256=file_hash(target))
    dump(out / "sanitizers.json", dict(status="PASS", op=op, tools=receipts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=SYMBOLS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    launch(args.op, args.out)
    print("PASS", args.op, *TOOLS)


if __name__ == "__main__":
    main()
