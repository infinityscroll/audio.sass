"""Prepare one isolated, source-verified SASS diagnostic. Does not run GPU commands."""

import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import audio_sass
from audio_sass.evidence import code_hash, load, required

PROJECT = Path(__file__).resolve().parents[1]
VARIANTS = ("latency", "interleaved")


def recorded(variant):
    proof = load(PROJECT / "results/pro6000/native" / variant / "machine.json")
    required(proof["status"] == "PASS" and proof["op"] == "sass", "wrong machine receipt")
    return proof["identity"]["code_sha256"]


def prepare(variant, out):
    source = Path(audio_sass.__file__).resolve().parent
    out = out.resolve()
    required(variant in VARIANTS, "unknown schedule")
    required(
        not out.is_relative_to(PROJECT) and not out.is_relative_to(source.parent),
        "choose a fresh directory outside the checkout and package installation",
    )
    required(os.pathsep not in str(out), "destination cannot contain a PYTHONPATH separator")
    required(code_hash() == recorded("sass"), "installed audio_sass does not match this release")
    expected = recorded(variant)
    out.mkdir(parents=True, exist_ok=False)
    package = out / "audio_sass"
    shutil.copytree(source, package, ignore=shutil.ignore_patterns("__pycache__"))
    if variant == "interleaved":
        shutil.copyfile(
            PROJECT / "experiments/pipeline/probe.sass", package / "kernels/ring_sm120.sass"
        )
    else:
        build = package / "build.py"
        text = build.read_text()
        anchor = '        CUBIT_SYNC_CLASSES="1",'
        flags = '        CUBIT_SCHED2="1", CUBIT_SCHED2_LAT="sm120", CUBIT_SCHED2_STRICT="1",'
        required(text.count(anchor) == 1, "unexpected Cubit flag block")
        build.write_text(text.replace(anchor, anchor + "\n" + flags))

    # Import in a new interpreter so the installed module cache cannot mask the copy.
    actual = subprocess.check_output(
        [
            sys.executable,
            "-B",
            "-c",
            "from audio_sass.evidence import code_hash; print(code_hash())",
        ],
        cwd=out,
        env={**os.environ, "PYTHONPATH": str(out)},
        text=True,
    ).strip()
    required(actual == expected, f"{variant} source mismatch: {actual} != {expected}")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    trial = args.out.resolve()
    digest = prepare(args.variant, trial)
    print(f"# {args.variant}: verified code_sha256={digest}")
    print(
        f'''(
  set -eu
  trial={shlex.quote(str(trial))}
  cd "$trial"
  export PYTHONPATH="$trial${{PYTHONPATH:+:$PYTHONPATH}}" AUDIO_SASS_BUILD="$trial/build"
  mkdir "$AUDIO_SASS_BUILD"
  ln -s "$AUDIO_SASS_RUN/build/cuda" "$AUDIO_SASS_BUILD/cuda"
  "$PY" -B -m audio_sass.build sass --out "$AUDIO_SASS_BUILD" --cubit "$CUBIT_ROOT"
  "$PY" -B -m audio_sass.demo --backend sass --device cuda --layers 1
  "$PY" -B -m audio_sass.check --backend sass --ticks 480 --layers 32 --out "$trial/check.json"
  "$PY" -B -m audio_sass.machine --op sass --out "$trial/pc"'''
    )
    if args.variant == "latency":
        print(
            """  # Optional separate timing diagnostic, only after confirmation and audit:
  if [[ ${RUN_LATENCY_SWEEP:-0} == 1 ]]; then
    export PYTHONPATH="$PYTHONPATH:$AUDIO_SASS_VOX"
    "$PY" -Bu -m audio_sass.benchmark --device cuda --source vox-debug --out "$trial/timing" \\
      --sweep --modes graph --ticks 480 --blocks 12
  fi"""
        )
    print(")")


if __name__ == "__main__":
    main()
