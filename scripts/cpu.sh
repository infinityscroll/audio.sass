#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0
py=${PYTHON:-python3}
"$py" -B -m unittest discover -s tests -v
"$py" -B -m audio_sass.demo
"$py" -B tools/simulate.py
if [[ $# -ne 0 ]]; then
    repo=$(cd "$1" && pwd -P)
    ref=d6dbb708a17232048d2476b2d3917b0732c4cb13
    "$py" -B tools/adapter_patch.py "$repo"
    scratch=$(mktemp -d "${TMPDIR:-/tmp}/audio-sass-ref.XXXXXXXX")
    trap 'rm -rf -- "$scratch"' EXIT
    git -C "$repo" archive "$ref" vox bench cuda scripts/build.sh scripts/audio-ops.sh \
        manifests/linux.lock manifests/audio.json manifests/study.json manifests/live-study.json | tar -x -C "$scratch"
    printf '%s\n' "$ref" > "$scratch/.revision"
    (cd "$scratch"; git apply --no-index "$OLDPWD/integration/voxtral.patch")
    export PYTHONPATH="$PWD/src:$scratch"
    "$py" -B -c 'from audio_sass.evidence import pinned_vox; pinned_vox()'
    "$py" -B tools/virtual_pcm.py
    "$py" -B tools/hf_cpu.py --backend exact --strict
    for seed in 817 818 819; do
        "$py" -B tools/hf_cpu.py --backend compact --model-seed "$seed" --strict
    done
    # This last command is a diagnostic. Its printed strict_bits must be read,
    # never inferred from the exit status of the rest of the CPU suite.
    "$py" -B tools/hf_cpu.py --backend sdpa
fi
