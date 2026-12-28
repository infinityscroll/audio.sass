#!/usr/bin/env bash
# Local, existing, authorized Linux hardware only. No provisioning, uploads,
# downloads or unseen inputs. Never run in the active neighboring worktree.
set -euo pipefail
[[ $(uname -s) == Linux ]] || { echo 'Linux NVIDIA device required' >&2; exit 1; }
project=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
vox=${AUDIO_SASS_VOX:?set an isolated patched source extraction}
run=${AUDIO_SASS_RUN:?set a fresh absolute evidence root}
[[ $vox = /* && $run = /* && ${VOX_DATA:-} = /* && -f $vox/.revision && -x $vox/.venv/bin/python ]] || exit 2
[[ $(cat "$vox/.revision") = d6dbb708a17232048d2476b2d3917b0732c4cb13 ]] || exit 2
[[ ${VOX_ROLE:-} == development || ${VOX_ROLE:-} == release ]] || exit 2
export VOX_FACTOR=3 VOX_PHASES=0 VOX_FILE_POLICY=3 VOX_LIVE=1 VOX_STUDY="$run/reference"
export VOX_RUN="$run/work" AUDIO_SASS_BUILD="$run/build" PYTHONDONTWRITEBYTECODE=1
unset VOX_TRIAL NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
source "$vox/scripts/env.sh"
python -B -c 'from audio_sass.evidence import pinned_vox; from vox.assets import require_gpu; pinned_vox(); print(require_gpu())'
recipe=$run/frozen.json
bench=(python -B -m audio_sass.benchmark --device cuda --source vox-debug)
label() {
    python -B - "$recipe" "$1" <<'PY'
import sys, torch
from pathlib import Path
from audio_sass.evidence import identity
from audio_sass.freeze import frozen
from audio_sass.qualification import label_for
print(label_for(frozen(Path(sys.argv[1]),identity(torch.device('cuda'))), sys.argv[2]))
PY
}
case ${1:-} in
    references)
        # Only original debug/calibration assets. In particular do not run the
        # adjacent project's corpus, speakers, soak or validation-file plans.
        for part in qualify graph exact fused; do scripts/live-study.sh "$part"; done
        ;;
    build)
        python -B -m audio_sass.build cuda --out "$AUDIO_SASS_BUILD"
        python -B -m audio_sass.build sass --out "$AUDIO_SASS_BUILD" --cubit "${CUBIT_ROOT:?}"
        ;;
    native)
        for op in cuda cuda2 sass; do
            dest=$run/native/$op
            python -B "$project/tools/run_sanitizer.py" --op "$op" --out "$dest/sanitizers"
            # Fresh process, no nested Nsight or Compute Sanitizer subscriber.
            python -B -m audio_sass.machine --op "$op" --out "$dest/machine"
        done
        AUDIO_SASS_GPU_TEST=1 python -B -m unittest discover -v -s "$project/tests" -p test_device.py
        ;;
    pilot)
        "${bench[@]}" --out "$run/pilot" --sweep --modes graph eager --ticks 8 --blocks 1
        ;;
    development)
        "${bench[@]}" --phase development --pilot "$run/pilot" --out "$run/development" --sweep --modes graph eager
        ;;
    freeze)
        python -B -m audio_sass.freeze --development "$run/development" --out "$recipe"
        ;;
    confirmation)
        "${bench[@]}" --phase confirmation --frozen "$recipe" --out "$run/confirmation"
        ;;
    parity)
        # Keep the failure receipt of every rejected backend. No retries with
        # different shapes, precision, words, or layouts after a failed gate.
        failed=0
        for b in exact fused sdpa flash_attn flashinfer cuda sass; do
            dir=$run/audio/$b
            mkdir -p "$dir"
            name=$(label "$b") || { failed=1; continue; }
            python -B -m bench.live_isolation --audio "$name" --decoder full --frontend processor \
                --delay-ms 480 --out "$dir/isolation.json" || failed=1
            if [[ $b == exact || $b == fused ]]; then continue; fi
            stem=$dir/trace
            nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
                --capture-range=cudaProfilerApi --capture-range-end=stop --output="$stem" \
                python -B -u -m audio_sass.vox_check --audio "$name" --out "$dir" --trace \
                && nsys export --type=sqlite --output="$stem.sqlite" "$stem.nsys-rep" \
                && python -B -m audio_sass.vox_check --out "$dir" --audit || failed=1
        done
        exit "$failed" ;;
    gate)
        python -B -m audio_sass.qualification --root "$run" --frozen "$recipe" --out "$run/eligibility.json"
        ;;
    *) echo 'usage: scripts/linux.sh references|build|native|pilot|development|freeze|confirmation|parity|gate' >&2; exit 2 ;;
esac
