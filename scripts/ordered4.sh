#!/usr/bin/env bash
# Reproduce locally in a fresh workspace. Does not allocate hardware or fetch model/audio.
set -euo pipefail
umask 077
fail() { echo "ordered4: $*" >&2; exit 2; }
usage='usage: bash scripts/ordered4.sh --verify | --prepare-only | --demo | --study'
[[ $# == 1 ]] || fail "$usage"
project=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
src=$project/experiments/ordered4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE PYTHONHOME PYTHONPATH PYTHONOPTIMIZE
case "$1" in
  --verify)
    cd "$project"
    export PYTHONPATH="$project/src:$project"
    python3 -B -m unittest -v experiments.ordered4.{test_mapping,test_paired,test_replay,test_records}
    exec python3 -B -m experiments.ordered4.verify ;;
  --prepare-only) exec bash "$project/scripts/compact-voxtral.sh" --prepare-only ;;
  --demo|--study) ;;
  *) fail "$usage" ;;
esac
[[ ${VOX_ROLE:-} == development ]] || fail 'export VOX_ROLE=development on one authorized PRO 6000 Server Edition'
[[ ${VOX_BASE_PYTHON:-} == /* && -x $VOX_BASE_PYTHON ]] || fail 'set VOX_BASE_PYTHON to an absolute Python 3.12 path with torch 2.15.0+cu132'
[[ ${VOX_DATA:-} == /* && -d $VOX_DATA/model && -d $VOX_DATA/audio ]] || fail 'set VOX_DATA to an absolute, populated, local model and debug audio root'
[[ $(uname -sm) == 'Linux x86_64' ]] || fail 'requires Linux x86_64'
for tool in uv nvcc cuobjdump c++ nvidia-smi nsys; do command -v "$tool" >/dev/null || fail "missing $tool"; done
if [[ $1 == --study ]]; then command -v compute-sanitizer >/dev/null || fail 'missing compute-sanitizer'; fi
info=$(bash "$project/scripts/compact-voxtral.sh" --prepare-only)
printf '%s\n' "$info"
S=$(sed -n 's/^Workspace: //p' <<< "$info")
V=$S/vox
[[ $S == /* && -d $V && ! -e $V/.venv ]] || fail 'expected a fresh pinned export'
R=$S/receipts
mkdir "$R" "$S/caller"
export VOX_LIVE=1 VOX_FACTOR=3 VOX_PHASES=0 VOX_FILE_POLICY=3 VOX_RUN="$S/work"
export UV_PYTHON_DOWNLOADS=never PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONPATH="$V:$V/.build/current"
export CUDA_HOME
CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
cd "$S/caller"
"$VOX_BASE_PYTHON" -BP - <<'PY'
from pathlib import Path
from hashlib import file_digest
import os, subprocess, torch, sys
from vox.assets import cases, check_model, require_gpu
from vox.doctor import check_settings, check_host
if sys.version_info[:2]!=(3,12) or str(torch.__version__)!='2.15.0+cu132':
    raise SystemExit('use the pinned PyTorch container')
check_settings(os.environ, role='development')
check_host('development', require_gpu(), subprocess.check_output(
    ['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip())
with (Path(torch.__file__).parent/'lib/libtorch_cuda.so').open('rb') as f:
    if file_digest(f,'sha256').hexdigest()!='0d3cd4831095b64c764889ac93d502e1307358a4d431e27b9db305332e466f3d':
        raise SystemExit('different Torch CUDA library; qualify its reference before use')
print('Verified clips:', [row['id'] for row,_ in cases('debug')])
check_model()
PY
bash "$V/scripts/setup.sh"
export VIRTUAL_ENV="$V/.venv" PATH="$V/.venv/bin:$PATH"
PY=$V/.venv/bin/python
wheel=audio_sass_ordered4-0.1.0.dev1-py3-none-any.whl
core=audio_sass-1.0.0.dev6-py3-none-any.whl
if [[ -n ${AUDIO_SASS_WHEELS:-} ]]; then
    w=$AUDIO_SASS_WHEELS
    [[ $w == /* && -f $w/$core && -f $w/$wheel ]] || fail 'expected an absolute directory with both measured wheels'
    (cd "$w"; sha256sum -c - <<HASH
304ab530dd51e0a9b6cb8462d91ce5fe209b9b66e3b28f6e013c7e46e2cf8154  $core
db1a1c6b4e45ca6e1dea983a3a68bdfd8a4d1e96b5d274749d5f31e059629b81  $wheel
HASH
    )
else
    # Build both from the supplied checkout, never in the original source tree.
    w=$S/wheels
    uv pip install --python "$PY" --no-deps 'wheel==0.48.0'
    mkdir -p "$S/core/src" "$w"
    cp "$project"/{pyproject.toml,QUICKSTART.md,LICENSE,README.md} "$S/core/"
    cp -R "$project/src/audio_sass" "$S/core/src/"
    SOURCE_DATE_EPOCH=1704067200 uv build "$S/core" --wheel --offline --no-build-isolation --out-dir "$w"
    "$PY" -BP "$src/addon.py" --out "$S/companion"
    cp "$S/companion/$wheel" "$w/"
fi
uv --no-config pip install --python "$PY" --offline --no-index --no-deps "$w/$core" "$w/$wheel"
"$PY" -BP "$src/bind_install.py" "$w/$wheel" > "$R/installed-sources.json"
"$PY" -BP - <<'PY'
from pathlib import Path
import sys, audio_sass
from audio_sass.evidence import code_hash, pinned_vox, required
required(Path(audio_sass.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),'shadowed core')
required(code_hash()=='ddcb70c5cdca828746f363f903079a15f4ec3cf5c9fd97a64c42a695fedbc66d','changed core sources')
pinned_vox()
PY
bash "$V/scripts/build.sh"
bash "$V/scripts/audio-ops.sh" build
"$PY" -BP -m vox.doctor --role development --build-only > "$R/doctor.json"
"$PY" -BP -m audio_sass_ordered4.driver --build "$S/native"
[[ $(sha256sum "$S/native/ordered.cubin" | cut -d' ' -f1) == cf0a33aabd8154d2d12e7c672cc33bb9da7089da840a9459d45991efa0a8d2a7 ]] || fail 'not the measured image'
# Source experiments are visible only where required. Python -P suppresses the caller directory.
mod() { local m=$1; shift; PYTHONPATH="$project:$PYTHONPATH" "$PY" -BuP -m "experiments.$m" "$@"; }
if [[ $1 == --study ]]; then
    uv pip install --python "$PY" --no-deps 'wheel==0.48.0' 'einops==0.8.2' 'ninja==1.13.2'
    PY="$PY" WORK="$S/flash" V="$V" bash "$project/scripts/flash-kv.sh"
    flash=$("$PY" -BP -c 'import torch,flash_attn_2_cuda as f; from audio_sass.evidence import file_hash; print(file_hash(f.__file__))')
    printf 'New FlashAttention library: %s\n' "$flash" | tee "$R/flash-pin.txt"
    mod tile4.bench build --build "$S/tile4"
    c++ -std=c++17 -O2 -Wall -I"$CUDA_HOME/include" "$src/safe.cpp" -L"$CUDA_HOME/lib64/stubs" -lcuda -o "$S/safe"
    "$S/safe" "$S/native/ordered.cubin" v1
    mod ordered4.pilot --build "$S/native" --out "$R/pilot"
    "$PY" -BS -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["winner"]!="v1")' "$R/pilot/pilot.json" || fail 'selection changed'
    mod ordered4.replay --build "$S/native" --out "$R/quick" --quick
    mod ordered4.replay --build "$S/native" --out "$R/prove"
    mod ordered4.paired measure --build "$S/native" --tile "$S/tile4" --out "$R/paired" --variant v1 --fa-sha256 "$flash"
    mod ordered4.paired audit --out "$R/paired" --fa-sha256 "$flash"
    for tool in memcheck initcheck synccheck racecheck; do
        compute-sanitizer --tool "$tool" --error-exitcode 99 "$S/safe" "$S/native/ordered.cubin" v1 2>&1 | tee "$R/$tool.txt"
    done
    PYTHONPATH="$project:$PYTHONPATH" nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi --capture-range-end=stop -o "$R/model" \
        "$PY" -BuP -m experiments.ordered4.replay --build "$S/native" --out "$R/profile" --profile
    nsys export --type sqlite --output "$R/model.sqlite" "$R/model.nsys-rep"
    mod ordered4.trace --build "$S/native" --report "$R/model.nsys-rep" --database "$R/model.sqlite" --proof "$R/profile/proof.json" --out "$R/trace.json"
    mod ordered4.burst --pass-record "$R/prove/proof.json" --build "$S/native" --out "$R/burst"
fi
"$PY" -BuP -m audio_sass_ordered4.replay --build "$S/native" --out "$R/installed"
"$PY" -BuP "$src/install_check.py" --build "$S/native" --wheel "$w/$wheel" --proof "$R/installed/proof.json" --out "$R/demo.json"
if [[ $1 == --demo ]]; then
    "$PY" -BuP "$src/show_words.py" "$S"
else
    "$PY" -BuP "$src/paced.py" --build "$S/native" --installed "$R/demo.json" --out "$R/paced"
    c++ -shared -fPIC -Wall -Wextra -Werror -O2 -std=c++17 -I"$CUDA_HOME/include" "$src/counter.cpp" \
        -L"$CUDA_HOME/lib64" -Wl,-rpath,"$CUDA_HOME/lib64" -lcupti -o "$S/counter.so"
    "$PY" -BuP "$src/counter.py" --build "$S/native" --lib "$S/counter.so" --proof "$R/installed/proof.json" --out "$R/counter.json"
fi
printf 'Receipts: %s\nUse the tested workspace: export O4_ROOT=%q VOX_DATA=%q\n' "$R" "$S" "$VOX_DATA"
