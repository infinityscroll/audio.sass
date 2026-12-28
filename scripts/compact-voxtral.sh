#!/usr/bin/env bash
# Local diagnostic, not a benchmark or qualification. Never install into either checkout.
set -euo pipefail
umask 077
fail() { echo "compact-voxtral: $*" >&2; exit 2; }
[[ $# == 1 ]] || fail 'usage: bash scripts/compact-voxtral.sh --prepare-only | --run'
case $1 in
    --prepare-only) ;;
    --run)
        [[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail 'need an authorized Linux x86-64 GPU host'
        [[ ${VOX_ROLE:-} == development || ${VOX_ROLE:-} == release ]] || fail 'set VOX_ROLE=development (PRO 6000 Server) or release (5090)'
        [[ ${VOX_DATA:-} == /* && -d $VOX_DATA/model && -d $VOX_DATA/audio ]] || fail 'set VOX_DATA to an absolute path with verified model/ and debug audio/'
        [[ ${VOX_BASE_PYTHON:-} == /* && -x $VOX_BASE_PYTHON ]] || fail 'set VOX_BASE_PYTHON to an absolute Python 3.12 path with torch 2.15.0+cu132'
        for tool in uv nvcc cuobjdump c++ nvidia-smi nsys; do command -v "$tool" >/dev/null || fail "missing $tool"; done
        ;;
    *) fail 'usage: bash scripts/compact-voxtral.sh --prepare-only | --run' ;;
esac
[[ ${VOX_GIT:-} == /* && -d $VOX_GIT ]] || fail 'set VOX_GIT to an absolute local Voxtral Git checkout'
project=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
repo=$(cd -- "$VOX_GIT" && pwd -P)
parent=$(cd -- "${TMPDIR:-/tmp}" && pwd -P)
[[ $parent/ != "$repo/"* && $parent/ != "$project/"* ]] || fail 'choose a TMPDIR outside both checkouts'
work=$(mktemp -d "$parent/compact-voxtral.XXXXXXXX")
echo "Workspace: $work"
V=$work/vox
revision=d6dbb708a17232048d2476b2d3917b0732c4cb13
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE PYTHONHOME PYTHONPATH PYTHONOPTIMIZE
export GIT_NO_LAZY_FETCH=1 GIT_ALLOW_PROTOCOL='' GIT_NO_REPLACE_OBJECTS=1
mkdir "$V"
git -C "$repo" archive "$revision" vox bench scripts manifests cuda LICENSE | tar -xf - -C "$V"
cd "$V"
printf '%s\n' "$revision" > .revision
git apply --no-index --check "$project/integration/voxtral.patch"
git apply --no-index "$project/integration/voxtral.patch"
# Standard library only here: no CUDA initialization, package installation or data access.
"${VOX_BASE_PYTHON:-python3}" -I -B -S - "$project/src/audio_sass/voxtral.lock.json" <<'PY'
import hashlib, json, sys
from pathlib import Path
pins = json.loads(Path(sys.argv[1]).read_text())
for name, expected in pins.items():
    if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
        raise SystemExit('changed pinned source: ' + name)
print('Verified patched Voxtral:', Path('.revision').read_text().strip(), len(pins), 'source hashes')
PY
if [[ $1 == --prepare-only ]]; then exit 0; fi

R=$work/evidence-$VOX_ROLE
mkdir "$R"
export AUDIO_SASS_VOX=$V AUDIO_SASS_RUN=$R AUDIO_SASS_BUILD=$R/build VOX_RUN=$R/work
export VOX_LIVE=1 VOX_FACTOR=3 VOX_PHASES=0 VOX_FILE_POLICY=3
export USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export UV_PYTHON_DOWNLOADS=never PIP_DISABLE_PIP_VERSION_CHECK=1
unset VOX_TRIAL NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
export CUDA_HOME
# Reject the wrong board or inputs before downloading any Python packages or compiling.
"$VOX_BASE_PYTHON" -B - <<'PY'
import os, subprocess
from vox.assets import cases, check_model, require_gpu
from vox.doctor import check_host, check_settings
role = os.environ['VOX_ROLE']
check_settings(os.environ, role=role)
check_host(role, require_gpu(), subprocess.check_output(
    ['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'], text=True).strip())
print('Verified debug clips:', [row['id'] for row, _ in cases('debug')], flush=True)
check_model()
PY
bash scripts/setup.sh
# The pinned setup creates .venv over the host torch. Build the local package from
# a copy because setuptools can write build/ and *.egg-info into a source tree.
mkdir -p "$work/package/src"
cp "$project"/{pyproject.toml,README.md,QUICKSTART.md,LICENSE} "$work/package/"
cp -R "$project/src/audio_sass" "$work/package/src/"
uv pip install --python .venv/bin/python --no-deps 'wheel==0.48.0'
uv pip install --python .venv/bin/python --no-deps --no-build-isolation "$work/package"
scripts/dist-python.sh - <<'PY'
import audio_sass, sys
from pathlib import Path
from audio_sass.evidence import pinned_vox, required
required(Path(audio_sass.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), 'shadowed audio_sass')
pinned_vox()
PY
bash scripts/build.sh
scripts/dist-python.sh -m vox.doctor --role "$VOX_ROLE" --build-only > "$R/doctor.json"
bash scripts/audio-ops.sh build
bash scripts/audio-ops.sh check --trials 32
scripts/dist-python.sh -u "$project/tools/compact_device.py" --out "$R/compact-proof.json"
scripts/dist-python.sh -u "$project/tools/compact_speech.py" --out "$R/compact-speech.json"
echo "Diagnostic complete: $R/compact-proof.json and $R/compact-speech.json"
