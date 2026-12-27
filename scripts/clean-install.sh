#!/usr/bin/env bash
# Explicitly offline. Only the fresh venv receives the built wheel. Never mutate
# or upgrade the supplying interpreter's PyTorch / NumPy installation.
set -euo pipefail
project=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
work=${1:?usage: scripts/clean-install.sh /absolute/new/directory}
[[ $work = /* && ! -e $work ]] || { echo 'pass an empty, not-yet-created absolute directory' >&2; exit 2; }
python=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PIP_NO_INDEX=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 SOURCE_DATE_EPOCH=1704067200
unset PYTHONPATH
mkdir -p "$work/tmp"
export TMPDIR="$work/tmp"
"$python" -B -m venv --without-pip --system-site-packages "$work/venv"
py="$work/venv/bin/python"
cd "$work"
"$py" -B -I - <<'PY'
from importlib.util import find_spec
import sys
assert sys.prefix != sys.base_prefix and find_spec('audio_sass') is None
for package in ('torch', 'numpy', 'setuptools', 'pip', 'wheel'):
    assert find_spec(package), 'provide ' + package + ' in the base interpreter'
PY
"$py" -B -I -m pip wheel --no-index --no-build-isolation --no-deps -w wheels "$project"
"$py" -B -I -m pip install --no-index --no-deps --no-compile wheels/audio_sass-*.whl
"$work/venv/bin/audio-sass-demo" >demo.json
"$work/venv/bin/audio-sass-bench" --out bench --layers 2 --ticks 3
"$work/venv/bin/audio-sass-bench" --audit --out bench
"$py" -B -I - <<'PY'
import sys, json, platform, importlib.metadata as md
from pathlib import Path
import audio_sass
from audio_sass.evidence import file_hash, code_hash
module = Path(audio_sass.__file__).resolve()
assert module.is_relative_to(Path(sys.prefix).resolve())
assert (module.parent/'voxtral.lock.json').is_file()
for f in ('ring.cu', 'ring_sm120.sass', 'pc_probe.cpp'):
    assert (module.parent/'kernels'/f).is_file()
wheel, = Path('wheels').glob('*.whl')
demo=json.load(open('demo.json'))
summary=json.load(open('bench/summary.json'))
assert demo['layers'] == 32 and demo['kv_and_clock'] == 'PASS'
assert summary['status']=='COMPLETE' and summary['role']=='cpu-only'
record = dict(status='PASS',scope='Fresh venv, no prior audio_sass; inherited installed Torch/NumPy and build tools, offline --no-deps wheel from outside checkout',
              python=platform.python_version(), system=platform.system(), architecture=platform.machine(),
              versions={p:md.version(p) for p in ['torch','numpy','audio-sass','setuptools','pip','wheel']},
              wheel=wheel.name, wheel_sha256=file_hash(wheel), code_sha256=code_hash(),
              full_shape_demo=demo, small_benchmark='2 layers, 3 ticks, CPU SDPA; raw audit passed')
text=json.dumps(record,indent=2,allow_nan=False)
Path('install.json').write_text(text+'\n')
print(text)
PY
