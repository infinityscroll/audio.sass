# Ordered Next on a rebuilt Voxtral workspace

This is an **opt-in new replication**, not a way to verify or recreate the historical receipt. The frozen [runner](challenge.py) requires the two original Voxtral host-library hashes. Local paths and host linking can change those hashes even when the GPU instructions are identical. No binaries are distributed here. Use only trusted local sources, builds and output directories.

## 1. Prepare a private runner (CPU only)

From the checkout root, start with a **successful fresh** [Ordered4 `--demo`](../ordered4/README.md#install-and-replay-on-the-measured-hardware-class) on the intended PRO 6000 Server Edition. Keep its printed `O4_ROOT` and `VOX_DATA` exports, workspace and installed venv. That earlier step requires the GPU and verified local model and clips. Preparation itself uses Python, PyTorch, NumPy and CUDA 13.2.86 `cuobjdump`, not the GPU, model or audio. Use an absolute physical scratch path outside the checkout.

```bash
set -euo pipefail
CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")}
export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
V="$O4_ROOT/vox"; PY="$V/.venv/bin/python"
X=$(mktemp -d); X=$(realpath "$X"); R="$X/replication"; D="$X/next"
PYTHONPATH="$PWD" "$PY" -BP -m experiments.ordered_next.replicate --workspace "$O4_ROOT" --out "$R"
cat "$R/ordered_next_replica/binding.json"
```

The [preparer](replicate.py) checks the patched Voxtral source lock and revision, selected build links and receipts, exact v1 cubin, installed **480 + 48** strict proof and the demo's reuse, reopen and concurrent-admission checks. It extracts the single CUDA image from each actual library and compares the complete sorted `(symbol, SHA-256 of SM120 .text)` table against the original (11 decoder and 3 audio symbols). This is not proof of host-code equivalence. It records the two actual library digests and proof/demo hashes. Only the two dependency literals and plan/summary scope change in the private copy. The scope includes the binding digest even if both libraries match the originals. Both readers reject the other's trial.

## 2. New device experiment, only if authorized

Keep the same workspace. If `--demo` did not install the restricted FA2 control, build it as in [the study](../../scripts/ordered4.sh) and record its own digest **before timing**. Do not reuse a historical pin for a different build. The original source, import and loaded-extension checks still run.

```bash
export VOX_ROLE=development VOX_LIVE=1 VOX_PHASES=0 VOX_FILE_POLICY=3 VOX_FACTOR=3
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$R:$PWD:$V:$V/.build/current"
# Omit just these two build lines if the verified study control is already installed.
uv pip install --python "$PY" --no-deps wheel==0.48.0 einops==0.8.2 ninja==1.13.2
PY="$PY" V="$V" WORK="$X/flash" bash scripts/flash-kv.sh
pin=$("$PY" -BP -c 'import torch, flash_attn_2_cuda as f; from audio_sass.evidence import file_hash; print(file_hash(f.__file__))')
printf '%s\n' "$pin" > "$R/fa.sha256"
"$PY" -BP -m experiments.ordered_next.build --build "$D"
"$PY" -BP -m experiments.ordered_next.check_order "$D"
```

Before proceeding, run the standalone checks below using **this** `$D/ordered.cubin`. Require 22 passing cases, zero errors and zero hazards/warnings. `v1` here selects only the launch ABI. Do not run the historical challenge command. Stop on any failure. Keep the binding, both admissions, FA pin, builds, tool logs and original outputs together.

```bash
g++ -std=c++17 -O2 -Wall -I"$CUDA_HOME/include" experiments/ordered4/safe.cpp \
    -L"$CUDA_HOME/lib64/stubs" -lcuda -o "$X/safe"
"$X/safe" "$D/ordered.cubin" v1
for tool in memcheck initcheck synccheck racecheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 99 "$X/safe" "$D/ordered.cubin" v1 \
    2>&1 | tee "$R/$tool.txt"
done
```

```bash
"$PY" -BuP -m ordered_next_replica.challenge --build "$D" --out "$R/trial" --fa-sha256 "$pin"
```

The copied runner must independently pass the same synthetic, checkpoint, speech, graph, tape and all-tick gates before measuring. This is still a development operator comparison, **not** a release, WER or application speed claim. No new GPU result is asserted here.

## 3. Recheck this replication offline

Use the unchanged checkout, trusted private `$R` (including its generated Python package) and CPU Python with PyTorch and NumPy 2.2.6. No workspace or device required. This checks local consistency, not third-party authenticity.

```bash
PYTHONPATH="$R:$PWD/src:$PWD" python -BP -m ordered_next_replica.challenge --check \
    --out "$R/trial" --fa-sha256 "$(cat "$R/fa.sha256")"
PYTHONPATH="$PWD/src:$PWD" python -BP -m unittest -v experiments.ordered_next.test_replicate
```
