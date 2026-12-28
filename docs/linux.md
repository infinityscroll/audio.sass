# Linux/NVIDIA runbook

[What actually ran on the PRO](pro6000.md) includes a restricted FlashAttention build, one frozen timing comparison and separate diagnostics. This is the broader protocol, **not** a claim that every step passed. Use only an already-authorized idle host, a new evidence root and a fresh source extraction. They do not provision hardware. No personal recordings, historical validation/holdout data, LibriSpeech test-clean, reserved VoxPopuli speakers or reserved AMI soak are inputs to this project. Never point these commands at the active Voxtral checkout. Do not publish the local output directories.

See [the CPU-only assembler preflight](assembly.md) for two actual assemblies and their limits. Do not reuse those images here.

## 1. Isolate the pinned reference and install

For the matched study use Linux x86-64, **one** desktop NVIDIA GeForce RTX 5090 (SM120, driver 595.71.05), Python 3.12 with `torch==2.15.0+cu132`, cuDNN 9, CUDA Toolkit 13.2.86 including CUPTI development files, Compute Sanitizer, Nsight Systems 2025.6.3.541, C++20 compiler, `uv`, Git and Rust 1.87+. The pinned `vox.doctor` and decoder qualification still apply. Use `VOX_ROLE=development` and a completely separate evidence tree for RTX PRO 6000 Blackwell Server Edition. Neither PRO results nor another architecture can stand in for desktop results.

Run from the audio.sass project in Bash. Substitute the three local absolute input paths. `VOX_DATA` must already contain the pinned, verified model under `model/` plus the original **debug and calibration** assets under `audio/` for the upstream qualification. Do not fetch the whole corpus. No authenticated service or model download is needed by the checks themselves.

```bash
set -euo pipefail
export SASS_PROJECT="$PWD"
export VOX_GIT=/absolute/path/to/voxtral-megakernel
export VOX_DATA=/absolute/path/to/verified-model-and-dev-assets
export VOX_BASE_PYTHON=/absolute/path/to/python3.12
export VOX_ROLE=release                    # development for the separate PRO board only
export CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
export VOX_LIVE=1 VOX_FACTOR=3 VOX_PHASES=0 VOX_FILE_POLICY=3
export USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset VOX_TRIAL NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
export WORK=$(mktemp -d "$HOME/audio-sass.XXXXXXXX")
export AUDIO_SASS_VOX="$WORK/vox" AUDIO_SASS_RUN="$WORK/evidence" CUBIT_ROOT="$WORK/cubit"
export AUDIO_SASS_BUILD="$AUDIO_SASS_RUN/build" VOX_RUN="$AUDIO_SASS_RUN/work"
export V="$AUDIO_SASS_VOX" R="$AUDIO_SASS_RUN"
revision=d6dbb708a17232048d2476b2d3917b0732c4cb13
mkdir "$V" "$R"
python3 -B tools/adapter_patch.py "$VOX_GIT"
git -C "$VOX_GIT" archive "$revision" vox bench cuda scripts manifests LICENSE | tar -x -C "$V"
printf '%s\n' "$revision" >"$V/.revision"
(cd "$V"; git apply --no-index --check "$SASS_PROJECT/integration/voxtral.patch"; git apply --no-index "$SASS_PROJECT/integration/voxtral.patch")
```

The following installation commands require authorized access to the named public dependencies or equivalent local mirrors. They only install into the new extraction. Do **not** weaken the pinned constraints if dependencies cannot be resolved. FlashAttention is pinned to the 2.8.4 source commit below because the older 2.8.3 build scripts specify C++17, whereas this revision chooses C++20 for torch ≥2.13. The newer paged API performs an eager length sanity check but skips that host check **during capture**; capacity is also proven for every clock residue by `tests/test_layout.py`.

```bash
(cd "$V"; bash scripts/setup.sh)
export PY="$V/.venv/bin/python"
uv pip install --python "$PY" -c "$V/manifests/linux.lock" -c "$V/.build/base.txt" \
    wheel ninja einops psutil 'flashinfer-python[cu13]==0.7.8'
uv pip install --python "$PY" --no-build-isolation --no-deps "$SASS_PROJECT"
git clone --filter=blob:none --no-checkout https://github.com/Dao-AILab/flash-attention.git "$WORK/flash-attention"
git -C "$WORK/flash-attention" checkout --detach 928cdea0aaa96ea99a366109cc64d4207a69b84d
git -C "$WORK/flash-attention" submodule update --init csrc/cutlass
FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS=120 MAX_JOBS=2 NVCC_THREADS=1 \
    uv pip install --python "$PY" --no-deps --no-build-isolation "$WORK/flash-attention"
git clone --filter=blob:none --no-checkout https://github.com/kacper-daftcode/cubit.git "$CUBIT_ROOT"
git -C "$CUBIT_ROOT" checkout --detach 7fa5791cd3cb21692bc11bd4760c665c2ec3e371
(cd "$CUBIT_ROOT"; cargo build --release --locked)
"$V/scripts/dist-python.sh" -c 'from audio_sass.evidence import pinned_vox; pinned_vox(); import torch,flash_attn,flashinfer; print(torch.__version__, flash_attn.__version__, flashinfer.__version__)'
```

The pure PyTorch fallback needs none of the optional toolchains. On an authorized BF16 Linux CUDA host it can be checked separately with `audio-sass-demo --device cuda --backend exact`. For the portable fused C++ code alone, build into a **separate fresh directory** and invoke `python -m audio_sass.build cuda --out "$AUDIO_SASS_BUILD"` then `audio-sass-demo --device cuda --backend cuda`. It targets the installed device, SM80+, rather than promising a cross-architecture cubin.

Version strings alone are not sufficient. Before dispatch the package now verifies four pinned Flash frontend source digests and their import origins. The C++/CUDA build provenance and runtime evidence are separate. The native preflight tests CUDA 13 driver support before loading a Cubit SASS image. Use the exact pinned NVIDIA stack and a new dev6 evidence directory. Do not ignore any recording warnings.

### Tested restricted FlashAttention control

Instead of the full FlashAttention checkout/build above, [the measured control](../scripts/flash-kv.sh) builds the pinned specialization used in this comparison. Use `PY="$V/.venv/bin/python" WORK="$WORK" bash scripts/flash-kv.sh` from the project root. This recipe requires `curl` or the two verified source archives beside the script, plus `nm`, `tar` and the build prerequisites above. The effective dispatch is **paged KV append only**. Other FlashAttention APIs are deliberately unavailable. The changed host dispatch prunes unsupported shapes; the two BF16/64 forward device compilation units and Python interfaces are upstream. Use a dedicated venv, not an installation that other models share.

The [native diagnostics](native-recipes.md) use unfiltered initcheck to include the PyTorch input-producing operations. The original filtered check reported uninitialized input and was stopped. Both outcomes are retained. Use the project driver instead of the dev6 wheel’s internal convenience launcher for initcheck.

## 2. Profile, test and compare

Each line is a separate step: inspect the output before scaling up. `scripts/linux.sh` checks the patched extraction, role and 49 pinned source digests. It does not download a model, select any old held-out speakers or tune a text decoder. The unchanged upstream qualification uses its original calibration/debug fixtures. `references` builds and validates the original decoder and graph, exact and fused regression banks, including their Nsight node-level traces. Inspect profile warnings and the baseline before proceeding. Distinct trial directories are never reused.

```bash
cd "$SASS_PROJECT"
bash scripts/linux.sh references
bash scripts/linux.sh build
bash scripts/linux.sh native
bash scripts/linux.sh pilot
bash scripts/linux.sh development
bash scripts/linux.sh freeze
# Copy the exact digest printed by freeze, recorded separately at freeze time:
export AUDIO_SASS_FREEZE_SHA256=PASTE_PREVIOUSLY_RECORDED_64_HEX_DIGEST
bash scripts/linux.sh confirmation
bash scripts/linux.sh parity
bash scripts/linux.sh gate
```

- `build` runs `nvcc --cubin` and independently assembles `kernels/ring_sm120.sass` with the pinned Cubit table. It keeps NVIDIA listings, build hashes, a legality report, frozen listing and strict rebuild. Refused forms or hazard findings are blockers, not permission to relax the verifier.
- `native` runs memcheck, initcheck, synccheck and racecheck for CUDA unroll-1, CUDA unroll-2 and hand SASS, then a fresh CUPTI load/PC proof per image and opt-in CUDA graph isolation tests. PC sampling may be unavailable; preserve `machine.json` as `BLOCKED`. A static dump or symbol name is never enough. No profiler attaches to timed trials.
- `pilot` tries every listed implementation/layout in both graph and eager modes on eight real development ticks. **One-command benchmark after prerequisites:** `bash scripts/linux.sh pilot`. `development` requires that short screen on the same machine and uses 12 paired 480-tick blocks. Every arm owns separate per-layer buffers. The post-RoPE tape comes from cyclic debug PCM through the original fused state, not a feedback loop of candidate predictions. `freeze` binds the choices; `confirmation` repeats the identical operation fixture with only those settings, not a claim of held-out speech. See [protocol](protocol.md).
- If only some libraries/builds are available, a diagnostic subset is `"$V/scripts/dist-python.sh" -m audio_sass.benchmark --device cuda --source vox-debug --backends sdpa cuda --out "$R/partial"`. It explicitly names the missing controls and cannot qualify. Record calibration failures rather than silently substituting another backend. To inspect a failed pilot use `"$V/scripts/dist-python.sh" -m audio_sass.benchmark --out "$R/pilot" --audit`; incomplete status returns nonzero.
- `parity` tests all seven audio variants (including exact/fused) for isolation, cancellation, reset and stock IDs. For each candidate it checks 480 real debug continuations for complete finite BF16 equality, stable storage and one instantiated graph, then uses the existing `bench.check_audio_graph` trace contract for a fresh 352+2 sequence. A failed parity run stays failed even if operator tolerances were met. `gate` binds the eligibility evidence, rejecting missing or mixed builds, traces, collection warnings, failed numerical gates and absent controls. If an eager-only configuration wins the development screen, the single-graph live path is ineligible rather than substituting a slower graph.

Individual commands for focused diagnosis (use new directories, not evidence slots already occupied):

```bash
"$V/scripts/dist-python.sh" "$SASS_PROJECT/tools/run_sanitizer.py" --op sass --out "$R/sass-sanitizer-diagnostic"
"$V/scripts/dist-python.sh" -m audio_sass.machine --op sass --out "$R/sass-pc-diagnostic"
"$V/scripts/dist-python.sh" -m audio_sass.vox_check --audio audio-sass:cuda:unroll1 --out "$R/cuda-bit-check"
"$V/scripts/dist-python.sh" -m bench.live_replay --audio audio-sass:sdpa:bias --decoder full \
    --frontend processor --delay-ms 480 --burst 200 --out "$R/debug-burst.json"
```

## 3. Only with new, separately approved speech

**Do not execute these lines on the existing held-outs.** No speech files are bundled. Before opening a new manifest the runner verifies the frozen package, board, complete five-way confirmation, original graph/decoder proofs, new strict parity, isolation, sanitizers, PC samples and traces. Only explicitly authorized, independent, non-personal, non-protected sessions are eligible. See [manifest and timing contract](protocol.md). The 900-second study alone takes at least **7 hours per recording** (7 arms × 4 real-time visits), excluding setup. Never start it without authorization for the hardware, time and input data. First run and inspect the smaller short-session study.

```bash
export NEW_SHORT=/absolute/approved-new-data/short/manifest.json
export NEW_SOAK=/absolute/approved-new-data/soak/manifest.json
"$V/scripts/dist-python.sh" -m audio_sass.live --root "$R" --frozen "$R/frozen.json" \
    --stage short --authorized-new-sessions --manifest "$NEW_SHORT" --out "$R/short"
"$V/scripts/dist-python.sh" -m audio_sass.live --audit --out "$R/short"
# Only after the short check and separate authorization for the full duration:
"$V/scripts/dist-python.sh" -m audio_sass.live --root "$R" --frozen "$R/frozen.json" \
    --stage soak --short "$R/short" --authorized-new-sessions --manifest "$NEW_SOAK" --out "$R/soak"
"$V/scripts/dist-python.sh" -m audio_sass.live --audit --out "$R/soak"
"$V/scripts/dist-python.sh" -m audio_sass.report --root "$R"
```

The final command reconstructs `$R/target-report.json` from the frozen choices, raw records and proof hashes. Report a loss, missing comparator, absence of intervals or ineligible hardware as such. Nothing in this flow changes the installed production default or uploads results.
