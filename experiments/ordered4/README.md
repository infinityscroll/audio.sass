# Ordered4: fast four-row attention that preserves the tested encoder states

**The first-step failure went from [4,213 of 5,120 hidden components](../../results/tile4/proof/voice/first-bit-check.json) to zero.** The new CUDA C++/inline PTX program also matched both convolution tails, the hidden and adapter outputs, and every retained key and value in all 32 layers on every checked step. In a separate client test, p95 time from the enabling packet becoming ready to a committed-text callback fell from **10.96 to 9.04 ms**. The cost of fixing the arithmetic was **71.58 µs per saturated attention tick** versus the faster, nonmatching Tile4 on this same visit.

One [RTX PRO 6000 Blackwell Server Edition](../../results/ordered4/host.json), 28 Dec 2026 UTC. Batch one, Voxtral Mini 4B Realtime 2602, BF16 with FP32 reductions, 480 ms delay. **Development results, not GeForce RTX 5090 validation.** Two public debug clips, not a WER corpus. No new text decoder, handwritten SASS, default backend change or production claim.

[Install](#try-it) · [Arithmetic](#why-the-order-matters) · [Strict checks](#what-passed) · [Attention](#attention-only) · [Client](#what-the-client-gained) · [Trace](#what-actually-ran) · [Raw index](../../results/ordered4/manifest.json)

## Try it

From this checkout, CPU Python 3.12 with PyTorch and NumPy (CI: 2.9.1+cpu and 2.2.6):

```bash
bash scripts/ordered4.sh --verify
```

This tests masks, reductions, provenance, malformed observations and negative controls. It then verifies the immutable index, binary/source bindings and pilot rejections, and recomputes the three summaries from the raw clocks, including 10,000 paired resamples. It does **not** rerun CUDA or infer bit equality from a transcript.

### Install and replay on the measured hardware class

The optional `audio-sass-ordered4==0.1.0.dev1` wheel includes Python and `ordered.cu`, **not** a cubin, recording, model, decoder or external attention library. It builds alongside `audio-sass==1.0.0.dev6`. The latter remains independently installable; neither older experimental Tile4 nor Ordered4 is in that base wheel. The demo needs neither FlashAttention nor Cubit.

Use a trusted Linux x86-64 host with one visible PRO 6000 **Server Edition**, `pytorch/pytorch:2.15.0-cuda13.2-cudnn9-devel`, Python 3.12.3, Torch `2.15.0+cu132`, CUDA toolkit 13.2.86, cuDNN 9, C++20, Git, `uv`, Bash, Nsight Systems 2025.6.3.541 and `nvidia-smi`. The actual driver was 620.70.10. The study also needs CUPTI headers/library, Compute Sanitizer, `curl`, `nm` and `ninja`. Keep at least 24 GiB of GPU memory available for this single-process experiment. The client deliberately refuses a different GPU class, Torch version or compiled image. If you need a different platform, choose the [portable reference](../../README.md#install-and-try-it) explicitly or requalify a separate build.

Use an existing local Git clone of [Voxtral](https://github.com/infinityscroll/voxtral-megakernel/tree/d6dbb708a17232048d2476b2d3917b0732c4cb13) containing the pinned commit. The scripts create a fresh archive, apply [the adapter patch](../../integration/voxtral.patch) and check [49 files](../../src/audio_sass/voxtral.lock.json). They do not provision a GPU, edit either checkout, or fetch the assets. In `VOX_DATA/model/` supply the four config JSONs, `tekken.json` and `model.safetensors` from [this model revision](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/tree/8160ae27f7475eb76809dc4ac296817a05fc60e8). The required FLACs under `VOX_DATA/audio/` are `174-84280-0009.flac` and `1673-143396-0006.flac` from LibriSpeech dev-clean. See [input hashes](../../results/ordered4/prove.json) and the pinned [asset validator](https://github.com/infinityscroll/voxtral-megakernel/blob/d6dbb708a17232048d2476b2d3917b0732c4cb13/vox/assets.py). Only use inputs you are authorized to use.

```bash
export VOX_GIT=/absolute/path/to/voxtral-megakernel
bash scripts/ordered4.sh --prepare-only  # offline; no device or package installation

export VOX_ROLE=development VOX_BASE_PYTHON=/absolute/path/to/python3.12
export VOX_DATA=/absolute/path/to/verified-cache
# Optional: export AUDIO_SASS_WHEELS=/absolute/path/to/both-measured-wheels
bash scripts/ordered4.sh --demo        # fresh venv, build, doctor, parity, visible words
# Or independently, in a new workspace, including controls and raw clocks:
bash scripts/ordered4.sh --study
```

`--demo` and `--study` can install pinned Python dependencies. `--study` also builds the restricted FlashAttention control from the pinned archives. For `AUDIO_SASS_WHEELS`, supply both named wheels below; their file hashes are checked **before** installation. Otherwise core and companion are built in scratch space. Builds with changed packaging metadata can differ in wheel hash; check the source payload, actual environment, loaded plan and resulting cubin, not just version strings. The tested wheel hashes were:

```text
304ab530dd51e0a9b6cb8462d91ce5fe209b9b66e3b28f6e013c7e46e2cf8154  audio_sass-1.0.0.dev6-py3-none-any.whl
db1a1c6b4e45ca6e1dea983a3a68bdfd8a4d1e96b5d274749d5f31e059629b81  audio_sass_ordered4-0.1.0.dev1-py3-none-any.whl
```

To build just the companion, use an active clean Python 3.12 venv with `setuptools==84.2.1`, `wheel==0.48.0`, `packaging==26.4` and `uv` on PATH: `python -B experiments/ordered4/addon.py --out /absolute/fresh/wheels`. This reuses only the two launch helpers from [Tile4](../tile4/bench.py); it does not install a top-level `experiments` package. [bind_install.py](bind_install.py) verifies the archive RECORD, all six expected sources and their installed copies. Both source wheels rebuild locally. The core code digest is `ddcb70c5cdca828746f363f903079a15f4ec3cf5c9fd97a64c42a695fedbc66d`.

**What was run:** the individual device stages, clean companion installation outside the checkout, local rebuild, full installed replay, client reopen and the measurements below. The Linux [combined wrapper](../../scripts/ordered4.sh), additional installed-member check and visible display helper were assembled afterward. Its CPU verification, installed-source comparison and pinned-export modes were tested separately; the entire new wrapper has not had another GPU run. The [installed demo](../../results/ordered4/installed/demo.json) reached the first complete 3.1 s debug burst in **13.14 s** from imports, including 12.60 s to resident. This is a fresh process on a prepared machine, not dependency installation, model download or an extrapolation of warm latency. PyTorch peak allocated was 16,972,614,656 bytes for that process.

### Use it from Python

Use the `O4_ROOT` and `VOX_DATA` printed by the script. Keep the same environment when reopening it:

```bash
export VOX_ROLE=development VOX_LIVE=1 VOX_PHASES=0 VOX_FILE_POLICY=3 VOX_FACTOR=3
V="$O4_ROOT/vox"
bash "$V/scripts/dist-python.sh" -m vox.doctor --role development --build-only
bash "$V/scripts/dist-python.sh" experiments/ordered4/show_words.py "$O4_ROOT"
```

Run your own program via the same `dist-python.sh`. For example, replay the public clip, feeding 20 ms chunks without sleeping:

```python
from pathlib import Path
import os
import audio_sass_ordered4
from vox.assets import cases
from vox.runtime import pcm

engine = audio_sass_ordered4.load(Path(os.environ["O4_ROOT"]) / "native")
_, path = next(cases("debug"))
x = pcm(path)

def callback(event):
    if event.kind == "commit":
        print(event.text, end="", flush=True)

with engine.create_streaming_session(on_text=callback) as session:
    for start in range(0, len(x), 320):
        session.accept_audio(x[start:start + 320], 16000)
        session.decode()
        if session.stop_reason:
            break
    result = session.finish()
print("\n", result.stop_reason, engine.diagnostics()["kind"])
```

One resident owner, one CUDA stream and one active session. Always close before reopening. `reset()` resets the logical stream; it is not secure erasure or multi-tenant isolation. Do not share or mutate the private graph. The input is finite mono float32 PCM at 16 kHz. Prefix and drain are separate. The direct cooperative decoder, feature handling and model delay remain those of the pinned client. `load()` checks the loaded plan but does **not** replace the full doctor, library checks and installed [state replay](replay.py). Run those before serving any local build. The low-level driver assumes trusted, locally built inputs.

## Why the order matters

The fast external control is **not** the model's numerical oracle. [Tile4](../tile4/) combined independently normalized partial answers. That is a reasonable softmax algorithm, but it changes when BF16 rounding occurs and which FP32 partial sums meet. Matching all 49 output IDs on one clip had hidden a real encoder-state error.

We inspected the [actual masked PyTorch path](https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h), the SM120 CUDA ELF embedded in `libtorch_cuda.so` and the [traced dispatch](../../results/ordered4/native/reference.json) of representative synthetic widths 160, 164, 752 and 753. The `sm80` suffix is the CUTLASS template in the symbol, **not** the architecture of the extracted image. This path used `HMMA.1688.F32.BF16`. The synthetic trace is not a trace of every call of the model.

The [new code](ordered.cu) keeps a 1,024-slot ring with absolute RoPE positions, not a full chronological copy. Let `n` be rows already encoded and `m=min(n,749)`. Each head processes `m+4` columns starting at `n-m`. Query `t` uses `0 <= m+t-column <= 749`. At saturation these are exactly columns `t` through `t+749` in 753 columns.

1. `score8` shares K among four queries. Four warps in each block cover 64 chronological keys. Each new K/V row has one writer. Readers get new input directly, never via another CTA in the same launch. The 384 KiB score buffer is shared across layers on one stream.
2. `value8` stages V slices and computes the running maxima, scales and probabilities. It preserves two 32-key contributions to the FP32 denominator in order. Unnormalized probabilities round to BF16 at the reference point; the rescaled value accumulator enters the next MMA directly. A rounded reciprocal, multiply and final BF16 cast finish the output. The device cursor advances once after all layers.
3. The alternative k16 programs `v2` and `v3` each changed **96** BF16 outputs in the synthetic boundary screen. Neither entered the timing pilot. The selected k8 version had zero mismatches over 44 cases, then the two-layer 480-step synthetic chain. [Pilot including rejections](../../results/ordered4/pilot.json) · [predeclared rules](protocol.md).

## What passed

| Check | Result |
|---|---|
| Original failure at row 160 | [New prefix and first continuation](../../results/ordered4/quick.json): zero mismatches, unchanged strict comparator |
| Independent eager HF SDPA with its own cache | [480 continuations](../../results/ordered4/prove.json), 156 → 2,076 rows, 149 fill and two physical wraps. Finite BF16 bit equality at **every** step for hidden, adapter, both conv tails, K and V separately in every layer. Stable disjoint storage and one graph executable. |
| Reset then 3.1 s speech | Another 48 state checks, including 17 drain steps. Separate real-time replay of 155 packets: all 49 decisions, callbacks, text and stop matched eager. Six nonempty commits before EOF. Same [installed proof](../../results/ordered4/installed/proof.json), no concurrent reuse, same result on reset/reopen. |
| Operator-only Compact check | [All 480 ticks](../../results/ordered4/paired/plan.json): 251,658,240 output bytes and 82,800,803,840 retained KV bytes compared cumulatively. No differing bytes, nonfinite outputs or incorrect cursors. |

The strict model comparison used `frontend="processor"`. The timed client used the existing **cached CPU** frontend on both sides and checked identical PCM, actual IDs, callback payloads, final text and stop, not an additional state-by-state proof of those timed streams. No evaluation on protected recordings.

## Attention only

**Microseconds per 32-layer tick, p50 / p95 / p99, lower is better.** One CUDA Graph per arm, BF16 batch 1, 32 heads × 64 channels, four new rows each. Same post-RoPE operands from the real encoder across 12 balanced paired blocks × 480 ticks × six arms = **34,560** observations. CUDA events include recurring metadata, KV append, attention, output layout, workspaces and clock. They exclude immutable fixture copy, setup, projections, RoPE and the rest of the model. No pooling with earlier GPU visits.

| Arm | Fill (1,788 per arm) | Full window (3,972 per arm) |
|---|---:|---:|
| Ordered4 v1 | **175.872 / 294.144 / 307.008** | **306.976 / 309.664 / 312.960** |
| Compact chronological SDPA | 2,007.680 / 2,009.728 / 2,016.256 | 2,007.968 / 2,010.048 / 2,012.128 |
| FlashAttention 2 auto | 336.256 / 390.752 / 394.784 | 414.080 / 425.984 / 428.032 |
| FlashAttention 2 split1 | 315.680 / 450.816 / 454.944 | 506.112 / 510.336 / 512.256 |
| FlashAttention 2 split4 | 335.872 / 388.480 / 394.848 | 412.032 / 424.576 / 426.560 |
| Earlier Tile4 warp8, **fails strict states** | 133.216 / 227.328 / 233.728 | 235.392 / 237.824 / 239.616 |

Full-window p50 versus the fastest FA split: **25.50% less time** (paired 95% interval 25.48–25.54%), **1.342×**. Fill: 44.29% less (44.25–44.36%), 1.795×. This clears 20% **here**, not 2× or a desktop target. Full p50 was 6.54× as fast as the state-matching Compact but **30.41% slower** than the nonmatching Tile4. This is not a repeat of the [five-way study](../../docs/pro6000.md); FlashInfer, hand SASS, scalar CUDA and physical SDPA were not retimed here. The common 19 operator checkpoints allow a tolerance versus the independent FP32-then-BF16 oracle. They are not the strict encoder check.

[Plan and gates](../../results/ordered4/paired/plan.json) · [Raw times](../../results/ordered4/paired/ticks.jsonl) · [Summary and intervals](../../results/ordered4/paired/summary.json). The restricted [FA2 2.8.4 recipe](../../scripts/flash-kv.sh) is specific to this problem. The actual loaded extension changed SHA between builds; its two previously observed SM120 functions matched the [earlier instruction bytes](../../results/ordered4/native/flash-build.json). File equality is not claimed. The audit pins **this** build. For a new run record its own library digest; never change the archived digest to make a rebuild pass.

## What the client gained

Separate follow-up protocols recorded **after** the operator comparison; neither selects the kernel. The baseline was the pinned `fused` encoder with 149 fill graphs and one saturated graph, **not FlashAttention**. One model, one direct text decoder, one stream, identical 480 ms delay and frontend. Serial switches happen only between complete requests. Matching payloads are checked live; public files contain relative clocks and digests, not the audio or transcripts.

**[Burst protocol](burst.md)** · one warmup per arm then 12 paired 200-tick blocks on cyclic debug PCM. Steady includes all 149 fill decisions plus 51 full decisions; it excludes prefill and drain but includes nonprinting decisions. Mean starts after PCM acceptance, before window slicing, and ends after text delivery, before `on_tick`.

| Audio graph | Mean ms/tick | p50 / p95 / p99 ms | Mean full burst wall ms, incl. prefix + drain |
|---|---:|---:|---:|
| Fused | 9.367 | 9.447 / 9.917 / 9.963 | 2,073.45 |
| Compact | 9.793 | 9.778 / 9.926 / 9.986 | 2,158.97 |
| Ordered4 | **8.003** | 8.016 / 8.178 / 8.226 | **1,771.37** |

Mean service fell 14.57% (14.53–14.61%) against fused, faster in all 12 blocks. In this resident process, graph setup was 2,975 / 41 / 29 ms respectively, not a cold-start comparison. All arms co-resided: maximum sampled device usage about 17.63 GiB. Ordered4’s ring is 256 MiB vs Compact’s 192 MiB. [Setup](../../results/ordered4/burst/plan.json) · [Raw visits](../../results/ordered4/burst/raw.jsonl) · [Summary](../../results/ordered4/burst/summary.json).

**[Paced protocol](paced.md)** · the installed client, one 15.92 s clip, six paired blocks. Independent process releases 20 ms packets, no feedback. 48 nonempty, non-drain commits per visit, 288 per arm. All 209 decisions per visit, callbacks, stop and final text agreed with the warm reference. Zero dropped samples and zero scheduled-to-ID misses above 80 ms in 1,146 steady ticks per arm.

| Time in ms, p50 / p95 / p99 | Fused | Ordered4 | p95 reduction (95% interval) |
|---|---:|---:|---:|
| Enabling packet ready → commit callback | 10.106 / 10.955 / 11.146 | 8.531 / 9.041 / 9.293 | **17.48% (16.34–18.33%)** |
| Required sample due → commit callback | 18.249 / 19.155 / 19.593 | 16.717 / 17.462 / 17.753 | **8.84% (8.19–10.04%)** |
| Required sample due → host ID | 18.110 / 19.196 / 19.544 | 16.673 / 17.364 / 17.701 | 9.54% (8.62–10.38%) |

The first clock starts **after** the sender reads and hashes the enabling packet, just before enqueue. It includes IPC, queueing, processing and text handling through callback entry. The second also includes 7.5 ms packet alignment at steady decisions and sender jitter. Only the first point estimate clears 10%. Scheduled-to-ID p99 is **above** 15 ms. Neither clock starts at a spoken word’s end or includes the model’s lookahead. Mean nominal EOF to final return fell from 170.75 to 141.07 ms. [Raw visits](../../results/ordered4/paced/visits.jsonl) · [Summary](../../results/ordered4/paced/summary.json) · [Telemetry including setup](../../results/ordered4/telemetry/).

Quantiles are pooled nearest ranks. Reduction = `1 − candidate / control`; speedup = `control / candidate`. Intervals resample **whole paired blocks** 10,000 times (seed 20261227), reselecting the fastest FA split per draw for that metric. They describe repeated visits, **not** new speakers. Clocks were sampled, not locked. Short-client results do not establish corpus WER, 15-minute reliability, multi-stream capacity, shortest delay, or an overall engine ranking.

## What actually ran

[Build](../../results/ordered4/native/build.json) · [CUDA resources](../../results/ordered4/native/compile.txt) · [Static instructions](../../results/ordered4/native/words.json) · [Profile](../../results/ordered4/profile.json) · [Nsight](../../results/ordered4/native/trace.json) · [Direct CUPTI](../../results/ordered4/native/counter.json)

* Timed cubin SHA-256 `cf0a33aabd8154d2d12e7c672cc33bb9da7089da840a9459d45991efa0a8d2a7`, rebuilt identically from the separately installed wheel. `score8`: 384 blocks × 128 threads, 46 registers, 9,216 B static shared; `value8`: 128 × 384, 35 registers, 31,488 B. No spills. These are two kernels **per layer**, not one launch.
* Nsight reported a driver compatibility warning and possible missing CUDA/NVTX events. Its two tagged full-window replays each showed one 2,048 B staging copy and **801 encoder/projector kernel nodes**, including 32 ordered pairs. Independently, [direct CUPTI](counter.cpp) on the **installed** graph returned the same counts, no dropped or uncorrelated kernel records, and [rejected an extra kernel](counter.py). The text decoder is outside this counted region. Raw profiler files stay out of Git.
* Unfiltered standalone [memcheck](../../results/ordered4/native/memcheck.txt), [initcheck](../../results/ordered4/native/initcheck.txt), [synccheck](../../results/ordered4/native/synccheck.txt) and [racecheck](../../results/ordered4/native/racecheck.txt) each passed [22 cases](safe.cpp), including untouched slots. These are not whole-model sanitizer passes.

The [local driver](../../scripts/ordered4.sh) includes the exact commands for fresh operator, resident, paced, sanitizer and trace runs. The separately recorded PyTorch reference is a **synthetic dispatch probe**. To repeat it, use the fresh study workspace, after exporting the same `VOX_*` settings as above, from the checkout root:

```bash
P="$O4_ROOT/vox/.venv/bin/python"
export PYTHONPATH="$PWD:$O4_ROOT/vox:$O4_ROOT/vox/.build/current"
X=$(mktemp -d); cd "$X"
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o oracle \
  "$P" -BP -m experiments.ordered4.reference probe --out probe.json
nsys export --type sqlite --output oracle.sqlite oracle.nsys-rep
lib=$("$P" -BP -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent/"lib/libtorch_cuda.so")')
cuobjdump -xelf '.sm_120.' "$lib" > extract.log
elf=$(grep -al 'fmha_cutlassF_bf16_aligned_64x64_rf_sm80' ./*.sm_120.cubin)
"$P" -BP -m experiments.ordered4.reference audit --probe probe.json --database oracle.sqlite \
  --report oracle.nsys-rep --library "$lib" --cubin "$elf" --out dispatch.json
```

The pinned Torch library SHA-256 is `0d3cd4831095b64c764889ac93d502e1307358a4d431e27b9db305332e466f3d`. The reference text SHA-256 is `6791a4139c1c6c13d415b35118d5bfa9b9b2acf77e3946b560e5991eaa3d77fe`. If more than one ELF matches, identify the exact traced symbol before proceeding. Do not upload model caches, recordings, shared objects, local absolute paths or raw profiler databases.

Audio: [LibriSpeech](https://www.openslr.org/12/), Vassil Panayotov et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dev-clean clips decoded to mono float32 PCM, concatenated/repeated for development where indicated. Model and third-party libraries remain under their respective licenses.
