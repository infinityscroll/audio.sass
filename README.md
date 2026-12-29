# audio.sass

**One reusable CUDA Graph for Voxtral Realtime’s streaming encoder.** [Ordered4](experiments/ordered4/) keeps four-query reuse but follows the reference’s BF16 arithmetic. It eliminated [Tile4’s 4,213 mismatched hidden values](results/tile4/proof/voice/first-bit-check.json) on the first continuation. It matched **every tested state** across 480 continuations, two cache wraps, a reset and a second 48-step speech run. The text decoder did not change.

**[29 Dec update: keep v1](experiments/ordered_next/RESULTS.md).** A new value schedule cut full-window median time by 1.68% vs v1 on an RTX PRO 6000 Server Edition, but cost more during fill and did not improve the 480-tick mean. The experiment is separate from the wheel and from the earlier results below.

On one **RTX PRO 6000 Blackwell Server Edition**, 28 Dec 2026 UTC, batch one BF16 at 480 ms delay:

| Development measurement | Control | Ordered4 | Time reduction |
|---|---:|---:|---:|
| [Full-window KV update + attention](results/ordered4/paired/summary.json), median across 32 layers | FlashAttention 2 split4 · 412.032 µs | 306.976 µs | **25.50%** |
| [Resident burst](results/ordered4/burst/summary.json), mean service per steady tick | Fused graph bank · 9.367 ms | 8.003 ms | **14.57%** |
| [Paced input](results/ordered4/paced/summary.json), p95 packet ready → committed text | Fused graph bank · 10.955 ms | 9.041 ms | **17.48%** |

The paced test used six pairs on **one** 15.92 s clip. Starting instead at the required sample’s nominal time includes packet alignment and sender jitter: p95 fell **8.84%**. Neither clock measures acoustic word-end delay. This is an opt-in CUDA C++/inline PTX experiment, not handwritten SASS, a one-kernel encoder, a WER study or a GeForce RTX 5090 result.

```bash
bash scripts/ordered4.sh --verify  # CPU-only receipt audit, no model or recording
```

[Install and run the optional Ordered4 client](experiments/ordered4/README.md#try-it) · [Evidence and limits](experiments/ordered4/) · [Raw measurements](results/ordered4/) · [Original five-way results](docs/pro6000.md) · [Operator API](docs/operator.md) · [Linux setup](docs/linux.md)

The base package remains independent. Its `compact` backend uses PyTorch SDPA with chronological keys and also passed the strict model checks. Use it to reproduce the original one-graph experiment without the SM120-specific companion.

## Earlier experiment: what changed after reading FlashAttention’s SASS?

[Tile4](experiments/tile4/) took **0.239 ms vs 0.424 ms** for the fastest tested FlashAttention split at full context (**43.61% lower, 1.77×**). The earlier scalar hand kernel lost. The new implementation uses CUDA C++ and inline PTX to stage K/V once for four queries, use BF16 Tensor Core products and combine FP32 partials in a second kernel. [Nsight graph nodes and verified instruction counts](results/tile4/proof/trace.json) · [40,320 raw timings](results/tile4/paired/ticks.jsonl).

This is a separate RTX PRO 6000 Blackwell Server Edition operation comparison on a real Voxtral input tape, not time to transcribe speech. Four sanitizer tools passed. On a single clip, Tile4 matched all 49 decisions but **failed strict hidden-state equality**. It is experimental checkout code, not enabled in the release wheel. For reference-state fidelity, use the compact path below.

## Install and try it

Use Python 3.11+ with PyTorch and NumPy already installed for your platform. From this checkout:

```bash
python -m pip install --no-deps .
OMP_NUM_THREADS=1 audio-sass-demo                    # CPU; no checkpoint
# Linux NVIDIA, BF16 capable:
audio-sass-check --backend compact --ticks 480
```

The [tested source wheel](https://github.com/infinityscroll/audio.sass/releases/tag/v1.0.0.dev6) is a development build. It ships no GPU binaries, external libraries, weights or audio. No compilation on import. A requested backend never silently becomes another one.

```python
import torch
from audio_sass import CapturedAttention

with torch.inference_mode():
    graph = CapturedAttention(backend="compact", layers=32)
    # Independent, already projected Q/K/V with absolute RoPE on Q and K.
    x = torch.randn(32, 3, 4, 32, 64, device="cuda", dtype=torch.bfloat16)
    y = graph.step(x)   # [32, 4, 32, 64]; owned, survives the next replay
    graph.reset()       # reset the cursor and erase history, no recapture
```

This standalone interface benchmarks layer-distinct projected inputs. In an encoder, each layer needs the output of the previous one. The [actual adapter](src/audio_sass/compact.py) wraps the projections, attention, residual, MLP and adapter in the graph. First prefill and the text decoder stay separate.

## See words during speech

Use [the pinned Linux stack](docs/linux.md) and a local checkout of [voxtral-megakernel](https://github.com/infinityscroll/voxtral-megakernel). This helper exports the exact tested revision into a new scratch directory. It leaves both source trees intact. The compact path needs **neither Cubit nor FlashAttention**.

```bash
export VOX_GIT=/absolute/path/to/voxtral-megakernel
bash scripts/compact-voxtral.sh --prepare-only   # offline, verifies 49 pinned source hashes

# On an authorized RTX PRO 6000 Blackwell Server Edition with verified public inputs:
export VOX_BASE_PYTHON=/absolute/path/to/python3.12
export VOX_DATA=/absolute/path/to/vox-cache      # model/ and the two debug FLACs in audio/
VOX_ROLE=development bash scripts/compact-voxtral.sh --run
```

The script runs the [state comparison](tools/compact_device.py) before the [paced demo](tools/compact_speech.py). It can install dependencies, but never rents a GPU or fetches a model or recording. The individual device programs were exercised on the PRO. The combined wrapper has a separate offline preparation check.

## Original frozen comparison: what did hand SASS buy?

One RTX PRO 6000 Blackwell Server Edition, 28 Dec 2026 UTC. **Median µs for KV update + attention across all 32 layers**, four new rows per layer, BF16, 480 ms model delay, on projected operands from the real encoder. Lower is better. Twelve paired blocks per setting, 149 fill and 331 full-window ticks per block. These are not times to transcribe a file or deliver a word.

| Frozen graph configuration | Fill | Full window |
|---|---:|---:|
| FlashAttention 2, auto splits | 347.296 | **422.752** |
| FlashInfer, 16-row pages | 481.152 | 481.056 |
| Handwritten SM120 | **266.336** | 486.432 |
| CUDA C++, unroll 2 | 275.776 | 489.600 |
| Physical-ring PyTorch SDPA | 1,915.104 | 1,919.936 |

SASS was 0.65% faster than CUDA C++ but 15.06% slower than FlashAttention at saturation. A [separate scheduling experiment](docs/native-recipes.md) narrowed the deficit to 4.66%. It did not win the full-window comparison. `compact` is a separate correctness diagnostic, **not timed in this table**. It gathers KV and is not a no-copy solution.

Recheck the results on CPU with PyTorch and NumPy. No external model, compiler or network is needed:

```bash
PYTHONPATH=src:. python -B tools/verify_gpu.py
```

For the [direct kernel build](QUICKSTART.md#build-the-specialized-operators), [five-way experiments](docs/protocol.md), [NVIDIA instruction evidence](docs/assembly.md), [strict failures and historical results](RESULTS.md), use the named routes. The optional kernels are research code; keep the chronological eager fallback for unsupported environments.
