# audio.sass

Streaming attention for the **Voxtral Mini 4B Realtime 2602 audio encoder**. A PyTorch cache accepts four new query, key and value rows per layer. A reusable CUDA Graph can run all 32 attention updates with one submission. The specialized kernels fuse KV append and sliding-window attention **within a layer**. A graph replay is not a single GPU kernel, and this package is not a speech recognizer.

## Try it without a checkpoint

Use Python 3.11+ with a working PyTorch and NumPy installation. From this checkout:

```bash
python -m pip install --no-deps .
OMP_NUM_THREADS=1 audio-sass-demo
```

On Linux with a BF16 NVIDIA device, the graph path below needs neither a compiler nor an external attention library. It checks an advancing cursor, both KV planes, independent caches, wraparound, reset and numerical error versus a chronological FP32 reference.

```bash
audio-sass-check --backend sdpa --ticks 480
```

```python
import torch
from audio_sass import CapturedAttention

with torch.inference_mode():
    session = CapturedAttention(backend="sdpa")  # capture once per session
    for _ in range(3):
        # Substitute real per-layer Q/K/V after absolute-position RoPE.
        x = torch.randn(32, 3, 4, 32, 64, device="cuda", dtype=torch.bfloat16)
        y = session.step(x)                  # owned [32, 4, 32, 64]
    session.reset()                          # reuse the graph, discard the history
    session.input_buffer.copy_(x)
    borrowed = session.replay()              # output views expire on the next replay
```

The stacked interface is for independent, already-projected operands, such as an operation benchmark. **In a real encoder, the next layer's Q/K/V depend on the preceding layer.** Use `AttentionCache.tick()` around that layer loop or the opt-in adapter below. The cache owns the cursor and advances it exactly once per complete tick.

## Build the specialized operators

Keep one cache per session, on its owning CUDA stream. Native builds are explicit, never performed during import. Run each build in a new output directory. Use a trusted local build; never load a cubin supplied by an untrusted source.

```bash
export AUDIO_SASS_BUILD="$(mktemp -d)"
python -m audio_sass.build cuda --out "$AUDIO_SASS_BUILD"
audio-sass-check --backend cuda
audio-sass-check --backend cuda --variant unroll2
# Handwritten SM120 only: build the pinned Cubit checkout first (docs/linux.md).
python -m audio_sass.build sass --out "$AUDIO_SASS_BUILD" --cubit "$CUBIT_ROOT"
audio-sass-check --backend sass
```

Only the handwritten path needs Cubit and a CUDA 13+ driver. CUDA C++ builds for the installed device. Neither a successful assembly nor numerical operator tolerances establish model-level parity. No implicit backend changes.

## Use the layer interface

```python
from audio_sass import AttentionCache

with torch.inference_mode():
    cache = AttentionCache(device="cpu")  # eager chronological reference
    x = torch.randn(32, 3, 4, 32, 64).bfloat16()
    with cache.tick() as attend:
        for i, (q, k, v) in enumerate(x):
            z = attend(i, q, k, v)       # [4,32,64], immediately available to o_proj
    assert cache.positions.tolist() == [[4, 5, 6, 7]]
```

`reset(prefix)` accepts one pair of BF16 `[1,32,n,64]` tensors per layer, 1–749 initial rows. At saturation each of the four queries sees exactly 750 rows across 753 chronological positions. `torch.ops.audio_sass.attend` is the lower-level operator. [Cache ownership, shapes and numerical limits](docs/operator.md).

## Reproduce measurements

```bash
# Synthetic graph pilot, not a speed claim. Change the list only to name installed arms.
out=$(mktemp -d)/trial
audio-sass-bench --device cuda --backends sdpa cuda sass --ticks 480 --blocks 4 --out "$out"
audio-sass-bench --audit --out "$out"
```

[Results and failures](RESULTS.md) · [Five-backend protocol](docs/protocol.md) · [Linux recipes](docs/linux.md) · [Assembler checks](docs/assembly.md) · [Fixed-width diagnostic](docs/compact.md).

The **default eager reference** stays chronological. Physical SDPA changes BF16 bits on a reproducible CPU case; a fixed 753-column gather is offered separately as `CompactCache` or `CapturedAttention(backend="compact")`, not assumed exact for all shapes. Fast paths are opt-in. An RTX PRO 6000 result is never a GeForce RTX 5090 result. Operator time excludes feature extraction, the rest of the model and text delivery.

## Optional Voxtral adapter and tests

The [small adapter patch](integration/voxtral.patch) targets the recorded [Voxtral revision](https://github.com/infinityscroll/voxtral-megakernel/tree/d6dbb708a17232048d2476b2d3917b0732c4cb13). It does not modify the text decoder. Use a separate scratch extraction, not the active checkout. The last command below reads Git objects and runs the local reference checks without modifying that checkout.

```bash
bash scripts/cpu.sh
PYTHON=python3 bash scripts/clean-install.sh "$(mktemp -d)/install"
git clone https://github.com/infinityscroll/voxtral-megakernel.git ../voxtral-megakernel
# Extra dependency for the optional tiny random HF encoder: transformers 5.27.1
bash scripts/cpu.sh ../voxtral-megakernel
```

No weights or recordings are included. The optional `flash-attn` and `flashinfer` controls require the exact frontends in [the runbook](docs/linux.md). A failed or missing arm is not silently replaced. For public development only, not a release qualification for a different GPU or corpus.
