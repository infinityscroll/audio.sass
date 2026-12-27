# audio.sass v1 · local research preview

Four-row PyTorch attention for the **Voxtral Mini 4B Realtime 2602 audio encoder**. Batch one, 32 layers × 32 heads × 64 dimensions, BF16 activations and FP32 reductions. This is an independent source package, not a replacement decoder.

**No RTX 5090 result or release winner yet.** The local CPU fallback matched a small random Hugging Face encoder for 352 continuations. The physical SDPA experiment did **not**: first strict BF16 failure at decision 150, before the first cyclic permutation. All five comparison paths are opt-in. The two handwritten texts now [assemble and round-trip all 378 words on CPU](docs/assembly.md). CUDA compilation, independent NVIDIA decoding, real Flash libraries, graph replay, executed code, speech/WER and endpoint timing still require an authorized Linux/NVIDIA run. The 20% median reduction, 2× stretch, 10% p95 callback reduction and one reusable graph are targets, not results.

A separate [fixed-width CPU diagnostic](docs/compact.md) now matches at all 352 continuations for three model seeds through two ring wraps. It gathers into a left-aligned 753-slot workspace. The extra traffic (376.5 MiB per 32-layer tick, counting logical reads and writes) is substantial. It is **not** a pass for the no-gather path, an eligible sixth arm or a CUDA Graph result.

- [Measured, simulated, failed and missing results](RESULTS.md)
- [Cache API, implementation details and validity limits](docs/operator.md)
- [Exact Linux build, profile, five-way comparison and paced replay commands](docs/linux.md)
- [Experiment design and interpretation](docs/protocol.md)
- [Opt-in adapter patch](integration/voxtral.patch) against `voxtral-megakernel` at `d6dbb708a17232048d2476b2d3917b0732c4cb13`

## Install and run without a model

The current local wheel is `dist/audio_sass-1.0.0.dev4-py3-none-any.whl`. Install that exact filename with `python -m pip install --no-index --no-deps dist/audio_sass-1.0.0.dev4-py3-none-any.whl` in an environment that already supplies the dependencies. The previous wheels are historical. Dev1 could admit mixed evidence; dev2 missed a teardown and cache guard; dev3 encoded but failed three static instruction-spacing checks. Start a fresh study with dev4; never reuse an earlier freeze or edit a failed receipt.

Use Python 3.11+ with PyTorch and NumPy. The base install imports neither FlashAttention nor FlashInfer and never starts a compiler. From this directory in a fresh environment:

```bash
python -m pip install .
OMP_NUM_THREADS=1 audio-sass-demo
OMP_NUM_THREADS=1 audio-sass-bench --out .runs/cpu
# Rebuild the summary from the raw samples; each new run needs a fresh directory.
audio-sass-bench --audit --out .runs/cpu
```

The demo uses all 32 layers. The benchmark defaults to a small **CPU physical-SDPA pilot only**. With all device prerequisites installed, `audio-sass-bench --device cuda --out .runs/gpu-pilot` attempts all five implementations; missing arms are reported, never replaced. This short synthetic pilot cannot select a winner.

```python
import torch
from audio_sass import AttentionCache

with torch.inference_mode():
    cache = AttentionCache(device="cpu")  # conservative eager chronological fallback
    qkv = torch.randn(32, 3, 4, 32, 64).bfloat16()  # stand-ins for post-RoPE operands
    outputs = cache.run(qkv)
    assert outputs[0].shape == (4, 32, 64)
    assert cache.positions.tolist() == [[4, 5, 6, 7]]
```

A real encoder uses `with cache.tick() as step` around the layer loop, not one cache per layer. `step(i,q,k,v)` mutates only layer `i`; context exit advances the shared device clock once. The native C++ and handwritten SM120 implementations use the same ABI. The low-level operator is `torch.ops.audio_sass.attend`.

## Reproduce offline CPU checks

```bash
# Base Python already has torch, numpy, setuptools, pip and wheel. Fresh venv,
# no index or dependency changes, from outside the checkout after installation.
PYTHON=python3 bash scripts/clean-install.sh "$(mktemp -d)/install"
bash scripts/cpu.sh
# Optional: also use pinned HF 5.27.1 and the local neighboring Git objects.
# This archives only into scratch and never patches or checks out the neighbor.
PYTHON=/path/to/pinned/python bash scripts/cpu.sh ../voxtral-megakernel
```

The optional final diagnostic intentionally reports the physical layout's strict failure; its process success is not a parity certificate. For a failing exit on drift use `python -B tools/hf_cpu.py --backend sdpa --strict` with the pinned source on `PYTHONPATH`. No weights or audio are required by these CPU checks. No publication, data download or provisioning is part of the checks.
