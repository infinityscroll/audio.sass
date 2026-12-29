# Ordered Next: 5.15 µs saved at full context, no gain over the whole replay

**Keep [Ordered4 v1](../ordered4/) for now.** Next reduced median full-window time from **307.072 to 301.920 µs** per 32-layer tick, **1.678% [1.271%, 1.719%]**. It won that metric in all 12 paired blocks. But it lost every fill block. Earlier work cost 1.538 ms per 480-tick replay on average, offsetting the 1.477 ms saved after saturation. The all-tick mean was essentially unchanged: **273.251 → 273.378 µs**. This is not a faster transcription result.

29 December 2026 UTC · one [NVIDIA RTX PRO 6000 Blackwell Server Edition](../../results/ordered_next/host.json) · batch 1 BF16 · Voxtral Mini 4B Realtime 2602 at 480 ms delay. CUDA 13.2.86, driver 620.70.10, PyTorch 2.15.0+cu132. [Frozen code](https://github.com/infinityscroll/audio.sass/commit/feb53012ec6790d445bc46cfa18e1d88e38b6255) · [protocol](README.md#development-protocol-next-versus-v1) · [raw events](../../results/ordered_next/ticks.jsonl) · [all percentiles and intervals](../../results/ordered_next/summary.json). Not an RTX 5090 test, handwritten SASS comparison, or change to either wheel.

## Paired operator measurements

CUDA-event µs per replay of a captured 32-layer tick, not per attention head or kernel. Includes metadata, append, attention, workspace, output layout and cursor. Excludes fixture delivery, reset, capture, RoPE, projections, remainder of the encoder, text generation and host callbacks. Every arm captured one graph. Same post-RoPE inputs, four new rows per layer per tick, chronological sliding window. Full-window medians vs v1 were the primary test.

| Graph | Fill p50 (µs) | Full p50 (µs) | Full p95 (µs) | Full p99 (µs) | All-tick mean (µs) |
|---|---:|---:|---:|---:|---:|
| FlashAttention 2 auto | 343.968 | 418.816 | 431.136 | 435.040 | 396.661 |
| FlashAttention 2 split1 | 317.248 | 509.952 | 520.224 | 522.912 | 449.867 |
| FlashAttention 2 split4 | 342.880 | 418.624 | 430.880 | 432.992 | 395.868 |
| Compact chronological SDPA | 2,075.616 | 2,081.696 | 2,093.888 | 2,104.256 | 2,078.952 |
| Ordered4 v1 | **178.144** | 307.072 | 312.992 | 314.048 | **273.251** |
| Ordered Next | 185.152 | **301.920** | **306.912** | **308.064** | 273.378 |

* Full, ticks 150–480: 3,972 observations per arm. Next saved **5.152 µs [3.904, 5.280]** against v1 and **27.878% [27.593%, 27.901%]** against the fastest tested FA2, split4. The latter is an operator comparison, **not** a strict model win over a qualified FA2 client. Against v1, p95 and p99 fell 1.94% and 1.91%.
* Fill, ticks 1–149: 1,788 observations per arm. Median time **increased 3.934% [3.435%, 5.374%]** vs v1. P95 and p99 rose 3.03% and 0.29%. The best FA2 median was split1; Next was 41.64% below it. The unrolled path also covers the last four fill ticks: these phases are defined by the attention window, not by the code branch.
* Overall, ticks 1–480: 5,760 observations per arm. Median fell 1.122% [1.111%, 1.350%] vs v1, yet **mean increased 0.046%**. The mean is descriptive, not evidence of a reliable loss. A median dominated by full windows is not total work. Do not splice the two schedules' separate measurements into a predicted hybrid win.

[Order and setup](../../results/ordered_next/plan.json): 12 matched blocks in two balanced six-arm Williams cycles, 34,560 positive events. Each arm occupies each position and follows each other arm equally often within each cycle. Percentiles use nearest rank; time reduction is `1 − Next / control`. Resample 12 whole blocks 10,000 times, reselecting the fastest FA2 mode for each metric in each draw. The intervals describe within-visit variation on a single repeated 480-tick debug tape; they are not independent session or speaker intervals. [FlashAttention 2.8.4](../../scripts/flash-kv.sh) was a restricted SM120 build. No new FlashInfer, handwritten, Tile4 or other application baselines were timed.

## What changed and what passed

[Static comparison](../../results/ordered_next/comparison.json) · [v1 build](../../results/ordered_next/build-v1.json) · [Next build](../../results/ordered_next/build-next.json). Only `value8` changed. The full consumer path for warp 0 used 485 instruction slots instead of 714, with 24 wide shared loads and 2 branches instead of 0 and 26. The complete function **grew** from 448 to 936 words and 35 to 52 registers per thread. This is CUDA with inline PTX, not hand-assembled machine code. There is no dynamic proof assigning the gain to any one instruction. The diagnostic v1 trace in the static comparison is from a different visit, not a timing control here.

1. [Analytical canary](../../results/ordered_next/canary.txt), 22 uniform cases, passed. Unfiltered [memcheck](../../results/ordered_next/memcheck.txt), [initcheck](../../results/ordered_next/initcheck.txt), [synccheck](../../results/ordered_next/synccheck.txt) and [racecheck](../../results/ordered_next/racecheck.txt) reported zero errors or hazards on that canary. `v1` selects the `score8`/`value8` ABI in `safe.cpp`; the supplied image was **Next**. The logs themselves do not attest to the binary; see [stage and build hashes](../../results/ordered_next/evidence.json). Not a whole-model sanitizer or a new CUPTI proof.
2. [Boundary tests](../../results/ordered_next/boundary.json): 44 dynamic-width SDPA cases and a 480-step two-layer chain. [Strict model test](../../results/ordered_next/proof.json): one graph across 480 cyclic continuations, including two wraps, then reset and 48 real-speech continuations including drain. At each step, finite BF16 hidden, adapter, convolution tails, all retained K and V matched the independent dynamic HF path bit for bit. One paced 3.10 s public debug clip matched eager: 49 decisions and six commits before EOF. The stricter proof is for Next; FA2 was not qualified this way.
3. Each arm passed 19 checkpoints against explicit FP32 attention rounded to BF16 **within tolerance**. For both ordered images, all 480 tick outputs and retained KV were separately identical to Compact, with correct cursors, before timing. The two ordered caches each held 256 MiB plus 384 KiB scratch. One-time setup including capture was 10.81 ms v1 and 15.54 ms Next in the setup order; not paired setup benchmarks. The separate proof with its reference peaked at 16,322,055,168 bytes of CUDA allocation.

## Recheck locally

From the repository root, with NumPy 2.2.6 and CPU PyTorch (CI uses 2.9.1):

```bash
PYTHONPATH=src:. OMP_NUM_THREADS=1 python -B -m experiments.ordered_next.verify
```

This checks the [immutable inventory](../../results/ordered_next/INDEX.sha256), binds code, images, gate coverage and control hashes, and repeats the paired analysis. It does not rerun inference or authenticate hardware. The [frozen protocol](README.md) checks the exact measured Voxtral host-library hashes. For a fresh build, use the separate [replication guide](replicate.md). Preparation and rejection tests ran on CPU with the original dependencies; the generated runner has not been exercised on a live GPU. The two debug clips come from [LibriSpeech dev-clean](https://www.openslr.org/12), Panayotov et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No recordings or weights are included.

The next useful test would retain v1's short-history work and switch to the new value schedule only for long windows, charging dispatch and rechecking every boundary. No such hybrid, independent WER, long paced speech, application improvement or desktop qualification is claimed here.
