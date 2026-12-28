# Tile4: sharing the KV tile across four queries

**238.976 µs vs 423.808 µs per 32-layer tick** on one RTX PRO 6000 Blackwell Server Edition. At full context, the eight-warp build took **43.61% less time** [43.40%, 43.80%] than the fastest tested FlashAttention 2 split, or **1.77×** the speed. It also took less than half the time of the original direct SASS kernel. This is a new, exploratory **attention** benchmark, not a faster transcription claim. The new kernel did **not** pass strict encoder bit equality.

[CUDA + inline PTX](tile4.cu) · [raw ticks](../../results/tile4/paired/ticks.jsonl) · [settings and checks](../../results/tile4/paired/plan.json) · [recomputed intervals](../../results/tile4/paired/summary.json) · [Nsight and disassembly](../../results/tile4/proof/trace.json)

## What reading the other kernel changed

I extracted `flash_attn_2_cuda` from the exact [restricted build](../../docs/pro6000.md#what-actually-ran) that won the earlier benchmark, not from a similar checkout. The extension hash was `2e626fc7e74ca02d09a406f6a335dc376049eae713b02d67398559a14e1191a9`. NVIDIA `cuobjdump` 13.2.86 decoded the embedded SM120 objects. The [reader](native_trace.py) recovers each 128-bit instruction from the listing and compares it to the corresponding ELF text section. It does not interpret the x86 host `.text` as GPU code. No FlashAttention binary is distributed here.

The original [hand program](../../src/audio_sass/kernels/ring_sm120.sass) assigns a block to one head and **one query**. It issues scalar FP32 arithmetic and warp shuffles. Four blocks can ask for the same history. That is redundant logical work, not proof of four DRAM transactions. Retuning its stalls helped, but did not beat FlashAttention [at saturation](../../docs/pro6000.md#separate-scheduling-probe).

The measured [FlashAttention dispatch](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/csrc/flash_attn/src/flash_fwd_launch_template.h#L103-L161) uses asynchronous global-to-shared staging (`LDGSTS`), shared matrix loads (`LDSM`), BF16 tensor products with FP32 accumulation (`HMMA.16816.F32.BF16`), then a split reduction. This suggested changing how the problem is divided, rather than copying instructions. A separate Nsight capture of the installed image confirmed the actual auto-split symbols and grids below. The trace was **not** used for timings.

| Full-window kernel | Grid | Threads / CTA | Registers / thread | Shared bytes / CTA¹ | Static 128-bit words |
|---|---:|---:|---:|---:|---:|
| FlashAttention local append, 64×256 tile | 1×4×32 | 128 | 255 | 73,728 | 10,400 |
| FlashAttention combine | 16 | 128 | 64 | 144 | 1,560 |
| Tile4 part, 8 warps | 192 | 256 | 58 | 41,728 | 504 |
| Tile4 finish, 8 warps | 128 | 64 | 36 | 0 | 168 |
| Tile4 part, 4 warps | 384 | 128 | 62 | 20,864 | 512 |
| Tile4 finish, 4 warps | 128 | 64 | 40 | 0 | 240 |

¹ Static + dynamic shared memory as reported in the trace. `cuobjdump` also reports a reserved 1,024 bytes for the Tile4 part kernel. Static instruction counts include different unrolling and paths; they are **not** executed instruction counts, a speedup model or a causal attribution. In particular the FlashAttention kernel contains 768 static HMMA sites and `part8` has 8. Only a small portion of some code paths may execute for four rows.

### The implementation

1. Partition 753 logical positions by age. A warp stages 16 keys and values locally for **all four** query rows. It uses the incoming K/V directly for the newest four rows, with one writer per vector. The rest comes from a 1,024-slot power-of-two ring. A query `i` takes ages `3-i … 752-i`, clipped to real history. No uninitialized row can contribute.
2. `K × Qᵀ` produces four relevant columns. The 16×8 instruction repeats them into four spare columns. Mask first, form FP32 maxima, base-2 exponentials and mass, then round the probability operand to BF16. A transposed load feeds `Vᵀ × P` with FP32 accumulation. Warp summaries combine under one CTA barrier.
3. Four or eight warps cover 64 or 128 keys per CTA. A second kernel merges twelve or six FP32 summaries with a common maximum. The reusable workspace costs 405,504 or 202,752 bytes respectively. A layer therefore uses **two** device kernels, not one. The clock advances once per tick, after the layer loop. No host length read or repeated capture. Absolute RoPE precedes this operation.

The benefit includes replacing recurring page/length work and specializing the algorithm. It does not isolate an instruction-level effect. In the one-layer graph trace, FA auto had **11 GPU kernel nodes** (including framework metadata), Tile4 had **3** (part, finish, cursor). The single cursor and metadata preparation are shared across layers in the actual 32-layer benchmark. Do not multiply the one-layer node counts by 32.

## Matched operator timings

28 Dec 2026 UTC. [Timing host](../../results/tile4/host.json): one RTX PRO 6000 Blackwell Server Edition, driver 620.70.10, PyTorch 2.15.0+cu132, Linux, CUDA 13.2.86. Separate hardware visit from [the five-backend study](../../docs/pro6000.md); do not pool. Same original FlashAttention 2.8.4 KV-only binary and both original native controls. Same frozen `033005ce…` post-RoPE input digest, from the same two public development recordings through Voxtral Mini 4B Realtime 2602 BF16 at 480 ms delay. No FlashInfer, SDPA or compact timing in this new trial. It does not replace the first preregistered study.

All measurements below are **microseconds per tick across 32 layers**, batch one, four new rows per layer, 32 heads, dimension 64. Lower is better. One captured graph per arm. CUDA events cover the metadata, KV update, attention, intermediate storage, output layout, merge and cursor. Excludes fixture copy, projections, RoPE, decoder and delivery. Twelve paired 480-tick blocks in counterbalanced order, seven arms, **40,320 total observations**. Per arm: 1,788 fill observations and 3,972 full-window observations. [Clock samples](../../results/tile4/telemetry.csv) include setup. Peak PyTorch reserved in the shared harness was 9.28 GiB, not stand-alone serving memory.

| Arm | Fill p50 | Full p50 | Full p95 | Full p99 | All p50 |
|---|---:|---:|---:|---:|---:|
| FlashAttention auto | 357.760 | 423.808 | 439.296 | 443.392 | 415.232 |
| FlashAttention split1 | 313.728 | 514.944 | 534.048 | 536.960 | 508.864 |
| FlashAttention split4 | 343.552 | 423.936 | 439.712 | 442.432 | 415.232 |
| Direct CUDA unroll2 | 267.904 | 490.976 | 501.952 | 504.480 | 489.088 |
| Original hand SASS | 280.576 | 489.120 | 500.384 | 503.424 | 487.072 |
| Tile4, four warps | 141.792 | 245.088 | 251.264 | 252.512 | 243.232 |
| Tile4, eight warps | **140.768** | **238.976** | **245.216** | **246.784** | **237.472** |

Full window: four warps saved 42.17% [41.93, 42.37], eight saved 43.61% [43.40, 43.80]. Fill: eight warps saved 55.13% against split1 (2.23×). All ticks: 42.81% against the lowest FA median (1.75×). These are nearest-rank pooled medians. Reduction is `1 − candidate/control`. The 10,000 paired resamples draw whole blocks, seed 20261227, reselecting the best FA split at each draw. They reflect repetitions of this fixture, not different recordings or boards. Both candidates are reported; there is no independent confirmation of selecting the better of two.

## Correctness and limitations

- [Preflight](../../results/tile4/smoke.json): both shapes checked at 11 absolute cursors, through wrap and position 524,284. Both passed the original operator tolerances (`atol=0.016`, `rtol=0.02`) and exact retained KV checks. The [plan](../../results/tile4/paired/plan.json) records 19 checkpoints per 480-tick tape for every arm. At these checkpoints the largest absolute output error observed for either new shape was 0.015625 versus the independent FP32 oracle rounded to BF16. This is not bit equality.
- The [first load](../../results/tile4/initial-failures.json) failed before launch with driver status 201. Materializing the primary context before loading fixed it. Three initial sanitizer commands rejected a CLI filter before checking any code. A **separate probe on the exact timed cubin** `c3948b8f1b3d96bccf7b9505271bbae9a262a038e2ba241464e3ce1b27e90da9` then ran [a standalone driver harness](safe.cpp) with **no filters**. The driver checks uniform means analytically and compares the entire KV allocation, including untouched slots. All 22 cases passed [memcheck](../../results/tile4/proof/memcheck.txt), [initcheck](../../results/tile4/proof/initcheck.txt), [synccheck](../../results/tile4/proof/synccheck.txt) and [racecheck](../../results/tile4/proof/racecheck.txt).
- On that separate probe visit, a warmed [eight-warp encoder](live_demo.py) reused one graph after reset, with the same pinned full decoder and processor. It matched the eager client's [49 IDs, text and stop](../../results/tile4/proof/voice/) on one 3.1 s public debug recording. Six commits preceded EOF. **Strict hidden states failed** on the first continuation: 4,213/5,120 BF16 components differed, maximum absolute error 0.0625, relative L2 0.00539. The operator uses a different reduction tree and rounded probabilities. A transcript match does not prove model equivalence, and none of this is an end-to-end speed or WER result. Use the [compact path](../../README.md) to reproduce strict model-state parity on the tested fixture.

## Run it

Tile4 is experimental checkout code, deliberately separate from the `dev6` wheel's defaults. Run from the repository root. Read and audit native source first; never load an untrusted cubin.

```bash
# Read-only CPU reproduction with PyTorch and NumPy; no libraries or speech downloads.
PYTHONPATH=src:. python -B -m experiments.tile4.verify
python -BS -m unittest discover -s experiments/tile4 -p 'test_tile4_cpu.py'

# Linux x86-64, one SM120 GPU, pinned toolkit and PyTorch. No model needed for smoke.
python -m pip install --no-deps .
work=$(mktemp -d)
python -B -m experiments.tile4.bench build --build "$work/build"
python -B -m experiments.tile4.bench smoke --build "$work/build" --out "$work/smoke"
CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
c++ -O2 -std=c++17 -I"$CUDA_HOME/include" experiments/tile4/safe.cpp -lcuda -o "$work/check"
for t in memcheck initcheck synccheck racecheck; do
  compute-sanitizer --tool "$t" --error-exitcode 99 "$work/check" "$work/build/tile4.cubin" || exit 1
done
```

For the matched trial first follow the [Linux runbook](../../docs/linux.md) with the restricted FlashAttention build, patched `V`, verified development assets, and original CUDA, SASS and Voxtral builds. Keep `AUDIO_SASS_BUILD` pointing to the original controls, not the experimental build. Use the same explicit exports for smoke and measurement, and the same code and installed dependencies. The driver refuses a different input tape. `live_demo` is optional, does not require FlashAttention and is a diagnostic only. Keep the known strict failure.

```bash
export PYTHONPATH="$PWD:$V:$V/.build/current"
"$PY" -B -m experiments.tile4.bench smoke --build "$work/build" --out "$work/real-smoke"
"$PY" -Bu -m experiments.tile4.bench measure --source vox-debug --prior "$work/real-smoke" \
  --build "$work/build" --out "$work/new-run"
"$PY" -B -m experiments.tile4.bench audit --out "$work/new-run"
"$PY" -Bu -m experiments.tile4.live_demo --build "$work/build" --out "$work/debug"
```

The [trace stimulus](activity.py) and [correlation reader](native_trace.py) intentionally require the archived FA library hash. They verify a separate synthetic, one-layer full-window run, two replays per arm. A source rebuild need not have that digest; don't replace the proof identity. For a matching binary:

```bash
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=stop --output="$work/activity" \
  "$PY" -Bu -m experiments.tile4.activity "$work/build" "$work/activity.json"
nsys export --type=sqlite --output="$work/activity.sqlite" "$work/activity.nsys-rep"
FA=$("$PY" -c 'import torch,flash_attn_2_cuda as fa; print(fa.__file__)')
"$PY" -B -m experiments.tile4.native_trace --database "$work/activity.sqlite" \
  --report "$work/activity.nsys-rep" --flash "$FA" --tile "$work/build/tile4.cubin" \
  --out "$work/trace.json"
```

Source audio attribution: [LibriSpeech](https://www.openslr.org/12/) by Vassil Panayotov, 2014, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Development clips `174-84280-0009` and `1673-143396-0006` were repeated to form the operation fixture; the first was replayed as speech. No audio, checkpoint, private profile database or external binary is included.
