# Ordered Next: hide shared loads in the ordered k8 consumer

**Development trial only.** This is not the release image or a new default. The
[patch](ordered.patch) changes only `value8` in the compiled image. The measured
[Ordered4 source](../ordered4/ordered.cu), release checks and receipts are untouched.

[Results: full context improved, fill regressed](RESULTS.md) · [Raw records](../../results/ordered_next/) · [Replicate with trusted, locally rebuilt dependencies](replicate.md)

Offline check from the checkout root with CPU PyTorch and NumPy 2.2.6: `PYTHONPATH=src:. OMP_NUM_THREADS=1 python -B -m experiments.ordered_next.verify`. This rechecks the exact archived experiment, not a fresh run.

## Why this path

In the separate v1 Nsight encoder proof (two 801-kernel full-window replays),
64 `value8` intervals totaled 333,250 ns, median 5,120 ns. The 64 `score8` intervals
totaled 226,112 ns, median 3,488 ns. Thus `value8` accounts for 59.6% of the pair's
summed kernel durations. These are **profiled v1 intervals**, not benchmark samples,
client latency or a breakdown of hardware stalls. The [trace audit](../../results/ordered4/native/trace.json)
records the graph checks; optional `--trace` below reads just names and intervals
from the original local `model.sqlite`, which is not distributed.

After the second CTA barrier, only warp 0 carries the chronological value sum.
In v1 it branches through two physical halves per tile, then loops back before
loading the next V fragment. The hypothesis is that bringing those loads forward
and reducing shared-load instructions will shorten this serialized part.

* For 737–753 physical columns only, unroll all 12 tiles with the existing
  **k8** primitive. At 736 the final half is absent: 92 steps, not 96. Keep the
  guarded loop for all shorter widths. No new columns or future inputs.
* Pack a producer lane's four existing BF16 pairs in one `uint4`. XOR lane bit 3
  into bit 1 so the consumer's four stride-four vectors in each eight-lane group
  use distinct banks. The four pairs feed the same four k8 operations in order.
* XOR V row bit 2 with the eight-channel slice index on both `cp.async` and
  transposed `ldmatrix`. In a 32-bank, 4-byte-word, eight-lane `uint4` group
  model this reduces the maximum distinct copy words per bank from two to one.
  That is address analysis, **not** a measured bank-conflict counter.

The mask, running prefix maxima, `exp2f`, BF16 rounding point, FP32 rescale,
two ordered FP32 mass additions, MMA carry and final rounded reciprocal/multiply
are unchanged. No split sums or k16 substitution. Larger code, more registers,
still-serial MMA dependencies and the late scheduled denominator chain may offset
any savings. Global traffic, the 256 MiB ring and 384 KiB work buffer are unchanged.

## Reproduce without a GPU

From the checkout root, use Linux, GNU `patch`, Python 3.12 with CPU PyTorch and
NumPy, and the verified CUDA 13.2.86 toolkit. Keep builds outside the checkout.

```bash
export PATH="$CUDA_HOME/bin:$PATH" PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=1
X=$(mktemp -d); D="$X/next"
python -B -m unittest -v experiments.ordered_next.test_layout experiments.ordered4.test_mapping
python -B -m experiments.ordered_next.build --build "$D"  # optionally: --trace /path/to/model.sqlite
python -B -m experiments.ordered_next.check_order "$D"
cat "$D/comparison.json"
```

The [builder](build.py) pins both sources and images, uses the original driver
beside the generated source in scratch, and independently rebuilds v1 under
`$D/baseline/`. Each directory contains `build.json`, `compile.log`, `ordered.cubin`,
`ordered.sass` (cuobjdump) and `nvdisasm.sass`. The candidate source is `$D/ordered.cu`.
[check_order](check_order.py) tags V, P, factor and half loads by shared offset and
follows the two retained C components and denominator registers in the candidate's
full path to reciprocal entry. It rejects a changed pair, half or carry. This assumes
the reviewed base pointers and layout; it does not establish device behavior.

| SM120 codegen | v1 | next |
|---|---:|---:|
| `value8` static 128-bit words, all paths and padding | 448 | 936 |
| Registers per thread / ptxas static shared bytes per CTA / spills | 35 / 31,488 / 0 | 52 / 31,488 / 0 |
| Full consumer instruction slots / `BRA` slots | 714 / 26 | 485 / 2 |
| Full consumer `LDS` scalar / `LDS.128` | 132 / 0 | 36 / 24 |
| Full consumer `LDSM.16.MT88.4` / `HMMA.1688.F32.BF16` | 48 / 96 | 48 / 96 |

The last three rows follow the pinned disassembly from producer-warp exit through
warp 0's normal reciprocal and exit, expanding the v1 loop and counting predicated-off
fillers. **Not cycles.** At all 11 boundaries the next V `LDSM` moves from 13 slots
after the current tile's last MMA to 6–16 slots before it. `score8` remains identical:
208 words, 46 registers, 9,216 B shared, no spills. The three unused k16 entries
also have identical text; they are not eligible for this test.

## Development protocol: next versus v1

Freeze the two sources, flags, both native image digests and [runner](challenge.py) before looking at candidate timings. This is not the original five-backend experiment. `challenge.py` binds an isolated `next` namespace to the verified new source and matching cubin. Its driver uses the original score8/value8 launch geometry. Do **not** substitute the image in the v1 wheel, nor change its loader or any historical verifier.

Use a trusted directory and the [pinned Ordered4 workspace](../ordered4/README.md#install-and-replay-on-the-measured-hardware-class) on a single RTX PRO 6000 Blackwell Server Edition. This protocol uses the original verified decoder and audio-op binaries, two public debug FLACs, 480 ms delay, installed `audio_sass` core `1.0.0.dev6` and the pinned FlashAttention 2.8.4 build. Use the previously built `$D` containing the candidate and its `baseline/`. `$V` is the patched Voxtral export. `$X` is a fresh external work directory. Use the environment and `VOX_DATA` described there. Stop on any failed gate.

```bash
set -euo pipefail
export PYTHONPATH="$PWD:$V:$V/.build/current"   # experiments, not src/
PY="$V/.venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VOX_ROLE=development VOX_LIVE=1 VOX_FILE_POLICY=3 VOX_FACTOR=3 VOX_PHASES=0
pin=f18f4b00edf66ebe49dd1899ed6fe508ba17ef5c1c3a2bd57e77dd760e7c20cc
printf '%s  %s\n' 17625f239201dd90d86b1d75fe83c28ef780c84654345999d887f9498b5cad9d "$D/ordered.cubin" | sha256sum -c -
g++ -std=c++17 -O2 -Wall -I"$CUDA_HOME/include" experiments/ordered4/safe.cpp \
    -L"$CUDA_HOME/lib64/stubs" -lcuda -o "$X/safe"
# Here v1 selects the score8/value8 ABI in safe.cpp, not the v1 artifact.
"$X/safe" "$D/ordered.cubin" v1
for tool in memcheck initcheck synccheck racecheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 99 "$X/safe" "$D/ordered.cubin" v1 \
    2>&1 | tee "$X/$tool.log"
done
"$PY" -BuP -m experiments.ordered_next.challenge --build "$D" --out "$X/trial" --fa-sha256 "$pin"
# No GPU or weights required for the checks below. Use CPU torch and NumPy 2.2.6.
PYTHONPATH=src:. python -B -m unittest -v experiments.ordered_next.test_challenge
PYTHONPATH=src:. python -B -m experiments.ordered_next.challenge --check --out "$X/trial" --fa-sha256 "$pin"
```

1. Test 22 analytical uniform-weight cases and the four unfiltered tools on the **new image**. These are not full-model sanitizers. Require 44 exact dynamic-width SDPA boundary comparisons and the two-layer 480-step synthetic chain. Bind the tape, new source, selected program and machine-code digests.
2. Repeat 480 independent-reference, 32-layer cyclic PCM continuations at identical BF16 bits for hidden states, adapter outputs, convolution and every retained K and V. Reset, reuse the graph on the 3.10 s debug file, check all 48 continuations including drain and require 49 decisions, six pre-EOF commits and exact output against the unchanged eager client. This is a correctness check, not a latency study.
3. Use the original 480-tick post-RoPE tape and the same 32-layer graph operator boundary for all six labels: FA2 auto, split1 and split4, chronological Compact, v1 and next. Require 19 independent checks per label. Both ordered images must also match all 480 outputs, retained KV and cursor checks against Compact before timing. Matching FA2 within tolerance is not strict model qualification.
4. Use two complete six-arm Williams cycles (seed 20261227), 12 balanced blocks × six arms × 480 ticks. Every sample charges 32 layer updates, attention and the shared clock. Input fixture copying, reset, setup and capture are outside events. Check graph identities again. **Primary: full-window p50 of next versus v1**, ticks 150–480. Report fill, all ticks, p95/p99 and fastest matched FA2 separately. Pooled nearest rank; resample 12 whole blocks with replacement 10,000 times and reselect the fastest FA2 split per draw. Positive reduction is `1 − next / control`. Intervals describe within-visit variation, not generalization to more recordings. An unchanged transcript alone is insufficient. This experiment does not estimate word latency, WER, endurance or GeForce performance.
