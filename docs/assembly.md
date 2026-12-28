# Handwritten SM120: assembly, scheduling and execution

**[GPU update](pro6000.md#proof-and-limits):** both source schedules and the latency variant executed on SM120. The CPU experiment below is the earlier preflight.

**Both sources now encode and round-trip.** This is a CPU assembler result on macOS arm64, not a CUDA test or a performance claim. The packaged [standalone kernel](../src/audio_sass/kernels/ring_sm120.sass) and [interleaved experiment](../experiments/pipeline/probe.sass) have different scheduled bytes. No PTX, compiler-generated kernel, NVIDIA disassembly, GPU execution, PC sample or transcript was used for this result.

## What failed first

The dev3 wheel at `f4f8d3214e984f0bf11d41b48018032aacf1caa3` passed the functional interpreter. Actual **Cubit assembly** then encoded 378/378 instructions but failed the package's static dependency check on [both](../results/dev4/assembly/ring-rejected.jsonl) [schedules](../results/dev4/assembly/interleaved-rejected.jsonl). We did not load either rejected image. In original zero-based instruction indices:

| Rejected producer → consumer | Reported distance / minimum | Hand change in both sources |
|---|---:|---|
| 3 → 4, consecutive `LDC.64` | 4 / 8 | Place the position load through `R10` between the constant loads. It does not need `R8`. |
| 11 → 12, consecutive `LDC.64` | 4 / 8 | Interpose `IMAD R20, R14, 0x80, R16`. It needs neither pointer. |
| 262 → 263, first wait on scoreboard 0 after `MUFU.EX2` | 1 / 2 | Move output-lane `ISETP.EQ.AND P0, PT, R72, RZ, PT` after the exponential. The earlier shared stores using P0 have finished issuing; the next use is the output store. |

No NOP, changed operand, arithmetic reassociation, altered mask, new register or dropped loop drain. The full instruction multiset is unchanged. The unchanged rejection gate now reports no dependency, scoreboard, flow or store-path findings, with no blind dependency classes. The two 72-CTA simulations preserved the same ordered global-operation, mask, active-address and store-payload digest as before the moves. This test is not a silicon arithmetic or hazard oracle.

## Reproduce without a GPU

Use a **trusted** checkout of [Cubit at the pinned revision](https://github.com/kacper-daftcode/cubit/tree/7fa5791cd3cb21692bc11bd4760c665c2ec3e371), Rust 1.87+ (tested 1.89.0), Python 3.12, torch and NumPy. The source checkout and Rust build require public dependencies or a local mirror; they do not send this project's files to the dependency repository. The subsequent assembly and audit are offline. Keep the CPU preflight directory separate from `AUDIO_SASS_BUILD`.

```bash
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
export CUBIT_ROOT="$work/cubit"
git clone --no-checkout --filter=blob:none https://github.com/kacper-daftcode/cubit.git "$CUBIT_ROOT"
git -C "$CUBIT_ROOT" checkout --detach 7fa5791cd3cb21692bc11bd4760c665c2ec3e371
(cd "$CUBIT_ROOT" && cargo build --bin cubit --release --locked -j 2)
python -B tools/assemble.py --cubit "$CUBIT_ROOT" --out "$work/assembler-only"
python -B experiments/pipeline/check.py "$CUBIT_ROOT/tables/sm120.json.gz"
python -B tools/stall_fields.py
python -B tools/check_results.py
```

[Raw checks](../results/dev4/assembly/evidence.json) include source, tool, ISA table, scheduled source, ELF and text-section digests. Two runs produced the same respective ELF bytes, including a byte-for-byte comparison against the strict semantic rebuild in each run. The strict JSON excerpts replace only the absolute input path with `ring.cubin`; raw report hashes include run-specific paths. Cubit's table digest in these reports covers canonical uncompressed JSON; the build checks the compressed file separately. The `.text.audio_sass_sm120` region is 6,048 bytes (378 128-bit words); the whole ELF is 11,888 bytes. Both kernels have six pointer arguments, 104 declared registers and one CTA barrier. The SM120 ELF flags are `0x06007802`. The standalone constant bank is `0x380 + 6×8 = 944` bytes; the static shared section spans `0x400 + 8,576 = 9,600` bytes including the reserved prefix. See [Cubit's ELF builder](https://github.com/kacper-daftcode/cubit/blob/7fa5791cd3cb21692bc11bd4760c665c2ec3e371/src/elf_builder.rs#L32-L50).

| Kernel | ELF SHA-256 | Scheduled instruction audit |
|---|---|---|
| Default | `5ccc12d74e3c2f18f8ed5afff049792ef712f53c23eac30934dcc6b963d27190` | [Decoded](../results/dev4/assembly/ring-decoded.sass) · [Strict](../results/dev4/assembly/ring-strict.json) |
| Interleaved, not packaged | `47dbb3b01e0c73553650788b9b10283885f9fc2f1ffaac7c983f4e75e49acf8e` | [Decoded](../results/dev4/assembly/interleaved-decoded.sass) · [Strict](../results/dev4/assembly/interleaved-strict.json) |

`tools/assemble.py` never writes `build.json`. Cubit's own decoder and encoder can agree on the wrong thing. In addition to the strict rebuild, the package now checks every decoded mnemonic, operand, predicate, explicit source control word and relative branch target against the handwritten file and rejects changed proof bytes when loading. An independent NVIDIA decode and an actual execution check are still necessary.

## Additional control-word experiment

The pipeline probe lengthens one prefetch distance but does not reduce the sum of loop stall fields. A separate diagnostic on the default source uses Cubit's strict consumer-side stall scheduler. No production flags were changed. To reproduce after the commands above, start in a shell without inherited `CUBIT_*` scheduler overrides:

```bash
trial="$work/latency-trial"; mkdir "$trial"
src="$PWD/src/audio_sass/kernels/ring_sm120.sass"
(cd "$CUBIT_ROOT"
 CUBIT_SYNC_CLASSES=1 CUBIT_VERIFY=1 CUBIT_VERIFY_FLOW=1 CUBIT_VERIFY_JSON="$trial/legality.jsonl" \
 CUBIT_DEP_VERIFY=1 CUBIT_DEP_TABLE=sm120 CUBIT_SCHED2=1 CUBIT_SCHED2_LAT=sm120 CUBIT_SCHED2_STRICT=1 \
 target/release/cubit asm -t tables/sm120.json.gz "$src" -o "$trial/ring.cubin"
 target/release/cubit roundtrip-strict -t tables/sm120.json.gz "$trial/ring.cubin" \
     --report "$trial/roundtrip.json" --sass-dir "$trial/frozen" --rebuilt-dir "$trial/rebuilt")
```

| Encoded S-field sums, not cycles | 378 static words | One 141-word loop | Full-window path (1,929 words) |
|---|---:|---:|---:|
| Default | 2,037 | 801 | 10,848 |
| Interleaved | 2,053 | 801 | 10,864 |
| Default source, consumer-side scheduler | 842 | 263 | 3,735 |

[Raw field counts](../results/dev4/assembly/stall-fields.json) · [Trial control words](../results/dev4/assembly/latency-trial.sass) · [Static findings](../results/dev4/assembly/latency-trial.jsonl). Full windows traverse 12 pairs of 32 age groups. Counts include predicated-off instructions. The strict scheduler raised 54 stalls by a total of 148 table units and priced five instruction pairs by default: FMUL→SHFL, IMAD.WIDE→SEL and SHF→FMUL/LDS/STS. Memory waits, cross-warp scheduling and scoreboard behavior are not determined by these fields. Do not convert this difference to a speedup.

## NVIDIA execution follow-up

Follow the [hardware runbook](linux.md) in a new checkout and evidence root. In particular run NVIDIA `cuobjdump` and `nvdisasm`, inspect the six-pointer ABI and observed resources, check the bytes actually loaded via CUPTI and sampled PCs against the image, require zero missing records and an empty teardown buffer, and run sanitizers and model-level parity. The [PRO run](pro6000.md) subsequently captured all 378 SASS PCs and matched the loaded image for each tested hand schedule. Those device checks do not transfer to a 5090. The scheduled alternatives have not won any timing comparison. Neither alternate is built by the normal package command. Keep the assembly-only images out of the trusted hardware build directory.
