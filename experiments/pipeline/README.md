# SM120 ring: interleave address generation, keep the drain

**Source-only scheduling hypothesis, not a speed result or a proposed change to the frozen study.** `probe.sass` is a handwritten reordering of 10 existing instructions; Review with `diff -u src/audio_sass/kernels/ring_sm120.sass experiments/pipeline/probe.sass` from the project root. No new opcodes, registers, memory operations, predicates, ABI, parameter, loop, math or control-word changes. The pinned text (`4e0adb4f…`) has a compact chain at lines 174–183 with little space to cover the address, compare and guard dependencies. The probe spreads independent integer work through the even reduction and rescale. It loads into dead R36:43 during the even FFMA tail. Old P2 must protect *both* 147 and 154 before reuse. The first odd prefetch stays put.

## Distances and tradeoffs

Source instruction index differences (adjacent = 1), not cycles. Original line numbers:

|Edge|Original|Probe|
|---|---:|---:|
|P2 LT → GE (176→178)|2|5|
|P2 GE → K load (178→181)|3|10|
|Wide address R92 → K load (179→181)|2|30|
|Odd K load → clobber R92 (111→179), WAR|66|35|
|Odd K load → unpack (111→184)|71|71|
|Next even V load → explicit six-slot drain (182→245)|63|66|

The FADD→SHFL gaps at 133/137/141 increase from 1 to 2; first shuffle→add 134→137 from 3 to 4. Affected distance is local: three dependent butterflies, scale, masked max, differences, two variable-latency EX2s and the rescale still serialize each update. The odd reduction and 104–112 chain are unchanged. A3 in pinned `cubit-KNOWN_ISSUES.md` reports special guard floors for 0/1/2 intervening instructions; this is why distancing the P2 guard is worth testing, **not** a calculation of stall savings. A conservative producer-side scheduler may recover none. The perturbed address WAR (also R94:R95), P2 last-use proximity, possible earlier waits for pending odd loads, and less contiguous FMUL/FFMA runs are regressions to check.

## Full-window work and redundancy

- 378 static source instructions. Full window: 78 + 12×141 + 159 = 1,929 path instructions per warp including predicated-off instructions; 1,692 inside the loop. Includes 312 FFMA, 329 FMUL, 238 FADD, 122 SHFL, 49 EX2, 1 RCP and 12 drains. Not an assembled or issued count. 24 tiles ×32 groups; last tile active for 14 groups. The 51 LDG.E.128 path instructions include Q, first K/V and 12×4 staged loads (the final next-even pair is completely masked); one additional scalar position load.
- K/V: 750×256 B per query/head. Four CTAs per head request 48,000 active 16 B packets over 12,048 distinct packets; 11,952 packets read four times and 32 each read three/two/one times. 747 common rows; across 32 heads 24,576,000 requested vs 6,168,576 distinct bytes. This counts logical lane requests, not sectors, cache misses or DRAM. `check.py` normalizes sampled head offsets to compare the four query windows. These are cross-CTA repeats, not removable by local rescheduling. Likewise Q loads the same eight packets in each of 32 groups per CTA; R18 reads one replicated scalar. A shared Q staging change would add communication and is not justified without profiling.
- Shared 32-bit bank model: 255–262 word addresses mod 32 = (4×lane8 + group) mod 32; each warp spans four groups. 253–254 use just four lane-zero writers. 268–271 and 274–283 are lane-contiguous. No repeated active bank in 11,520 simulated warp shared accesses per source. No register-bank model validated by these notes: 125–128/197–200 have all three sources same parity and same index mod 4, worth inspecting but **not** proof of conflict.
- No explicit `.reuse`. Candidate stable second-source runs R86 at 155–162 and R87 at 164–171, again in the odd half; also R86 at 295–303. Do not flag a self-updating accumulator or R84 across intermediate writes. A39 documents stale reads on same-slot clobber. No flag change without confirming actual encoded slots, controls and path checks.
- `[B012345:R-:W-:-:S01]` at 245 waits on every scoreboard before 246; not the CTA shared barrier at 267. Thus a pending next-even LDG cannot be assumed to overlap across the branch. Do not remove the drain. `build.py:117–125` clears inherited Cubit flags and enables sync classes and verification; do not assume SCHED2 or wait-policy passes. `cubit-legality.md` requires RAW waits for LDG/LDS/SHFL/MUFU etc., WAW coverage (including masked R87 overwrite), late-read protection (including STG address 99–100 → 109–110), back-edge coverage and fixed stalls. `cubit-SM120_CONTROL_OPEX.md` only proves encoding legality. The follow-up [encoded-word audit](../../docs/assembly.md) now inspects the actual Cubit output; NVIDIA execution is still untested. Future authorized post-freeze validation: compare both assembled streams and flow/dependency verifier output, verify actual waits including WAR and guard distances, then sanitizer/numerical tests and paired profiles on the authorized device before any recommendation.

## CPU evidence and reproduction

Run from the project root with the pinned SM120 table from the [Linux build](../../docs/linux.md):

```sh
D=experiments/pipeline
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONPATH=src
python -B "$D/check.py" "$TABLE"
```

`evidence.txt`: both pinned `tools/isa_forms.py` vocabulary/alignment checks pass. Loop per-register operation ordering including pairs/vectors, global load and drain/branch ordering match. `tools/simulate.py` with synthetic seed 42, 18 positions × four sampled CTAs per source, including fill, pair transitions, saturation and wraps: same ordered global op/mask/active-address/store-payload digest, same step counts, zero max absolute error versus FP64 oracle rounded to BF16 for those samples. CPU interpreter only; neither a grammar/encoding test nor a proof of hazard freedom or silicon arithmetic. No CUDA toolchain, GPU or speech. Both texts have the same three post-dev3 spacing repairs.
