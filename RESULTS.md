# Device and package evidence

## Ordered4 · correct state, measured client

[Methods, controls, limitations and install](experiments/ordered4/README.md) · [31 frozen receipts](results/ordered4/manifest.json) · [Strict model](results/ordered4/prove.json) · [Installed client](results/ordered4/installed/demo.json) · [Independent CUPTI count](results/ordered4/native/counter.json).

New RTX PRO 6000 Blackwell Server Edition visit, 28 Dec 2026 UTC. The selected k8 program preserved all tested BF16 states through 480 + 48 continuations; both k16 alternatives were rejected. Full-window attention latency was 25.50% below the fastest of three FA2 splits but **30.41% above** this visit’s nonmatching Tile4. The separate cached-frontend client decreased mean burst service 14.57% and p95 PCM-packet-ready to committed text 17.48% versus the pinned fused encoder. One repeated debug clip for pacing, no WER or desktop qualification. The new companion does not change the base wheel or the historical experiments.

```bash
bash scripts/ordered4.sh --verify
```

## Earlier experiment · Tile4

[Disassembly, source, run commands, matched timings and failure](experiments/tile4/README.md) · [raw index](results/tile4/manifest.json). Full-window median across all 32 layers: 238.976 µs vs 423.808 µs for FlashAttention auto (43.61% lower). These are from a new GPU comparison, not a correction of the frozen five-arm study below. The separate driver and live checks do not establish bit-exact model states or a 5090 result.

## Real GPU evaluation · 1.0.0.dev6

**[One graph matched the model. FlashAttention won full-window timing.](docs/pro6000.md)** All five named backends ran, as did both hand schedules and a separate control-field optimization. Only the separate compact layout passed the strict 480-step model diagnostic. This is one RTX PRO 6000, not a 5090. The public debug example is not WER evidence.

[Raw 91-file index](results/pro6000/manifest.json) · [Frozen confirmation](results/pro6000/confirmation/summary.json) · [Strict compact pass](results/pro6000/compact-proof.json) · [Five strict failures](results/pro6000/strict/) · [Loaded machine-code proof](results/pro6000/native/sass/machine.json) · [Wheel and install](results/dev6/install.json).

```bash
PYTHONPATH=src:. python -B tools/verify_gpu.py
PYTHONPATH=src:. python -B tools/check_results.py
```

## Earlier development package · 1.0.0.dev5

[Outside-checkout install](results/dev5/install.json) · [CPU operation pilot](results/dev5/cpu-pilot/summary.json) · [new fixed-width counterexample](results/dev5/cpu-width-negative.json). `CapturedAttention` exposes a graph session and `audio-sass-check` tests it explicitly. The conservative default stays chronological. Diagnostic layouts are not certified substitutes for the full encoder. No GeForce RTX 5090 result, WER or end-to-end latency claim.

On torch 2.9.1 CPU at pre-append row 163, a single BF16 element out of 8,192 changed when the same 167-column problem ran with a fixed width of 753. Visible KV was identical. That negative is separate from the physical-ring counterexample at continuation 150. Three passing small random encoder traces do not establish universal bit equality.

## Earlier local package · 1.0.0.dev4 (historical)

**Handwritten SM120 source assembled successfully after a real rejection.** The [pinned assembler found three spacing problems](docs/assembly.md) that source-level checks did not model. Moving three independent instructions in each source fixed the two constant-load distances and the too-early scoreboard wait. No arithmetic or threshold changed. Both schedules now pass dependency, scoreboard, flow and store-path checks. The original failed reports and the scheduled texts are retained in [the CPU assembly records](results/dev4/assembly/). Cubit's semantic round-trip matched all 378 complete instruction words and produced identical rebuilt ELF bytes for both images, twice. This is not runtime or NVIDIA verification.

`dist/audio_sass-1.0.0.dev4-py3-none-any.whl` · SHA-256 `7db3e6402aca326e082a2fcd433d0688b3022a5f4d15291521254f89f86de031`. [Clean install](results/dev4/install.json) from outside the checkout with the offline base stack. All 28 package, lock and kernel sources matched the wheel. No cuBIN, native library, audio or model in the distribution. [52 CPU tests passed; two CUDA tests skipped](results/dev4/tests.log). [One 200-tick 32-layer CPU pilot](results/dev4/cpu-pilot/summary.json) · [raw](results/dev4/cpu-pilot/ticks.jsonl): physical SDPA p50/p95/p99 79.418 / 80.981 / 82.233 ms, no graphs or GPU arms, not a speed comparison.

The negative [physical SDPA](results/dev4/hf-cpu.json) and positive [variable chronological](results/dev4/hf-cpu-exact.json) BF16 diagnoses reproduced, along with the three independent compact-control runs ([817](results/dev4/compact-817.json), [818](results/dev4/compact-818.json), [819](results/dev4/compact-819.json)). The compact diagnostic remains outside the five-way protocol. The strict no-gather failure at continuation 150 has **not** been fixed by the scheduling work.

## Earlier local package · 1.0.0.dev3 (historical)

The offline install produced `dist/audio_sass-1.0.0.dev3-py3-none-any.whl` twice with SHA-256 `148aff498868b85955f49e234c5a1ff3141b6778f13b7440f55ffd4535c3b1b4`. All 27 packaged Python, kernel and lock sources matched the checkout. [Receipt](results/dev3/install.json) · [49 CPU tests passed, 2 CUDA skips](results/dev3/tests.log) · [200-tick CPU sanity check](results/dev3/cpu-pilot/summary.json) · [raw records](results/dev3/cpu-pilot/ticks.jsonl). No checkpoint, network or hardware qualification. One eager CPU SDPA block, 32 layers, p50/p95/p99 78.626 / 80.237 / 81.827 ms. The CPU runs are not a speed comparison; only one arm ran.

- **New numerical diagnostic:** fixed 753-column chronological compaction passed on the random two-layer HF CPU model for seeds [817](results/dev3/compact-817.json), [818](results/dev3/compact-818.json) and [819](results/dev3/compact-819.json). Each checked 1,408 query windows and 353 exact comparisons per field (both attention outputs, both K and V planes, two convolution histories, hidden and projection). The 14 tracked addresses stayed fixed. [Algorithm and recurring cost](docs/compact.md). This does not validate projected GPU dispatch or temporary allocations. The [original exact fallback](results/dev3/hf-cpu-exact.json) passed and [physical SDPA](results/dev3/hf-cpu.json) still failed at decision 150. Both reproduced their previous diagnostic files exactly.
- **Cache contract:** handle indexed CPU devices, reject an overlapping prefix before clearing the ring, and reject mixed meta/CPU dispatch that can skip a real KV update. [CPU regressions and opcheck](tests/test_op_contract.py). Low-level slot plans remain trusted; use the cache API for normal calls.
- **PC evidence:** [mock tests](tests/test_pc_lifecycle.py) cover cleanup after construction, replay, synchronization or collection failure. The native bridge rejects absent storage, out-of-bounds reason counts and unprocessed PCs flushed by disable. A real teardown tail blocks qualification; no inferred zero. The bridge was not compiled or exercised on a device here.
- **Hand-scheduled probe:** the isolated [source reorder](experiments/pipeline/README.md) changes prefetch spacing without changing the algorithm. Both texts passed the pinned vocabulary check and 72 synthetic CTA simulations each; the original [packaged source](src/audio_sass/kernels/ring_sm120.sass) is unchanged. Neither instruction spacing nor CPU simulation is a GPU speed measurement.

## Prior local package · 1.0.0.dev2 (historical)

`dist/audio_sass-1.0.0.dev2-py3-none-any.whl`, SHA-256 `d3fb76cd5f99aacbd55b049fe340779a32fcdd8b7e3c1d33a7b48da5c1f5ee2b`. All 27 Python, kernel and lock members matched the checked sources. [Outside-tree install](results/dev2/install.json) · [37 CPU tests passed, 2 CUDA tests skipped](results/dev2/tests.log) · [full 32-layer CPU pilot](results/dev2/cpu-pilot/summary.json). The earlier dev1 receipts are retained. They cannot authorize a GPU study.

A separate review reproduced four invalid evidence sets that dev1 could accept: a 5-of-20 screen, CUDA recorded as SASS, a profiled reference from a different graph variant, and a failed fused synccheck. Dev2 [rejects each](tests/test_proof_bindings.py). It binds both live session identities, checks probe records for both CUDA specializations and hand SASS, and verifies the relevant raw evidence at reporting. The updated opt-in patch pins 49 sources against the same frozen decoder checkout. The Flash adapters reject missing, changed or shadowed frontend code; Python hashes are not machine-code verification. The Cubit loader now checks driver support before SASS image load. The simulator rejects misaligned or out-of-range constant slots. See [numerical limits](docs/operator.md) for the extreme finite BF16 overflow witness.

[New exact CPU run](results/dev2/hf-cpu-exact.json) and [new physical CPU failure](results/dev2/hf-cpu.json) reproduced the original numerical records, including first drift at 150. Both SASS [form](results/dev2/sm120-form-check.json) and [functional model](results/dev2/sm120-source-simulation.json) checks also reproduced. In the new single-block [CPU pilot](results/dev2/cpu-pilot/ticks.jsonl), 200 synthetic ticks across 32 layers gave p50/p95/p99 77.876 / 79.594 / 81.001 ms, 579.37 ms setup, no captures. Do not attribute the timing difference to kernel speed: this is an uncontrolled CPU sanity check and the underlying SDPA path is unchanged. Use `PYTHONPATH=src python3 -B -m audio_sass.benchmark --audit --out results/dev2/cpu-pilot`.

## Initial preview · 1.0.0.dev1 (historical)

- [Offline wheel install](results/install.json): Python 3.12.7, torch 2.9.1, NumPy 2.2.6, Darwin arm64. The local wheel `dist/audio_sass-1.0.0.dev1-py3-none-any.whl` installed into a fresh venv with no prior `audio_sass`, inheriting preinstalled dependencies. The standalone 32-layer demo, console benchmark and raw audit ran outside the checkout. This proves a clean package install, not dependency resolution from the Internet. The wheel contains CUDA/SASS **source**, not prebuilt machine images.
- [Unit tests](results/tests.log): 20 passed, 2 explicitly CUDA-only skipped. Includes PyTorch `opcheck` (schema, fake tensor, autograd registration), physical masks over every initial alignment through 2,099 and late positions, 753-column saturation, ordered BF16 KV, reset/isolation, causal exclusion, strict refusal paths, paired bootstrap checks and CPU doubles of both paged APIs. These doubles are test-only, not timings or evidence about actual Flash kernels.
- [Exact-width fallback](results/hf-cpu-exact.json): full BF16 equality for 352 continuations to row 1,564 against the pinned Hugging Face 5.27.1 DynamicCache encoder, including hidden, projected, conv tails and both layers' retained K,V. This uses a **random two-layer, width-32 CPU model** with real 32-head × 64-dimension projections, random mel features and no checkpoint, decoder or speech. It is not CUDA or production-model qualification.
- [Physical layout](results/hf-cpu.json): **strict failure**, reproduced with `--strict` (exit 1). At decision 150, 15/128 final hidden elements and 22/32 projected elements differed. Hidden max absolute error 0.015625; relative L2 0.002460. First-layer K,V and both convolution tails stayed exact. Layer 1 (zero-based) K,V also began drifting at this decision.
- [Virtual clock](results/virtual-clock.json): zero-valued PCM, scripted token source and synthetic timestamps exercised the pinned 480 ms `Session`, packet, callback and word-score logic for 2 s, 3 s and 900 s. The last case consumed 14,400,000 samples: 1 prefix, 11,242 live continuations and 17 drain decisions. **Not a 15-minute wall-paced speech run.**
- [Handwritten SM120 source](src/audio_sass/kernels/ring_sm120.sass): [vocabulary screen](results/sm120-form-check.json) covered 378 instructions against the pinned public Cubit table. The [CPU interpreter](results/sm120-source-simulation.json) checked 32 sampled CTAs at eight boundary positions, including row 45,000, straddling slot 1,022 and the last legal four rows. Address/read/write sets, BF16 append and sampled outputs passed the functional model. No Cubit assembler, NVIDIA disassembler, compiler, hardware, sanitizer or PC-sampling claim follows from this.
- `python3 -B tools/adapter_patch.py ../voxtral-megakernel` generated a fresh scratch extraction and successfully checked/applied [the patch](integration/voxtral.patch) there. A separate pinned scratch test verified all 47 source hashes and selection dispatch. No changes to the adjacent checkout.

### Where CPU SDPA diverged

Using **identical first-layer Q,K,V**, compare the left-aligned, exact-width chronological input, that same input with masked trailing padding to 768, and the physical 768-slot layout. Relative error means `||physical−exact||₂ / ||exact||₂` after BF16 output rounding. No tolerance substitutes for the bit gate.

| Decision | Rows before update | First physical slot | Cyclic permutation? | Left-aligned 768* vs exact: differing elements | Physical vs exact: differing / 8,192 | Relative L2 |
|---:|---:|---:|:---:|---:|---:|---:|
| 149 | 748 | 0 | No | 0 | 0 | 0 |
| 150 | 752 | 3 | No | 0 | 21 | 0.0001761 |
| 151 | 756 | 7 | No | 0 | 49 | 0.0001361 |
| 153 | 764 | 15 | No | 0 | 86 | 0.0002463 |
| 154 | 768 | 19 | Yes | 0 | 114 | 0.0002450 |

\* Left-aligned valid keys, **right** padding. The first failure coincided with shifting the earliest retained row from column 0 to column 3, **four decisions before** cyclic reordering. This isolates an offset-sensitive numerical difference in the CPU experiment, not a unique GPU mechanism. The previously observed first-continuation GPU padding failure in Voxtral is a separate result. Equivalent masks do not imply equivalent BF16 reductions.

### Local CPU timing sanity check only

[Plan, setup and numerical checkpoints](results/cpu-pilot/plan.json) · [all 200 raw tick times](results/cpu-pilot/ticks.jsonl) · [audited summary](results/cpu-pilot/summary.json). One unpaced CPU block, synthetic BF16 post-RoPE inputs, 32 distinct layer caches, eager physical SDPA with additive bias, `OMP_NUM_THREADS=1`. No external comparator or replicated confidence interval. There were **zero** GPU captures; logical ring size 192 MiB, setup including warmup 942.14 ms. These slow CPU times are not proposed for realtime service.

| Slice | Ticks | p50 ms / 32 layers | p95 | p99 |
|---|---:|---:|---:|---:|
| Fill | 149 | 121.038 | 122.628 | 126.672 |
| Full | 51 | 122.339 | 126.673 | 131.964 |
| All | 200 | 121.106 | 124.535 | 127.969 |

## Prior PRO 6000 evidence, not this package

[Extracted prior profile](results/prior.json) · [read-only extractor](tools/prior.py). In two **pre-fusion** full-window encoder graph replays on board A, summed SDPA, gather and append durations averaged respectively 1.4431, 0.3502 and 0.1362 ms per 32-layer tick: 1.9296 ms or 32.45% of summed kernel durations. Counts were 32 attention, 32 gather and 64 append launches per replay. These sums are not wall latency, GPU union time or a prediction for a 5090. Nsight collection warnings are retained. On the separate board-B fused regression, 867 kernel nodes per replay were recorded versus 1,802 on the earlier board-A graph. The fused bank had 150 captures, not one. No cross-board speed claim.
