# Ordered4 development contract

Recorded before the one-board visit. This extends [the original negative
result](../../results/tile4/proof/voice/first-bit-check.json); it doesn't revise it.
The old speed result was for KV append + attention only. The first hidden
state changed in 4,213 of 5,120 components at row 160. **Matching tokens is not a fix.**

* Use the unchanged `v1.0.0.dev6` wheel and an opt-in experimental adapter. One
  SM120 RTX PRO 6000 Blackwell Server Edition, Torch 2.15.0+cu132, BF16, batch 1,
  32 encoder layers × 32 heads × 64 channels, four rows, 750 visible, delay
  480 ms. Pinned Voxtral `d6dbb708a17232048d2476b2d3917b0732c4cb13` plus the
  existing integration patch and lock; no decoder changes. Run the direct
  decoder, file policy 3, factor 3. Two public LibriSpeech dev-clean debug clips
  only (174-84280-0009, 1673-143396-0006). No validation or test split.
* Use `safe.cpp` and masked SDPA pilot first. Compile the chronological k8 (`v1`),
  paired k16 (`v2`) and k16 + unrolled long case (`v3`) programs. Screen at 22
  positions × two query magnitudes; compare every BF16 output, full ring and
  clock. Require zero mismatches against dynamic exact SDPA on a separate 480-tick
  two-layer chain. Only eligible arms enter a synthetic pilot (seed 9303, 32
  layers, one warmup visit then six visits of 256 ticks). Choose lowest pooled
  p50 over the 107 full-window ticks per visit, label breaks ties. Stop if none pass.
* Before real timing, require unchanged `audio_sass.vox_check.strict` at prefix
  and row 160, then all 480 cyclic continuations with independent eager HF
  cache, and again on the short speech clip through its drain. No tolerance,
  nonfinite or signed-zero exception. Check both convolutions, hidden, adapter,
  all retained K and V at **each** layer, clocks and buffer ownership. Require
  a single reusable graph and same callbacks, IDs, text and stop on that paced
  clip. No fallback. Save failed gates. If repair is needed, preserve failed
  attempts and repeat gates with new digests before measuring.
* Benchmark six captured arms: selected candidate, original Tile4 warp8,
  chronological Compact SDPA and restricted FlashAttention 2.8.4 auto, split1,
  split4. Use the verified original post-RoPE tape SHA-256
  `033005ced6eb3d742f6dab457659d4552b209ee4f54c24372baefe0ac34863b6`.
  In addition to the common 19 operator checkpoints require byte-identical
  output and retained KV against Compact on **all** 480 ticks. One graph per
  arm. Count recurring preprocessing, packing, cursor, KV update, attention and
  result layout, not delivery of immutable operands. Keep setup separate.
* 12 predecessor-balanced paired blocks × 480 ticks × six arms. Primary:
  331 saturated ticks per block/arm, p50 CUDA event ms per full 32-layer tick.
  Report 149 fill and all ticks separately, p95 and p99; paired 10,000-draw
  whole-block bootstrap, reselect fastest of the three FA controls per draw,
  same `audio_sass.statistics` seed and conventions as Tile4. Report change vs
  legacy Tile4 and vs the previously state-matching Compact. Target: ≥20%
  lower full-window median than fastest FA here; 2× is a stretch. Do not claim
  a win for strict parity if the direct independent model check fails. Run four
  unfiltered Compute Sanitizer tools and node-level Nsight checks separately.
* This is debugging on the same development operands. Neither synthetic
  selection nor repeated visits count as more speakers. Not an application
  latency, independent WER, long-session or GeForce result; no all-engine
  ranking. The separate consumer validation, stronger control coverage and
  held-out speech requirements stand.
