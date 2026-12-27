# What a comparison means

## Prior profile and targets

`tools/prior.py` accepts only the trace digest recorded by the pinned **pre-fusion** board-A receipt. It opens the authorized SQLite file `mode=ro&immutable=1`, extracts aggregate durations/counts, and checks two independent graph invocations of 1,802 kernel nodes apiece. It neither republishes SQLite nor records host IDs. Board B's separate fused graph has 867 kernel nodes per replay; elapsed times are **not** transferred between these runs. See [results](../RESULTS.md). A historical PRO 6000 profile motivates which operations to remove, not how fast a new 5090 solution would be.

The primary operation effect is `1 − p50(candidate)/min(p50(matched external control))` at saturation. Goal ≥0.20; 2× is ≥0.50. Also report the whole continuation distribution including fill, and the fill-only slice. The secondary endpoint is the analogous p95 reduction from actual PCM availability to application tick callback, goal ≥0.10. A point target and a 95% lower bound reaching that target are different conclusions. Results from a PRO 6000 are separate development data. No transcript, latency, VRAM or capture count is inferred from CPU simulation.

## Input and timing boundaries

- Batch one. The model uses 16 kHz mono PCM, 480 ms delay. The pinned processor takes **9,000 samples** first, including the center-window detail. With its own left pad it emits 312 mel frames → 156 encoder rows → 39 projected rows. Subsequent windows are 1,680 samples, stride 1,280: `[ (6+i)·1280−200, (6+i)·1280+1480 )` for decision `i≥1`. Each creates 8 mel frames, 4 encoder rows and one projected row. The decoder remains the pinned full direct implementation, factor 3, file policy 3, no phases, original processor frontend. No text-side policy search.
- Development `vox-debug` captures post-RoPE Q,K,V and the HF audio prefix from the frozen fused encoder on cyclic debug PCM. Array hashes cover all layer inputs. Each arm rotates through 32 distinct Q/K/V and KV planes per tick, no single hot layer extrapolation. A D2D copy supplies the already-contiguous tick fixture **before** timing; feature extraction, RoPE and generation of those operands are outside the operation study but inside the live study. Eager and captured paths charge recurring page rotation, mask packing, any planning, appends, attention, output layout and one cursor update. Fixed plans, warmup, first replay and capture costs are reported in setup. Graph capture failure is a failure, not a relabeled eager trial.
- Timings use current-stream CUDA event pairs with a separate host wall envelope including fixture copies. CPU smoke uses `perf_counter_ns` and has no device interpretation. Capture/clock and checkpoint comparisons run separately. Profiles and instrumented PC traces are never trial latencies. Memory readings distinguish logical KV bytes, Torch allocator peaks and total device usage; deltas depend on allocator caching and arm order.
- At 480 ms the first 149 continuations fill, subsequent continuations are full. Per-backend `wrap` means the tick starting at physical slot zero; it occurs at different absolute positions for different rings and is **not** a separate matched comparison. The benchmark reports p50/p95/p99 by phase in ms, per tick across all layers, never per token/head extrapolation. A 480-tick block extends past two 1,024-slot physical wraps.

## Gates, ordering and uncertainty

1. Profile the unmodified controls and keep the original decoder and fused primitives with their own exact, sanitizer and node-trace gates. The opt-in paths cannot reuse those as proof of their own math or code.
2. Pilot before scaling. Development compares the declared layouts and graph/eager modes with the same operands. Williams rows use seed `20261227`. Full cycles balance carry-over; truncated cycles need not. Preserve execution order and all failures. The operator screen requires exact finite retained BF16 KV, position and pointer checks at sampled boundaries and pointwise `atol=.016, rtol=.02` versus explicit per-query FP32 chronological attention rounded to BF16. This is **only** a diagnostic screen: it cannot waive a single checkpoint bit.
3. Before any new evaluation, freeze the lowest full-window median configuration separately per backend, the native candidate and the overall fastest development backend. Record the freeze digest externally. The original package, fixture, current binary identities and executed-code proofs are bound to the independent confirmation. No primary winner from a pilot or a subset of flash controls. Report the SASS increment over the best measured CUDA variant even when it is negative.
4. The strict gate compares **every** hidden row, projector row, convolution tail and all retained keys/values at every decision against the pinned HF dynamic-cache implementation, including BF16 bits and finiteness. It checks absolute clock, stable graph executable, stable input/output storage and reset. `live_isolation` compares two interleaved sessions, cancellation, admission and reuse to stock. Exact and fused graph regressions are separate. Device-side code needs valid sanitizer runs, identical observed image bytes and hardware PC samples, not a listing alone.
5. Operation confidence intervals use 10,000 whole-block resamples. Within a draw the same blocks are used for all arms, quantiles are recomputed on the pooled sample, and the fastest of the three valid external controls is selected again. `nearest-rank` uses the first sample whose empirical CDF reaches the requested percentile. No interval from one block or a single independent speaker. Incomplete sessions, altered builds or missing comparisons block eligibility. No across-schedule or multiple-testing claim.

### Evidence bindings for a new run

- The pilot must complete all 20 declared layout/mode combinations (32 layers, one eight-tick block). Development must request the same sweep and retain any failures. Five backend names alone do not establish full coverage. Confirmation requests exactly the five frozen settings. An eager winner is not replaced by a graph runner-up for the live study.
- Keep the build under `build/` in the evidence root. For **both** CUDA unrolls and hand SASS, the gate checks the pilot and available development identities against each other, the loaded images, sanitizer exercises and sampled instructions, even for an unselected specialization. Both the ordinary and profiled upstream runs must identify the intended graph and checkpoint. The fused reference requires its 32- and 4,096-trial primitive checks, plus the three eight-trial sanitizer checks and logs. Trace warnings block eligibility.
- The isolation receipt must identify the pinned driver, decoder and **both** newly created graphs. These are setup records, not evidence of fed ticks. The warm-up, paced debug probe and each measured arm must match the frozen labels, native images where applicable, and shared fused primitives. The paced debug IDs must match `exact` before opening a new manifest.
- Preserve the entire evidence root. `eligibility.json` records SHA-256 hashes for the named gate inputs, including timing records, binaries, raw traces, isolation, sanitizer and machine proofs. Live preflight requires the same receipt; the offline target report re-hashes those files and records the eligibility and live summary digests. This detects missing or mixed local files, not an independently signed attestation. Older receipts without these bindings cannot qualify a new run; never retrofit them.

## New-session manifest and delivery

The live runner has no default corpus path, no glob or downloader and no automatic authorization. Its explicit permission flag covers only **new** approved material. Keep any such inputs outside this project and separate from protected data. A manifest and opaque sibling files `u001.wav`, `u001.words.json`, etc. form one set. Each unit is one independent speaker/session. The following is a schema illustration, not a working authorization:

```json
{
  "schema": 1,
  "stage": "short",
  "role": "primary",
  "authorization": "new-independent-nonpersonal-nonprotected",
  "freeze_sha256": "previously recorded recipe digest",
  "units": [
    {"unit":"u001", "samples":80000, "file_sha256":"...", "reference_sha256":"...", "pcm_f32le_sha256":"..."},
    {"unit":"u002", "samples":96000, "file_sha256":"...", "reference_sha256":"...", "pcm_f32le_sha256":"..."}
  ]
}
```

Use `role: development` only for a separate PRO run. Short: at least two independent, 2–60 s mono 16 kHz sessions. Soak: `stage: soak`, exactly **14,400,000** real samples per session. File and reference hashes cover exact bytes; PCM hash covers the little-endian float32 stream decoded by SoundFile. Reference JSON is an ordered array such as `[{"word":"example","end_sample":12500}]` with positive nondecreasing **exclusive** acoustic endpoints, never token times or inferred callback times. Use vetted annotations; do not represent approximate labels as exact.

A separate sender paces real 320-sample packets on the monotonic clock. The primary endpoint is the first line of the `on_tick` application callback minus the sender's `ready_ns` for the last required packet, including queueing and nonprinting ticks. The report also separates scheduled-sample availability, visible partial/commit callback receipts, service, prefill, drain, finalization, queue high water, late ticks (>80 ms), drops, setup, resets, captures, GPU memory and telemetry. The original client rejects dropped packets, gaps or unfinished streams. A failed trial saves the available reason and a known dropped count or `null`, never a presumed zero.

Committed-word delay is the receipt of the final committed part of the matched word minus its acoustic endpoint, **including model delay and drain**. The pinned scorer checks commit reconstruction, normalization, edit counts, omissions and timing coverage. Require ≥80% reference endpoint coverage and identical decoded IDs, text, stop, PCM and WER edits against `exact`; do not trade errors for speed. Four visits are summarized as per-tick and per-matched-word medians within speaker, then pooled. Paired intervals resample independent recordings, not words. The word/normalized-WER interval is conditional on the fastest observed word-latency control. The 900-second geometry with no early stop is one prefix, 11,242 live continuations and 17 drain decisions. A lone long session gives descriptive tails, not a speaker-population interval.
