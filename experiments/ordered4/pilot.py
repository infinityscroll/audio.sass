"""Choose among compiled Ordered4 programs using synthetic inputs only.

No model, FlashAttention or prior benchmark needed. First require literal BF16
agreement with dynamic-width SDPA, including the two-layer own-cache chain.
Select by median full-window time on a separate 32-layer random workload.
"""

import argparse
from pathlib import Path
from statistics import median

import torch
from torch.nn.functional import scaled_dot_product_attention

from audio_sass.cache import AttentionCache
from audio_sass.evidence import dump, file_hash, identity, required
from audio_sass.layout import DIRECT, D, H, Q, LAYERS, PAST, SCALE
from audio_sass.oracle import errors, same_bits
from audio_sass.tape import synthetic
from .driver import Module, OrderedCache, VARIANTS
from .paired import CacheArm, _byte_errors, _retained_errors

ROWS = (
    0,
    1,
    27,
    28,
    29,
    31,
    59,
    60,
    61,
    62,
    63,
    64,
    156,
    732,
    733,
    748,
    749,
    752,
    1022,
    1024,
    45000,
    524284,
)
TICKS = 480
PILOT = 256
FILL = 149
SEEDS = (9302, 9303)


def reference(q, k, v):
    # [time,head,dim], including four appended rows. No padding, ring or splits.
    n = len(k)
    col = torch.arange(n, device=q.device)
    left = col[-Q:, None] - PAST
    keep = (col >= left) & (col <= col[-Q:, None])
    x = [a.transpose(0, 1).unsqueeze(0) for a in (q, k, v)]
    return (
        scaled_dot_product_attention(*x, attn_mask=keep[None, None], scale=SCALE)[0]
        .transpose(0, 1)
        .contiguous()
    )


def boundary(cache, n, generator, amplitude):
    length = min(PAST, n)
    device = cache.device
    q = (torch.randn(Q, H, D, device=device, generator=generator) * amplitude).bfloat16()
    k, v = torch.randn(2, length + Q, H, D, device=device, generator=generator).bfloat16()
    ref = reference(q, k, v)
    cache.reset()
    cache.positions.add_(n)
    ring = cache.kv[0]
    # Nonzero sentinels make accidental contributions from excluded slots visible.
    ring.fill_(19)
    slots = torch.arange(n - length, n + Q, device=device).remainder(DIRECT)
    for row, x in zip(ring, (k, v)):
        row.index_copy_(1, slots[:-Q], x[:-Q].transpose(0, 1))
    expected = ring.clone()
    for row, x in zip(expected, (k, v)):
        row.index_copy_(1, slots[-Q:], x[-Q:].transpose(0, 1))
    with cache.tick() as tick:
        y = tick(0, q, k[-Q:], v[-Q:])
    required(same_bits(ring, expected), "incorrect ring write or clobbered history")
    required(cache.positions.tolist() == [list(range(n + Q, n + Q * 2))], "bad cursor")
    result = dict(n=n, amplitude=amplitude, **errors(y, ref))
    if result["bit_mismatches"]:
        i = tuple((y.view(torch.int16) != ref.view(torch.int16)).nonzero()[0].tolist())
        result.update(index=i, observed=y[i].item(), reference=ref[i].item())
    return result


def chain(tape, variant, module):
    a = AttentionCache(device=tape.inputs.device, layers=tape.layers, backend="exact")
    arm = CacheArm(tape, f"ordered4:{variant}:graph", OrderedCache, variant=variant, module=module)
    b = arm.cache
    handle = arm.graph.raw_cuda_graph_exec()
    for cache in (a, b):
        cache.reset(tape.prefix)
    counts = torch.empty((len(tape.inputs), 3), device=b.device, dtype=torch.long)
    # Avoid holding a full copy of either chain. Check all intermediate results.
    for i, row in enumerate(tape.inputs):
        arm.x.copy_(row)
        ref = torch.stack(a.run(row))
        val = torch.stack(arm.submit())
        counts[i, 0] = _byte_errors(ref, val)
        counts[i, 1] = _retained_errors(a.kv, b.kv, tape.prefix.shape[-2] + Q * (i + 1))
        counts[i, 2] = (~torch.isfinite(ref)).sum() + (~torch.isfinite(val)).sum()
    arm.check_clock(len(tape.inputs))
    required(handle and handle == arm.graph.raw_cuda_graph_exec(), "recaptured graph")
    events = [(t + 1, *row) for t, row in enumerate(counts.tolist()) if any(row)]
    return dict(
        mismatch_ticks=len(events),
        first_mismatches=events[:8],
        totals=counts.sum(0).tolist(),
        columns=["output_byte_mismatches", "retained_kv_byte_mismatches", "nonfinite_outputs"],
        layers=tape.layers,
        ticks=len(tape.inputs),
        output_elements=tape.inputs.numel() // 3,
    )


def winner(arms, timings):
    required(bool(arms) and set(arms) == set(timings), "incomplete pilot")
    medians = {}
    for k, blocks in timings.items():
        required(
            len(blocks) == 6 and all(len(b) == PILOT for b in blocks), "wrong number of timings"
        )
        required(all(0 < x < float("inf") for b in blocks for x in b), "invalid device time")
        medians[k] = median(x for b in blocks for x in b[FILL:])
    return min(arms, key=lambda k: (medians[k], k)), medians


@torch.inference_mode()
def run(directory, out):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    module = Module(directory)
    tape = synthetic(torch.device("cuda"), 2, TICKS, SEEDS[0])
    doc = dict(
        identity=identity(tape.inputs.device),
        build=module.build,
        source_sha256=file_hash(__file__),
        chain_tape=tape.digest(),
        candidates={},
        winner=None,
        selection="Lowest pooled full-window p50 in six synthetic visits among programs with zero discrepancies. Tie: label.",
    )
    eligible = []
    for v in VARIANTS:
        gen = torch.Generator(device="cuda").manual_seed(149)
        cache = OrderedCache(device="cuda", module=module, layers=1, variant=v)
        rows = [boundary(cache, n, gen, a) for a in (1, 4) for n in ROWS]
        detail = doc["candidates"][v] = dict(boundary=rows)
        misses = sum(x["bit_mismatches"] for x in rows)
        if not misses:
            detail["chain"] = chain(tape, v, module)
            misses += detail["chain"]["mismatch_ticks"]
        if not misses:
            eligible.append(v)
        dump(out / (v + ".json"), detail)
        print(
            v,
            "boundary mismatches",
            sum(x["bit_mismatches"] for x in rows),
            "chain",
            detail.get("chain"),
            flush=True,
        )
    if not eligible:
        dump(out / "pilot.json", doc)
        raise ValueError("no matching program; stop before timing")
    tape = synthetic(torch.device("cuda"), LAYERS, PILOT, SEEDS[1])
    doc.update(timing_tape=tape.digest(), blocks=[], latency_ms={v: [] for v in eligible})
    arms = {
        v: CacheArm(tape, f"ordered4:{v}:graph", OrderedCache, variant=v, module=module)
        for v in eligible
    }
    for arm in arms.values():
        arm.time(tape)  # untimed by the selection rule
    for i in range(6):
        shift = i % len(eligible)
        order = eligible[shift:] + eligible[:shift]
        if len(eligible) == 3 and i >= 3:
            order = order[::-1]
        doc["blocks"].append(order)
        for key in order:
            doc["latency_ms"][key].append(arms[key].time(tape)["latency_ms"])
    doc["winner"], doc["full_p50_ms"] = winner(eligible, doc["latency_ms"])
    dump(out / "pilot.json", doc)
    print("selection", doc["winner"], doc["full_p50_ms"], flush=True)


if __name__ == "__main__":
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("--build", type=Path, required=True)
    parse.add_argument("--out", type=Path, required=True)
    args = parse.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.build, args.out)
