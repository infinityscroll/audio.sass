"""Matched post-RoPE KV-update + attention benchmark (not end-to-end ASR)."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter_ns
import torch

from .evidence import dump, file_hash, identity, load, required
from .layout import BACKENDS, CONTROLS, LAYERS, PAST, Q, VARIANTS
from .runner import Arm, millis, sync
from .statistics import balance, describe, paired, SEED
from .tape import PREFIX, debug, synthetic

FILL = (PAST - PREFIX + Q - 1) // Q
SCOPE = "All layers: metadata, layout conversion, KV append/cache maintenance, attention, contiguous output, one cursor advance. Fixture delivery and RoPE excluded."


def choices(args):
    backends = args.backends or (["sdpa"] if args.device == "cpu" else list(BACKENDS))
    modes = args.modes or (["eager"] if args.device == "cpu" else ["graph"])
    settings = [
        (b, v, m)
        for b in backends
        for v in (VARIANTS[b] if args.sweep else VARIANTS[b][:1])
        for m in modes
    ]
    required(len(set(settings)) == len(settings), "duplicate settings")
    return [":".join(row) for row in settings]


def _config(label):
    backend, variant, mode = label.split(":")
    required(
        backend in BACKENDS and variant in VARIANTS[backend] and mode in ("graph", "eager"),
        "invalid timing configuration",
    )
    return backend, variant, mode


def summarize(plan, rows):
    """Fail on missing/duplicate trials rather than silently improving any denominator."""
    good = plan["setup"]
    requested = plan["requested"]
    failures = plan["failures"]
    ticks = plan["ticks"]
    n = plan["blocks"]
    required(n > 0 and ticks > 0 and 1 <= plan["layers"] <= LAYERS, "invalid dimensions")
    required(
        len(set(requested)) == len(requested)
        and not set(failures).intersection(good)
        and set(good).union(failures) == set(requested),
        "missing or ambiguous arm",
    )
    armed = [k for k in requested if k in good]
    order = balance(armed, n) if armed else []
    required(plan["order"] == order and len(rows) == n * len(good), "wrong paired schedule")
    grouped = {k: [] for k in good}
    for k, setup in good.items():
        b, v, m = _config(k)
        required(
            (setup["backend"], setup["variant"], setup["mode"]) == (b, v, m)
            and setup["captures"] == setup["setup_replays"] == int(m == "graph")
            and setup["gate"]["status"] == "PASS"
            and setup["setup_ms"] > 0
            and setup["gate"]["checkpoints"][-1]["tick"] == ticks,
            "unverified arm",
        )
        if b in ("cuda", "sass"):
            required(
                setup["native"] and len(setup["native"]["image_sha256"]) == 64,
                "native image identity missing",
            )
    for block, schedule in enumerate(order):
        for j, label in enumerate(schedule):
            r = rows[block * len(good) + j]
            required((r["block"], r["order"], r["arm"]) == (block, j, label), "unpaired timing")
            lat = r["latency_ms"]
            required(
                len(lat) == ticks
                and all(math.isfinite(t) and t > 0 for t in lat)
                and r["terminal_rows"] == PREFIX + Q * ticks
                and r["reset_ms"] >= 0,
                "incomplete or invalid raw timing",
            )
            grouped[label].append(lat)
    summary = {}
    for k, groups in grouped.items():
        cap = good[k]["capacity"]
        snapshot = {
            "fill": range(min(FILL, ticks)),
            "full": range(FILL, ticks),
            "all": range(ticks),
            "wrap": [i for i in range(ticks) if (PREFIX + i * Q) % cap == 0],
        }
        summary[k] = {
            phase: describe([g[i] for g in groups for i in indices])
            for phase, indices in snapshot.items()
        }
    key = "full" if ticks > FILL else "all"
    selected = {}
    for b in BACKENDS:
        labels = [a for a in grouped if _config(a)[0] == b]
        if labels:
            selected[b] = min(labels, key=lambda a: (summary[a][key]["p50"], a))
    missing = [b for b in BACKENDS if b not in selected]

    def comparisons(span):
        samples = {a: [group[span] for group in groups] for a, groups in grouped.items()}
        effects = {}
        if all(b in selected for b in CONTROLS):
            for candidate in ("cuda", "sass"):
                if candidate in selected:
                    effects[candidate] = paired(
                        samples, [selected[b] for b in CONTROLS], selected[candidate]
                    )
        if "sass" in selected and "cuda" in selected:
            effects["sass_vs_cuda"] = paired(samples, [selected["cuda"]], selected["sass"])
        return effects

    return dict(
        phase=plan["phase"],
        status="COMPLETE" if good and not failures else "INCOMPLETE",
        role=plan["identity"]["role"],
        timing_scope=SCOPE,
        timings_ms=summary,
        statistic="nearest-rank pooled per-tick quantiles; paired resampling unit = whole block",
        selected=selected,
        selection_slice=key,
        missing=missing,
        failures=failures,
        full_window_comparisons=comparisons(slice(FILL, None)) if ticks > FILL else {},
        fill_comparisons=comparisons(slice(FILL)),
        all_tick_comparisons=comparisons(slice(None)),
        release_qualified=False,
        warning="Microbenchmark only. No checkpoint, ASR or release gate is inferred from timing.",
    )


def audit(root):
    required(not (root / "failed.json").exists(), "failed run cannot be audited as complete")
    plan = load(root / "plan.json")
    raw = root / "ticks.jsonl"
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    result = summarize(plan, rows)
    result.update(plan_sha256=file_hash(root / "plan.json"), raw_sha256=file_hash(raw))
    return result


def verify(root):
    result = audit(root)
    required(result == load(root / "summary.json"), "summary or raw evidence changed")
    return result


def _settings(args, host):
    labels = choices(args)
    if args.phase == "pilot":
        return labels, None
    if args.phase == "development":
        required(args.pilot is not None and args.device == "cuda", "run a CUDA pilot first")
        pilot = verify(args.pilot)
        base = load(args.pilot / "plan.json")
        required(
            base["phase"] == "pilot"
            and host == base["identity"]
            and args.source == base["source"]
            and base["layers"] == LAYERS
            and all(k in pilot["timings_ms"] for k in labels),
            "need a matched successful pilot per arm",
        )
        return labels, file_hash(args.pilot / "summary.json")
    from .freeze import frozen

    required(
        args.frozen is not None
        and args.device == "cuda"
        and not args.sweep
        and not args.backends
        and not args.modes,
        "confirmation uses only --frozen settings",
    )
    spec = frozen(args.frozen, host)
    required(spec["source"] == args.source, "confirmation source drift")
    return list(spec["settings"].values()), file_hash(args.frozen)


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    host = identity(device)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
        torch.set_float32_matmul_precision("highest")
        torch.cuda.reset_peak_memory_stats()
    required(
        0 < args.ticks <= 1024 and 0 < args.blocks <= 60 and 1 <= args.layers <= LAYERS,
        "invalid working set",
    )
    if args.phase != "pilot":
        required(
            (args.layers, args.ticks, args.blocks) == (32, 480, 12),
            "development and confirmation require 32 layers, 480 ticks and 12 paired blocks",
        )
    if args.source == "vox-debug":
        required(args.layers == LAYERS and args.device == "cuda", "real tape requires full CUDA model")
    labels, parent_hash = _settings(args, host)
    t0 = perf_counter_ns()
    tape = (
        debug(args.ticks) if args.source == "vox-debug" else synthetic(device, args.layers, args.ticks)
    )
    sync(device)
    tape_ms = millis(t0)
    tape_sha = tape.digest()
    if args.phase == "confirmation":
        required(tape_sha == load(args.frozen)["fixture_sha256"], "matched fixture changed")
    plan = dict(
        schema=1,
        phase=args.phase,
        source=args.source,
        seed=SEED,
        identity=host,
        clock="CUDA events on owner stream" if args.device == "cuda" else "CPU perf_counter_ns",
        origin=tape.origin,
        fixture_sha256=tape_sha,
        preparation_ms=tape_ms,
        requested=labels,
        parent_sha256=parent_hash,
        layers=tape.layers,
        ticks=args.ticks,
        blocks=args.blocks,
        setup={},
        failures={},
    )
    arms = {}
    for label in labels:
        try:
            arm = Arm(tape, *_config(label))
            arm.setup["gate"] = arm.validate(tape)
            if args.phase == "confirmation":
                bound = load(args.frozen)["builds"][label]
                required(arm.setup["native"] == bound, "native build drift since freeze")
            plan["setup"][label] = arm.setup
            arms[label] = arm
        except Exception as exc:
            # Keep every rejected variant and missing dependency in the report.
            # Nothing is relabeled as another backend. A poisoned CUDA context
            # will abort the whole block, so no partial block can be selected.
            plan["failures"][label] = f"{type(exc).__name__}: {exc}"
        print(label, plan["failures"].get(label, "operator screen passed"), flush=True)
    plan["order"] = balance(list(arms), args.blocks) if arms else []
    dump(args.out / "plan.json", plan)
    with (args.out / "ticks.jsonl").open("x") as f:
        for block, order in enumerate(plan["order"]):
            for j, label in enumerate(order):
                row = dict(block=block, order=j, **arms[label].time(tape))
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
    result = audit(args.out)
    dump(args.out / "summary.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--phase", choices=("pilot", "development", "confirmation"), default="pilot")
    p.add_argument("--source", choices=("synthetic", "vox-debug"), default="synthetic")
    p.add_argument("--sweep", action="store_true", help="try every declared backend layout/variant")
    p.add_argument("--backends", nargs="+", choices=BACKENDS)
    p.add_argument("--modes", nargs="+", choices=("graph", "eager"))
    p.add_argument("--pilot", type=Path)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--blocks", type=int)
    p.add_argument("--layers", type=int, default=LAYERS)
    p.add_argument("--ticks", type=int)
    p.add_argument("--audit", action="store_true", help="offline raw-to-summary check")
    args = p.parse_args()
    if args.ticks is None:
        args.ticks = 8 if args.phase == "pilot" else 480
    if args.blocks is None:
        args.blocks = 1 if args.phase == "pilot" else 12
    if args.audit:
        summary = verify(args.out)
    else:
        if args.out.exists():
            p.error("output already exists")
        try:
            summary = run(args)
        except BaseException as exc:
            if args.out.is_dir():
                dump(
                    args.out / "failed.json",
                    dict(status="FAILED", error=f"{type(exc).__name__}: {exc}"),
                )
            raise
    print(
        json.dumps(
            {
                k: summary[k]
                for k in ("status", "role", "selected", "missing", "full_window_comparisons")
            },
            indent=2,
        )
    )
    if summary["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
