"""Six paired CUDA graphs on the original Voxtral debug tape; audit needs only CPU torch.

Run ``python -B -m experiments.ordered4.paired measure --build DIR --tile BASE
--variant v1 --out NEW`` from the checkout. Use trusted local builds only. A rebuilt
FlashAttention extension needs an independently pinned ``--fa-sha256``. Use
``audit --out NEW`` to reconstruct, optionally repeating the external pin.
"""

import argparse
from importlib.metadata import distribution
import json
import math
from pathlib import Path
import re
import sys
from time import perf_counter_ns

import torch
from audio_sass import controls
from audio_sass.compact import CompactCache, WIDTH
from audio_sass.evidence import (
    PRIMARY,
    PRO,
    REVISION,
    code_hash,
    dump,
    file_hash,
    identity,
    required,
)
from audio_sass.layout import D, DIRECT, H, LAYERS, PAST, Q, RING
from audio_sass.runner import Arm, millis, sync
from audio_sass.statistics import DRAWS, QUANTILES, SEED, balance, describe, paired
from audio_sass.tape import PREFIX, debug
from experiments.tile4 import bench as tile4
from experiments.tile4.native_trace import FA
from . import driver

HERE = Path(__file__).resolve().parent
BLOCKS, TICKS = 12, 480
TILE = tile4.TILES[-1]
COMPACT = "compact:chronological:graph"
# 1-based checkpoints of the shared Arm.validate, including both wrap sizes.
CHECKS = [1, 2, 148, 149, 150, 151, 153, 154, 155, 217, 218, 219, 345, 346, 347, 473, 474, 475, 480]
TILE_IMAGE = "c3948b8f1b3d96bccf7b9505271bbae9a262a038e2ba241464e3ce1b27e90da9"
TILE_TEXT = {
    "part8": "9baad269878a3b92b5d2ee3c2a3d5b9419c6e8833a6912df1cdf98deb2ea62ff",
    "finish8": "6deea26daec61b1bd8e4467c0f366cc8db3407cfd8b45b9564b37159ed28f8bd",
}
SCOPE = (
    "CUDA-event ms per 32-layer graph tick, batch 1 BF16. Includes metadata, KV append, "
    "attention, workspace, output layout and cursor; excludes fixture copy, reset, RoPE, "
    "projections and decoder. Operator diagnostics only, not model-state parity or ASR speed."
)


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _parse(text):
    def unique(pairs):
        obj = dict(pairs)
        required(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    def finite(token):
        value = float(token)
        required(math.isfinite(value), "nonfinite number")
        return value

    return json.loads(text, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)


def _same(a, b):
    # Reject bools in place of 0/1 and float-valued counts.
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(
        b, sort_keys=True, allow_nan=False
    )


def _design(variant):
    required(isinstance(variant, str), "variant must be a string")
    labels = [*tile4.CONTROLS, TILE, COMPACT, f"ordered4:{variant}:graph"]
    return dict(
        schema=1,
        variant=variant,
        labels=labels,
        order=balance(labels, BLOCKS),
        source="vox-debug",
        origin="Voxtral fused, debug PCM, cyclic, 480 ms",
        mode="graph",
        vox_revision=REVISION,
        tape_sha256=tile4.OLD_TAPE,
        layers=LAYERS,
        dtype="bfloat16",
        prefix=PREFIX,
        row_shape=[Q, H, D],
        ticks=TICKS,
        fill=tile4.FILL,
        blocks=BLOCKS,
        seed=SEED,
        draws=DRAWS,
        scope=SCOPE,
        runner_sha256=file_hash(__file__),
        driver_sha256=file_hash(driver.__file__),
        ordered_source_sha256=file_hash(driver.SOURCE),
        tile_runner_sha256=file_hash(tile4.__file__),
    )


def _control(host, pin):
    """Bind the installed extension, not just a version or source checkout."""
    external = host["external_sha256"]
    libs = [name for name in external if name.startswith("flash_attn_2_cuda.")]
    sources = controls._SOURCE_SHA256["flash-attn"]
    required(
        _sha(pin)
        and str(host["packages"].get("flash-attn")).split("+")[0] == "2.8.4"
        and external.get("flash_attn_interface.py") == sources["flash_attn/flash_attn_interface.py"]
        and len(libs) == 1
        and Path(libs[0]).name == libs[0]
        and libs[0].endswith(".so")
        and external[libs[0]] == pin,
        "wrong installed FlashAttention source or extension",
    )
    return dict(library=libs[0], loaded_sha256=pin, sources=sources)


def _loaded_control(host, pin):
    binding = _control(host, pin)
    controls._require("flash-attn", "2.8.4")  # also verifies imported frontend origins
    module = sys.modules.get("flash_attn_2_cuda")
    required(module is not None, "FlashAttention did not load the CUDA extension")
    actual = Path(module.__file__)
    dist = distribution("flash-attn")
    files = [path for path in dist.files or () if path.name == binding["library"]]
    required(
        len(files) == 1 and actual.resolve() == Path(dist.locate_file(files[0])).resolve(),
        "shadowed FlashAttention extension",
    )
    binding["loaded_sha256"] = file_hash(actual)
    required(binding["loaded_sha256"] == pin, "wrong loaded FlashAttention extension")
    return binding


class CacheArm(Arm):
    """Adapt the two unregistered caches to Arm's validation and timed replay."""

    def __init__(self, tape, name, cls, **args):
        self.name, self.mode, self.device = name, "graph", tape.inputs.device
        sync(self.device)
        start = perf_counter_ns()
        self.cache = cache = cls(device=self.device, layers=tape.layers, **args)
        self.x = tape.inputs[0].clone()
        cache.reset(tape.prefix)
        side = torch.cuda.Stream(device=self.device)
        with cache.capture_stream(side):
            for _ in range(3):
                cache.run(self.x)
            side.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                self.captured = cache.run(self.x)
            self.graph.replay()
        self.check_clock(4)
        self.events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in tape.inputs
        ]
        for a, b in self.events:
            a.record()
            b.record()
        sync(self.device)
        work = cache._paged.work if name == COMPACT else cache.work
        self.setup = dict(
            captures=1,
            setup_replays=1,
            setup_ms=millis(start),
            capacity=cache.capacity,
            native=cache.native,
            work_bytes=work.nbytes,
            ring_bytes=cache.kv.nbytes,
        )


def _byte_errors(a, b):
    # Floating comparison would equate +0 and -0.
    required(a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16, "wrong BF16 layout")
    return torch.count_nonzero(a.view(torch.uint8) != b.view(torch.uint8))


def _retained_errors(a, b, seen):
    # Compare chronological KV without host cursor reads or a full-cache gather.
    # Split at *either* wrap and ignore expired slots in the two physical rings.
    first, errors = max(0, seen - PAST), 0
    while first < seen:
        i, j = first % a.size(-2), first % b.size(-2)
        n = min(seen - first, a.size(-2) - i, b.size(-2) - j)
        errors = errors + _byte_errors(a[..., i : i + n, :], b[..., j : j + n, :])
        first += n
    return errors


def _receipt(counts, layers=LAYERS):
    retained = sum(min(PAST, PREFIX + i * Q) for i in range(1, len(counts) + 1))
    bad = next((i for i, row in enumerate(counts, 1) if any(row)), None)
    return dict(
        status="PASS" if bad is None else "FAIL",
        reference=COMPACT,
        ticks=len(counts),
        output_bytes=len(counts) * layers * Q * H * D * 2,
        retained_kv_bytes=4 * layers * H * D * retained,
        columns=[
            "output_byte_mismatches",
            "retained_kv_byte_mismatches",
            "nonfinite_outputs",
            "wrong_cursor_values",
        ],
        per_tick=counts,
        first_bad_tick=bad,
    )


def _exact(tape, reference, candidate):
    """One separate, untimed pass. Only the small counter matrix comes back."""
    for arm in (reference, candidate):
        cache = arm.cache
        required(cache.kv.shape == (tape.layers, 2, H, cache.capacity, D), "need head-major rings")
        cache.reset(tape.prefix)
    device = tape.inputs.device
    nticks = len(tape.inputs)
    counts = torch.empty((nticks, 4), device=device, dtype=torch.int64)
    cursors = torch.arange(PREFIX + Q, PREFIX + Q * (nticks + 1), device=device).view(-1, 1, Q)
    for t, row in enumerate(tape.inputs):
        reference.x.copy_(row)
        candidate.x.copy_(row)
        a = torch.stack(tuple(reference.submit()))
        b = torch.stack(tuple(candidate.submit()))
        seen = PREFIX + (t + 1) * Q
        counts[t, 0] = _byte_errors(a, b)
        counts[t, 1] = _retained_errors(reference.cache.kv, candidate.cache.kv, seen)
        counts[t, 2] = (~torch.isfinite(a)).sum() + (~torch.isfinite(b)).sum()
        counts[t, 3] = sum(
            (arm.cache.positions != cursors[t]).sum() for arm in (reference, candidate)
        )
    return _receipt(counts.tolist(), tape.layers)


def _positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def _screen(gate):
    checkpoints = gate["checkpoints"]
    required(
        gate["status"] == "PASS"
        and gate["positions"] == "device"
        and gate["kv"] == "finite BF16 bit equality at checkpoints"
        and gate["numerical"]
        == "vs explicit FP32 then BF16; atol=.016 rtol=.02; operator screening only"
        and _same([c["tick"] for c in checkpoints], CHECKS),
        "missing Arm.validate screen",
    )
    for c in checkpoints:
        maxima = c["layer_maxima"]
        required(
            _same(c["elements"], LAYERS * Q * H * D)
            and type(c["bit_mismatches"]) is int
            and 0 <= c["bit_mismatches"] <= c["elements"]
            and set(maxima) == {"max_abs", "rms", "relative_l2"}
            and all(
                type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in maxima.values()
            )
            and maxima["rms"] <= maxima["max_abs"],
            "invalid numerical checkpoint",
        )


def _check_plan(plan, pin=None):
    design = _design(plan["variant"])
    labels = design["labels"]
    required(_same({k: plan[k] for k in design}, design), "changed study design or code")
    host = plan["identity"]
    role = {PRIMARY: "primary", PRO: "development"}.get(host["device"], "other-gpu")
    required(
        host["role"] == role
        and host["capability"] == [12, 0]
        and all(host[k] for k in ("device", "driver", "cuda", "torch", "python"))
        and host["code_sha256"] == code_hash(),
        "wrong SM or package",
    )
    required(pin is None or plan["fa_sha256"] == pin, "wrong external pin")
    required(plan["flash_attn"] == _control(host, plan["fa_sha256"]), "wrong loaded FlashAttention")
    setup = plan["setup"]
    required(set(setup) == set(labels), "wrong arms")
    for name, s in setup.items():
        cap, native = s["capacity"], s["native"]
        required(
            s["mode"] == "graph"
            and _same([s["captures"], s["setup_replays"]], [1, 1])
            and _positive(s["setup_ms"])
            and type(cap) is int
            and cap >= WIDTH
            and s["ring_bytes"] == LAYERS * 2 * H * cap * D * 2,
            "wrong graph setup",
        )
        _screen(s["gate"])
        if name in tile4.CONTROLS:
            required(
                [s["backend"], s["variant"], s["mode"]] == name.split(":")
                and native is None
                and cap == controls.FlashAttention.capacity
                and s["one_time_plans"] == s["recurring_host_plans"] == 0
                and _positive(s["capture_ms"]),
                "wrong FA2 graph",
            )
        elif name == TILE:
            required(
                cap == DIRECT
                and s["partial_bytes"] == 202752
                and native["image_sha256"] == TILE_IMAGE
                and native["source_sha256"] == file_hash(tile4.HERE / "tile4.cu")
                and all(native["functions"][k]["text_sha256"] == v for k, v in TILE_TEXT.items()),
                "not the original Tile4 warp8 code",
            )
        elif name == COMPACT:
            required(
                native is None and cap == RING and s["work_bytes"] == 4 * H * WIDTH * D,
                "not Compact",
            )
        else:
            variant = plan["variant"]
            required(
                cap == DIRECT
                and s["work_bytes"] == 4 * math.prod(driver.WORK)
                and isinstance(native, dict)
                and variant in driver.VARIANTS
                and native["selected"] == variant
                and _same(native["kernels"], driver.VARIANTS[variant])
                and native["source_sha256"] == design["ordered_source_sha256"]
                and _sha(native["image_sha256"])
                and native["image_sha256"] == plan["ordered_image_sha256"]
                and native["flags"] == driver.FLAGS
                and set(native["functions"]) == set(driver.SYMBOLS)
                and all(
                    _sha(fn["text_sha256"]) and type(fn["words"]) is int and fn["words"] > 0
                    for fn in native["functions"].values()
                ),
                "missing or inconsistent ordered build",
            )
    required(
        _same(plan["exact"], _receipt([[0] * 4] * TICKS)), "ordered vs Compact failed or incomplete"
    )
    required(
        _same(setup[labels[-1]]["gate"], setup[COMPACT]["gate"]), "different validated outputs"
    )


def _samples(folder, plan):
    grouped = {k: [] for k in plan["labels"]}
    with (folder / "ticks.jsonl").open(encoding="utf-8") as stream:
        for block, order in enumerate(plan["order"]):
            for slot, name in enumerate(order):
                row = _parse(stream.readline())
                times = row["latency_ms"]
                required(
                    _same([row["block"], row["order"], row["arm"]], [block, slot, name])
                    and _same(row["terminal_rows"], PREFIX + TICKS * Q)
                    and _positive(row["reset_ms"])
                    and _positive(row["wall_with_fixture_ms"])
                    and isinstance(times, list)
                    and len(times) == TICKS
                    and all(map(_positive, times)),
                    "incomplete or unpaired timing",
                )
                memory = row["memory_bytes"]
                required(
                    set(memory)
                    == {"device_used", "allocated", "reserved", "peak_allocated", "peak_reserved"}
                    and all(type(n) is int and n >= 0 for n in memory.values()),
                    "invalid memory counters",
                )
                grouped[name].append(times)
        required(not stream.read(), "extra timing rows")
    return grouped


def summarize(folder, pin=None):
    plan = _parse((folder / "plan.json").read_text())
    _check_plan(plan, pin)
    samples = _samples(folder, plan)
    candidate = plan["labels"][-1]
    metrics = {}
    for phase, span in (
        ("fill", slice(tile4.FILL)),
        ("full", slice(tile4.FILL, None)),
        ("all", slice(None)),
    ):
        groups = {k: [row[span] for row in blocks] for k, blocks in samples.items()}
        stats = dict(
            timings={k: describe([x for row in rows for x in row]) for k, rows in groups.items()}
        )
        for key, refs in (
            ("against_fa", tile4.CONTROLS),
            ("against_tile4", [TILE]),
            ("against_compact", [COMPACT]),
        ):
            stats[key] = {f"p{p}": paired(groups, list(refs), candidate, p) for p in QUANTILES}
        metrics[phase] = stats
    return dict(
        status="COMPLETE",
        scope=SCOPE,
        device=plan["identity"]["device"],
        role=plan["identity"]["role"],
        candidate=candidate,
        fa_sha256=plan["fa_sha256"],
        observations=BLOCKS * TICKS * len(samples),
        statistic="Pooled nearest rank. Paired resampling of 12 whole blocks; fastest FA2 split reselected per draw.",
        release_qualified=False,
        metrics=metrics,
        plan_sha256=file_hash(folder / "plan.json"),
        ticks_sha256=file_hash(folder / "ticks.jsonl"),
    )


def _manifest(folder):
    names = ("plan.json", "ticks.jsonl", "summary.json")
    return dict(sha256={name: file_hash(folder / name) for name in names})


def audit(folder, pin=None):
    entries = list(folder.iterdir())
    required(
        all(not f.is_symlink() and f.is_file() for f in entries)
        and {f.name for f in entries}
        == {"plan.json", "ticks.jsonl", "summary.json", "manifest.json"},
        "wrong receipt set",
    )
    required(_parse((folder / "manifest.json").read_text()) == _manifest(folder), "changed receipt")
    summary = _parse((folder / "summary.json").read_text())
    rebuilt = summarize(folder, pin)
    required(_same(summary, rebuilt), "summary reconstruction failed")
    return rebuilt


@torch.inference_mode()
def measure(args):
    required(args.variant in driver.VARIANTS, "unknown Ordered4 variant")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    torch.cuda.init()
    torch.cuda.set_device(0)
    torch.empty(1, device="cuda")  # materialize the primary context before cuModuleLoadData
    host = identity(torch.device("cuda"))
    plan = _design(args.variant)
    plan.update(
        identity=host,
        fa_sha256=args.fa_sha256,
        flash_attn=_loaded_control(host, args.fa_sha256),
        ordered_image_sha256=file_hash(args.build / "ordered.cubin"),
        setup={},
    )
    required(file_hash(args.tile / "tile4.cubin") == TILE_IMAGE, "wrong original Tile4 image")
    original, mod = tile4.Module(args.tile), driver.Module(args.build)
    tape = debug(TICKS)  # calls pinned_vox and records real layer-distinct post-RoPE inputs
    required(
        tape.origin == plan["origin"]
        and tape.inputs.shape == (TICKS, LAYERS, 3, Q, H, D)
        and tape.inputs.dtype == tape.prefix.dtype == torch.bfloat16
        and tape.digest() == tile4.OLD_TAPE,
        "wrong Voxtral tape",
    )
    arms, handles = {}, {}
    candidate = plan["labels"][-1]
    for name in plan["labels"]:
        if name in tile4.CONTROLS:
            arm = Arm(tape, *name.split(":"))
        elif name == TILE:
            arm = tile4.TileArm(tape, original, 8)
        elif name == COMPACT:
            arm = CacheArm(tape, name, CompactCache)
        else:
            arm = CacheArm(tape, name, driver.OrderedCache, module=mod, variant=args.variant)
        handles[name] = arm.graph.raw_cuda_graph_exec()
        required(
            arm.name == name
            and arm.mode == "graph"
            and handles[name]
            and len(arm.captured) == LAYERS
            and all(
                y.shape == (Q, H, D) and y.dtype == torch.bfloat16 and y.is_contiguous()
                for y in arm.captured
            ),
            "missing captured outputs",
        )
        arms[name] = arm
        plan["setup"][name] = dict(arm.setup, mode=arm.mode, gate=arm.validate(tape))
        print(json.dumps(name), "operator screen passed", flush=True)
    required(len(set(handles.values())) == len(arms), "shared graph executable")
    plan["exact"] = _exact(tape, arms[COMPACT], arms[candidate])
    dump(args.out / "plan.json", plan)  # retain failures; do not time a failed candidate
    _check_plan(plan, args.fa_sha256)
    with (args.out / "ticks.jsonl").open("x", encoding="utf-8") as stream:
        for block, order in enumerate(plan["order"]):
            for slot, name in enumerate(order):
                row = dict(block=block, order=slot, **arms[name].time(tape))
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    required(
        all(a.graph.raw_cuda_graph_exec() == handles[k] for k, a in arms.items()),
        "recaptured graph",
    )
    summary = summarize(args.out, args.fa_sha256)
    dump(args.out / "summary.json", summary)
    dump(args.out / "manifest.json", _manifest(args.out))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("measure")
    run.add_argument("--build", type=Path, required=True)
    run.add_argument("--tile", type=Path, required=True)
    run.add_argument("--variant", required=True)
    for sub, default in ((run, FA), (actions.add_parser("audit"), None)):
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--fa-sha256", default=default)
    args = parser.parse_args()
    if args.fa_sha256 is not None and not _sha(args.fa_sha256):
        parser.error("--fa-sha256 needs 64 lowercase hexadecimal digits")
    if args.action == "audit":
        result = audit(args.out, args.fa_sha256)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        try:
            result = measure(args)
        except BaseException as exc:
            dump(args.out / "failed.json", dict(status="FAIL", error=type(exc).__name__))
            raise
    print(json.dumps({k: v["p50"] for k, v in result["metrics"]["full"]["timings"].items()}))


if __name__ == "__main__":
    main()
