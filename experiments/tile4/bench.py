"""Independent post-confirmation diagnostic. Does not alter the five-arm trial or the wheel."""

import argparse
import ctypes as C
import json
import math
from pathlib import Path
import subprocess
from time import perf_counter_ns

import torch
from audio_sass.build import text_section, digest
from audio_sass.cache import AttentionCache
from audio_sass.evidence import dump, file_hash, identity, required, load
from audio_sass.layout import Q, D, H
from audio_sass.runner import Arm
from audio_sass.statistics import balance, paired, describe
from audio_sass.tape import synthetic, debug, PREFIX

HERE = Path(__file__).resolve().parent
FILL = 149
OLD_TAPE = "033005ced6eb3d742f6dab457659d4552b209ee4f54c24372baefe0ac34863b6"
CONTROLS = ("flash_attn:auto:graph", "flash_attn:split1:graph", "flash_attn:split4:graph")
TILES = ("tile4:warp4:graph", "tile4:warp8:graph")
ALL = (*CONTROLS, "cuda:unroll2:graph", "sass:paired:graph", *TILES)


def checked(status):
    if status:
        raise RuntimeError(f"CUDA driver status {status}")


class Module:
    def __init__(self, folder):
        required(
            torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0),
            "need one SM120",
        )
        raw = (folder / "tile4.cubin").read_bytes()
        build = load(folder / "build.json")
        required(
            build["image_sha256"] == digest(raw)
            and build["source_sha256"] == file_hash(HERE / "tile4.cu"),
            "changed image or source",
        )
        self.image = C.create_string_buffer(raw)
        self.api = api = C.CDLL("libcuda.so.1")
        self.module = m = C.c_void_p()
        checked(api.cuModuleLoadData(C.byref(m), self.image))
        self.functions = {}
        for symbol in ("part4", "part8", "finish4", "finish8"):
            code = text_section(raw, symbol)
            required(
                build["functions"][symbol]["text_sha256"] == digest(code), "changed code section"
            )
            fn = C.c_void_p()
            checked(api.cuModuleGetFunction(C.byref(fn), m, symbol.encode()))
            self.functions[symbol] = fn
        api.cuLaunchKernel.argtypes = [
            C.c_void_p,
            *([C.c_uint] * 7),
            C.c_void_p,
            C.POINTER(C.c_void_p),
            C.c_void_p,
        ]
        self.build = build

    def launch(self, symbol, grid, threads, stream, *tensors):
        ptrs = [C.c_void_p(x.data_ptr()) for x in tensors]
        params = (C.c_void_p * len(ptrs))(*(C.cast(C.byref(p), C.c_void_p) for p in ptrs))
        checked(
            self.api.cuLaunchKernel(
                self.functions[symbol],
                grid,
                1,
                1,
                threads,
                1,
                1,
                0,
                stream.cuda_stream,
                params,
                None,
            )
        )


class Tile(AttentionCache):
    """One reusable partial buffer on the owner stream; no device or global timer in the kernel."""

    def __init__(self, tape, module, warps):
        super().__init__(device=tape.inputs.device, backend="sdpa", layers=tape.layers)
        required(warps in (4, 8), "unsupported warp count")
        self.module = module
        self.warps = warps
        self.splits = 48 // warps
        self.capacity = 1024
        self.kv = torch.zeros(
            (self.layers, 2, H, self.capacity, D), device=self.device, dtype=torch.bfloat16
        )
        self.scratch = torch.empty(
            H * self.splits * Q * (D + 2), device=self.device, dtype=torch.float32
        )
        self.out = torch.empty((self.layers, Q, H, D), device=self.device, dtype=torch.bfloat16)

    def run(self, x):
        required(
            x.shape == (self.layers, 3, Q, H, D)
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.device == self.device
            and x.data_ptr() % 16 == 0,
            "bad input",
        )
        stream = torch.cuda.current_stream()
        with self._exclusive():
            for i, row in enumerate(x):
                q, k, v = row.unbind()
                self.module.launch(
                    "part" + str(self.warps),
                    H * self.splits,
                    32 * self.warps,
                    stream,
                    self.scratch,
                    q,
                    k,
                    v,
                    self.kv[i],
                    self.positions,
                )
                self.module.launch(
                    "finish" + str(self.warps), H * Q, D, stream, self.out[i], self.scratch
                )
            self.positions.add_(Q)
        return self.out.unbind()


class TileArm(Arm):
    def __init__(self, tape, mod, warps):
        start = perf_counter_ns()
        self.name = f"tile4:warp{warps}:graph"
        self.mode = "graph"
        self.device = tape.inputs.device
        self.x = tape.inputs[0].clone()
        cache = self.cache = Tile(tape, mod, warps)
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
        torch.cuda.synchronize()
        self.setup = dict(
            captures=1,
            setup_replays=1,
            capacity=cache.capacity,
            setup_ms=(perf_counter_ns() - start) / 1e6,
            native=mod.build,
            partial_bytes=cache.scratch.nbytes,
            ring_bytes=cache.kv.nbytes,
        )


def build(folder):
    folder.mkdir(parents=True, exist_ok=False)
    source = HERE / "tile4.cu"
    elf = folder / "tile4.cubin"
    flags = ["-std=c++17", "--cubin", "-arch=sm_120", "-O3", "-Xptxas=-v"]
    subprocess.run(["nvcc", *flags, str(source), "-o", str(elf)], check=True)
    listing = subprocess.check_output(["cuobjdump", "--dump-sass", str(elf)], text=True)
    (folder / "tile4.sass").write_text(listing)
    required(
        all(w in listing for w in ("HMMA.16816.F32.BF16", "LDGSTS", "LDSM")),
        "wrong native lowering",
    )
    raw = elf.read_bytes()
    funcs = {}
    for name in ("part4", "part8", "finish4", "finish8"):
        section = text_section(raw, name)
        funcs[name] = dict(text_sha256=digest(section), words=len(section) // 16)
    dump(
        folder / "build.json",
        dict(
            functions=funcs, flags=flags, source_sha256=file_hash(source), image_sha256=digest(raw)
        ),
    )


@torch.inference_mode()
def exercise(mod):
    from audio_sass.oracle import chronological, same_bits, errors

    tape = synthetic(torch.device("cuda"), 1, 1)
    generator = torch.Generator(device="cuda").manual_seed(616)
    checks = []
    for w in (4, 8):
        c = Tile(tape, mod, w)
        for n in (0, 1, 31, 156, 748, 749, 752, 1022, 1024, 45000, 524284):
            size = min(n, 749)
            prev = torch.randn(2, size, H, D, device="cuda", generator=generator).bfloat16()
            c.kv.fill_(float("nan"))
            c.kv[0, :, :, torch.arange(n - size, n, device="cuda") % 1024] = prev.transpose(1, 2)
            c.positions.copy_(torch.arange(n, n + 4, device="cuda")[None])
            x = torch.randn(1, 3, Q, H, D, device="cuda", generator=generator).bfloat16()
            (y,) = c.run(x)
            q, k, v = x[0]
            ref = chronological(q, *prev, k, v)
            stats = errors(y, ref)
            print(w, n, stats["max_abs"], stats["relative_l2"], flush=True)
            torch.testing.assert_close(y.float(), ref.float(), atol=0.016, rtol=0.02)
            for actual, old, new in zip(c.ordered(0), prev, (k, v), strict=True):
                required(
                    same_bits(actual, torch.cat((old, new))[-749:].transpose(0, 1)[None]),
                    "KV mismatch",
                )
            checks.append(dict(warps=w, seen=n, **stats))
    return checks


def summarize(folder):
    plan = load(folder / "plan.json")
    order = balance(list(ALL), 12)
    required(
        plan["order"] == order and plan["labels"] == list(ALL) and set(plan["setup"]) == set(ALL),
        "incomplete config",
    )
    samples = {k: [] for k in ALL}
    with (folder / "ticks.jsonl").open() as stream:
        for ix, row in enumerate(order):
            for j, k in enumerate(row):
                x = json.loads(next(stream))
                times = x["latency_ms"]
                required(
                    (x["block"], x["order"], x["arm"]) == (ix, j, k)
                    and len(times) == 480
                    and all(math.isfinite(t) and t > 0 for t in times)
                    and x["terminal_rows"] == 2076,
                    "timing drift",
                )
                samples[k].append(times)
        required(not stream.read(), "extra timing")
    metrics = {}
    for label, span in [
        ("fill", slice(0, FILL)),
        ("full", slice(FILL, None)),
        ("all", slice(None)),
    ]:
        groups = {k: [r[span] for r in rows] for k, rows in samples.items()}
        metrics[label] = dict(
            timings={k: describe([v for r in rows for v in r]) for k, rows in groups.items()},
            against_fa={k: paired(groups, list(CONTROLS), k) for k in TILES},
        )
    return dict(
        plan_sha256=file_hash(folder / "plan.json"),
        ticks_sha256=file_hash(folder / "ticks.jsonl"),
        metrics=metrics,
        scope="New design feasibility check only. Real or synthetic inputs as recorded. Not a full external or model parity gate.",
    )


@torch.inference_mode()
def run(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    torch.cuda.init()
    # Materialize the primary context before the first explicit driver module load.
    torch.cuda.set_device(0)
    torch.empty(1, device="cuda")
    mod = Module(a.build)
    a.out.mkdir(parents=True, exist_ok=False)
    if a.action == "smoke":
        checks = exercise(mod)
        tape = synthetic(torch.device("cuda"), 2, 480)
        records = {w: TileArm(tape, mod, w).validate(tape) for w in (4, 8)}
        dump(
            a.out / "smoke.json",
            dict(
                status="PASS",
                checks=checks,
                graph=records,
                build=mod.build,
                identity=identity(torch.device("cuda")),
            ),
        )
        return
    warm = load(a.prior / "smoke.json")
    host = identity(torch.device("cuda"))
    required(
        warm["build"] == mod.build and warm["status"] == "PASS" and warm["identity"] == host,
        "missing matching smoke",
    )
    tape = debug(480) if a.source == "vox-debug" else synthetic(torch.device("cuda"), 32, 480)
    fixture = tape.digest()
    if a.source == "vox-debug":
        required(fixture == OLD_TAPE, "not the original fixture")
    labels = list(ALL)
    arms = {}
    order = balance(labels, 12)
    plan = dict(
        identity=host,
        source=a.source,
        tape_sha256=fixture,
        labels=labels,
        order=order,
        setup={},
        layers=tape.layers,
        ticks=480,
        blocks=12,
        prior=file_hash(a.prior / "smoke.json"),
        runner_sha256=file_hash(__file__),
    )
    for k in labels:
        b, v, m = k.split(":")
        arm = TileArm(tape, mod, int(v[-1])) if b == "tile4" else Arm(tape, b, v, m)
        arm.setup["gate"] = arm.validate(tape)
        plan["setup"][k] = arm.setup
        arms[k] = arm
        print(k, "ready", flush=True)
    dump(a.out / "plan.json", plan)
    with (a.out / "ticks.jsonl").open("x") as f:
        for i, row in enumerate(order):
            for j, k in enumerate(row):
                print(
                    json.dumps(dict(block=i, order=j, **arms[k].time(tape)), allow_nan=False),
                    file=f,
                    flush=True,
                )
    report = summarize(a.out)
    dump(a.out / "summary.json", report)
    print({k: v["p50"] for k, v in report["metrics"]["full"]["timings"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "smoke", "measure", "audit"))
    p.add_argument("--build", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--prior", type=Path)
    p.add_argument("--source", choices=("synthetic", "vox-debug"), default="synthetic")
    args = p.parse_args()
    if args.action == "build":
        build(args.build)
    elif args.action == "audit":
        required(summarize(args.out) == load(args.out / "summary.json"), "summary changed")
        print("verified")
    else:
        run(args)
