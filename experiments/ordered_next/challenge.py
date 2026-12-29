"""An isolated Ordered4 value-schedule trial. No modification of the released driver.

Run from a trusted checkout with the original, patched Voxtral export. Use a
fresh output directory. A local receipt is not authentication of a third party.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
from hashlib import sha256
from importlib import import_module, util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4

import torch
from audio_sass.evidence import PRO, REVISION, code_hash, file_hash, identity, dump, required
from audio_sass.statistics import balance, describe, paired
from audio_sass.tape import synthetic, debug
from experiments.ordered4 import driver, pilot, paired as bench, replay
from . import build

HERE = Path(__file__).resolve().parent
TICKS, BLOCKS, FILL = 480, 12, 149
V1, NEXT = "ordered4:v1:graph", "ordered4:next:graph"
FLASH = list(bench.tile4.CONTROLS)
LABELS = [*FLASH, bench.COMPACT, V1, NEXT]
PINS = {
    "driver.py": "42b383730d1d5cfd3d88d3ca59e2f34e9f8809916f3d6472aad3d909ba34a2f5",
    "replay.py": "86d5a0620be1c8cb82abf5aad385b3283f0d1e1f7f718472b1d26410410d7c23",
    "pilot.py": "31d809025aec127faab790310b500b91e54e91453ec03f9931643cbbea19ba45",
    "paired.py": "7355995759bd3181f28e26a44cd09832abf47a14480e13cbe704b887e6502406",
}
# Use only the reviewed score8/value8 geometry. The name cannot select the
# released v1 within this child package. SYMBOLS still verifies all five texts.
LABEL = b'\nVARIANTS = {"next": VARIANTS["v1"]}\n'
MODEL = "e745e4902df6a4c48f29f2f8dc1f6d0fb4cc73c7156bc45923451a5bcdfcd1d6"
IDS = "9ca98a44eaf9940aeecb8348d7dbb8fff7800abbcca8957b24c28ef23340abfc"
TEXT = "88e44e641e6b1174780ff087a24505424465e295428157b9edf74f7b93a7c71c"
PCM = "3cb0969c9a99f0124d8f9a7eacfaedbc3ed641dfbffc29a176e039caa680d086"


def read(path):
    return bench._parse(path.read_text())


def sources():
    files = {name: (driver.HERE / name).read_bytes() for name in PINS}
    required({k: sha256(v).hexdigest() for k, v in files.items()} == PINS, "reference drift")
    files["driver.py"] += LABEL
    return files


@contextmanager
def isolated(folder):
    """No Python code from the build tree is executed; no sys.path changes."""
    build.check_next(folder)
    required(file_hash(folder / "baseline/ordered.cubin") == build.BASE_IMAGE, "not v1")
    tag = "_ordered_" + uuid4().hex
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "__init__.py").write_text("")
        for name, content in sources().items():
            (root / name).write_bytes(content)
        (root / "ordered.cu").write_bytes((folder / "ordered.cu").read_bytes())
        required(file_hash(root / "ordered.cu") == build.NEXT_SOURCE, "wrong source copy")
        spec = util.spec_from_file_location(tag, root / "__init__.py")
        pkg = util.module_from_spec(spec)
        sys.modules[tag] = pkg
        try:
            spec.loader.exec_module(pkg)
            for name in ("driver", "pilot", "replay"):
                import_module(tag + "." + name)
            required(pkg.driver.VARIANTS == {"next": driver.VARIANTS["v1"]}, "wrong geometry")
            for path, program in ((folder, pkg.driver), (folder / "baseline", driver)):
                desc = program.describe((path / "ordered.cubin").read_bytes())
                required(desc == read(path / "build.json"), "stale build")
            yield pkg
        finally:
            for key in list(sys.modules):
                if key == tag or key.startswith(tag + "."):
                    del sys.modules[key]


def schedule():
    return dict(
        schema=1,
        labels=LABELS,
        order=balance(LABELS, BLOCKS),
        blocks=BLOCKS,
        ticks=TICKS,
        fill=FILL,
        layers=32,
        dtype="bfloat16",
        prefix=156,
        tape_sha256=bench.tile4.OLD_TAPE,
        vox_revision=REVISION,
        scope=bench.SCOPE,
        reference=PINS,
        candidate_driver=sha256(sources()["driver.py"]).hexdigest(),
        challenge_sha256=file_hash(__file__),
        patch_sha256=file_hash(build.PATCH),
        base_image=build.BASE_IMAGE,
        next_image=build.NEXT_IMAGE,
        primary="Full-window p50 event ms, next vs v1. Development only.",
    )


def check_host(host):
    required(
        host["device"] == PRO
        and host["role"] == "development"
        and host["capability"] == [12, 0]
        and host["code_sha256"] == code_hash()
        and host["torch"] == "2.15.0+cu132"
        and host["cuda"] == "13.2"
        and host["driver"],
        "wrong device, stack or operator",
    )


def native(n, candidate):
    variant, source, image, words, text = (
        (
            "next",
            build.NEXT_SOURCE,
            build.NEXT_IMAGE,
            936,
            "d63464a727231930846b37c54c4798c20c0aae99f918075be7b41d69f57cb5e6",
        )
        if candidate
        else (
            "v1",
            build.BASE_SOURCE,
            build.BASE_IMAGE,
            448,
            "ded8de2e3b30e9aafc9ff81e44f039afda41c0747134f491307d6b963ca6763b",
        )
    )
    required(
        n["source_sha256"] == source
        and n["image_sha256"] == image
        and n["selected"] == variant
        and n["flags"] == driver.FLAGS
        and bench._same(n["kernels"], driver.VARIANTS["v1"])
        and set(n["functions"]) == set(driver.SYMBOLS)
        and n["functions"]["score8"]
        == dict(
            words=208,
            text_sha256="d0b585c787b3fd77f8c8a57c3a1a657acdd2087dfcb32c5ed65e019fbace0bcf",
        )
        and n["functions"]["value8"] == dict(words=words, text_sha256=text),
        "wrong machine code",
    )


def check_pilot(gate):
    required(
        gate.get("chain_tape")
        == "d1a810a0c85c6372bfe4ec356b65d7c64c21328f9db776a38821a95042de95aa",
        "different synthetic tape",
    )
    native(gate["native"], True)
    expected = [(n, a) for a in (1, 4) for n in pilot.ROWS]
    rows = gate["boundary"]
    required(
        bench._same([(r["n"], r["amplitude"]) for r in rows], expected)
        and all(
            r["elements"] == 8192 and r["bit_mismatches"] == r["max_abs"] == r["rms"] == 0
            for r in rows
        ),
        "failed SDPA comparison",
    )
    chain = gate["chain"]
    required(
        chain["mismatch_ticks"] == 0
        and chain["first_mismatches"] == []
        and bench._same(chain["totals"], [0, 0, 0])
        and chain["layers"] == 2
        and chain["ticks"] == 480
        and chain["output_elements"] == 7864320,
        "failed chain",
    )


def check_proof(doc):
    check_host(doc["identity"])
    required(
        doc["status"] == "PASS"
        and doc["phase"] == "complete"
        and doc["variant"] == "next"
        and doc["checkpoint_sha256"] == MODEL
        and doc["vox"]["revision"] == REVISION
        and doc["vox"]["device"] == PRO
        and doc["audio"] == "experimental:ordered4:next"
        and doc["vox"]["binary_sha256"]
        == "c9336b32acd87ef2bd9b3f1ef6ea4a8b8aaeab304f8bf49c64d969c7308e1f08"
        and doc["vox"]["model_revision"] == "8160ae27f7475eb76809dc4ac296817a05fc60e8"
        and doc["cyclic_pcm_f32le_sha256"]
        == "f380978613256a9c4ad1d115e185d6936274f4babf03ba8a36538eb6a8afd6a6"
        and doc["replay_sha256"] == PINS["replay.py"]
        and doc["driver_sha256"] == schedule()["candidate_driver"]
        and doc["release_qualified"] is False,
        "missing model proof",
    )
    speech = doc["speech"]
    for row, count in [(doc, 480), (speech, 48)]:
        g = row["encoder"]
        native(g["native"], True)
        replay._coverage(g, "next", count)
        required(
            row["checked_continuations"] == count
            and row["through_row"] == 156 + count * 4
            and "first_mismatch" not in row
            and row["stable_disjoint_buffers"] is True
            and row["stable_graph_executable"] is True
            and g["capacity"] == 1024
            and g["ring_bytes"] == 268435456
            and g["work_bytes"] == 393216
            and g["native"] == doc["encoder"]["native"]
            and g["audio_binary_sha256"]
            == "ee0eeb7c9f987695b0dad7ffa57bbd6cf3f769cb84f14143cead149393e75d93",
            "incomplete strict replay",
        )
    required(
        speech["same_as_eager"]
        and speech["decoder"] == "full"
        and speech["graph_reused"]
        and speech["packet_samples"] == 320
        and speech["clip"] == replay.CLIPS[0],
        "different speech path",
    )
    for label in ("candidate", "eager"):
        r = speech[label]
        times = r["pre_eof_receipt_ms"]
        required(
            r["clock"] == "paced"
            and r["stop_reason"] == "audio-cap"
            and r["samples"] == 49600
            and r["decisions"] == 49
            and r["packets"] == 155
            and r["drain_decisions"] == 17
            and r["ids_sha256"] == IDS
            and r["final_text_sha256"] == TEXT
            and r["pcm_f32le_sha256"] == PCM
            and r["pre_eof_decisions"] == [11, 16, 18, 21, 27, 30]
            and r["pre_eof_commits"] == len(times) == 6
            and times == sorted(times)
            and 0 < times[0] <= times[-1] < 3100
            and all(
                ms >= due
                for ms, due in zip(times, (1460, 1860, 2020, 2260, 2740, 2980), strict=True)
            ),
            "speech mismatch",
        )


@torch.inference_mode()
def gate(args, local, host):
    out = args.out
    module = local.driver.Module(args.build)
    cache = local.driver.OrderedCache(device="cuda", module=module, variant="next", layers=1)
    generator = torch.Generator(device="cuda").manual_seed(149)
    tests = dict(boundary=[], native=cache.native)
    try:
        for amp in (1, 4):
            for n in pilot.ROWS:
                row = pilot.boundary(cache, n, generator, amp)
                tests["boundary"].append(row)
                required(row["bit_mismatches"] == 0, "SDPA differs")
        tape = synthetic(torch.device("cuda"), 2, TICKS, pilot.SEEDS[0])
        tests["chain_tape"] = tape.digest()
        tests["chain"] = local.pilot.chain(tape, "next", module)
        check_pilot(tests)
    finally:
        dump(out / "boundary.json", tests)
    print("synthetic boundaries and chain PASS", flush=True)
    doc = dict(
        phase="start",
        status="FAIL",
        variant="next",
        release_qualified=False,
        replay_sha256=file_hash(local.replay.__file__),
    )
    try:
        local.replay.run(
            SimpleNamespace(build=args.build, variant="next", profile=False, quick=False), doc
        )
        required(doc["identity"] == host, "worker changed")
        doc.update(status="PASS", phase="complete")
        check_proof(doc)
    except BaseException as e:
        doc.update(status="FAIL", error_type=type(e).__name__)
        raise
    finally:
        dump(out / "proof.json", replay._safe(doc))
    print("strict PCM gate PASS", flush=True)


def validate(out, pin):
    check_pilot(read(out / "boundary.json"))
    doc = read(out / "proof.json")
    check_proof(doc)
    plan = read(out / "plan.json")
    required(bench._same({k: plan[k] for k in schedule()}, schedule()), "wrong plan or script")
    required(
        plan["identity"] == doc["identity"]
        and plan["fa_sha256"] == pin
        and plan["flash_attn"] == bench._control(plan["identity"], pin),
        "external binding",
    )
    s = plan["setup"]
    required(set(s) == set(LABELS), "missing arm")
    for label, arm in s.items():
        cap = arm["capacity"]
        bench._screen(arm["gate"])
        required(
            arm["mode"] == "graph"
            and bench._same([arm["captures"], arm["setup_replays"]], [1, 1])
            and bench._positive(arm["setup_ms"])
            and type(cap) is int
            and cap >= 753
            and arm["ring_bytes"] == 32 * 2 * 32 * cap * 64 * 2,
            "invalid capture",
        )
        if label in FLASH:
            required(
                [arm["backend"], arm["variant"], arm["mode"]] == label.split(":")
                and arm["native"] is None
                and cap == bench.controls.FlashAttention.capacity
                and arm["one_time_plans"] == arm["recurring_host_plans"] == 0
                and bench._positive(arm["capture_ms"]),
                "different FlashAttention schedule",
            )
        elif label == bench.COMPACT:
            required(
                arm["native"] is None
                and cap == bench.RING
                and arm["work_bytes"] == 4 * 32 * 753 * 64,
                "wrong Compact",
            )
        else:
            native(arm["native"], label == NEXT)
            required(
                cap == 1024
                and arm["work_bytes"] == 393216
                and bench._same(arm["gate"], s[bench.COMPACT]["gate"]),
                "wrong scratch or different checkpoints",
            )
    required(
        s[NEXT]["native"] == doc["encoder"]["native"]
        and bench._same(plan["exact"], {k: bench._receipt([[0] * 4] * 480) for k in (V1, NEXT)}),
        "model binding or all-tick KV/output mismatch",
    )
    return plan


@torch.inference_mode()
def measure(args, local, host):
    pin = args.fa_sha256
    plan = dict(
        schedule(),
        identity=host,
        fa_sha256=pin,
        flash_attn=bench._loaded_control(host, pin),
        setup={},
    )
    tape = debug(TICKS)
    required(
        tape.inputs.shape == (TICKS, 32, 3, 4, 32, 64)
        and tape.origin == "Voxtral fused, debug PCM, cyclic, 480 ms"
        and tape.inputs.dtype == tape.prefix.dtype == torch.bfloat16
        and tape.digest() == plan["tape_sha256"],
        "different tape",
    )
    arms, handles = {}, {}
    for label in LABELS:
        if label in FLASH:
            arm = bench.Arm(tape, *label.split(":"))
        elif label == bench.COMPACT:
            arm = bench.CacheArm(tape, label, bench.CompactCache)
        else:
            source, version, folder = (
                (driver, "v1", args.build / "baseline")
                if label == V1
                else (local.driver, "next", args.build)
            )
            arm = bench.CacheArm(
                tape, label, source.OrderedCache, module=source.Module(folder), variant=version
            )
        handles[label] = arm.graph.raw_cuda_graph_exec()
        required(
            arm.name == label
            and arm.mode == "graph"
            and handles[label]
            and len(arm.captured) == 32
            and all(
                y.shape == (4, 32, 64) and y.dtype == torch.bfloat16 and y.is_contiguous()
                for y in arm.captured
            ),
            "bad capture",
        )
        arms[label] = arm
        plan["setup"][label] = dict(arm.setup, mode=arm.mode, gate=arm.validate(tape))
        print(label, "checked", flush=True)
    required(len(set(handles.values())) == 6, "shared executable")
    plan["exact"] = {k: bench._exact(tape, arms[bench.COMPACT], arms[k]) for k in (V1, NEXT)}
    dump(args.out / "plan.json", plan)
    validate(args.out, pin)
    with (args.out / "ticks.jsonl").open("x") as f:
        for block, order in enumerate(plan["order"]):
            for j, label in enumerate(order):
                row = dict(block=block, order=j, **arms[label].time(tape))
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
    required(
        all(arm.graph.raw_cuda_graph_exec() == handles[k] for k, arm in arms.items()),
        "recaptured executable",
    )
    dump(args.out / "summary.json", summarize(args.out, pin))


def summarize(out, pin):
    plan = validate(out, pin)
    samples = bench._samples(out, plan)
    metrics = {}
    for phase, span in [("fill", slice(FILL)), ("full", slice(FILL, None)), ("all", slice(None))]:
        groups = {k: [r[span] for r in rows] for k, rows in samples.items()}
        metrics[phase] = dict(
            timings={k: describe([v for row in rows for v in row]) for k, rows in groups.items()},
            **{
                f"vs_{label}": {f"p{p}": paired(groups, refs, NEXT, p) for p in (50, 95, 99)}
                for label, refs in [("v1", [V1]), ("flash", FLASH)]
            },
        )
    return dict(
        status="COMPLETE",
        scope=bench.SCOPE,
        release_qualified=False,
        device=PRO,
        observations=6 * TICKS * BLOCKS,
        metrics=metrics,
        sha256={
            name: file_hash(out / name)
            for name in ("boundary.json", "proof.json", "plan.json", "ticks.jsonl")
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fa-sha256", required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    required(bench._sha(a.fa_sha256), "expected FA2 .so digest")
    if not a.check:
        required(a.build is not None, "specify trusted build")
        a.out.mkdir(parents=True, exist_ok=False)
        with isolated(a.build) as program:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
            host = identity(torch.device("cuda"))
            check_host(host)
            gate(a, program, host)
            gc.collect()
            torch.cuda.empty_cache()
            measure(a, program, host)
    summary = summarize(a.out, a.fa_sha256)
    required(bench._same(summary, read(a.out / "summary.json")), "stale timing or summary")
    print(json.dumps(summary["metrics"]["full"]["vs_v1"]["p50"]))


if __name__ == "__main__":
    main()
