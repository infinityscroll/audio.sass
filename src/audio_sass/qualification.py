"""Fail-closed evidence binding for the optional paced study. No corpus access."""

import os
from pathlib import Path
import torch
from .benchmark import verify as verify_timings
from .build import SYMBOLS, text_section
from .driver import read_image
from .evidence import dump, file_hash, identity, load, required, pinned_vox
from .freeze import frozen, select, full_sweep
from .layout import BACKENDS
from .machine import sampled_words
from .sanitize import CASES, TOOLS, check_log


DECODER_MODES = ("full", "layerwise", "graph", "graph-layer", "graph-compact")
FUSED_CHECKS = (
    ("pilot", 32),
    (".", 4096),
    ("audio-ops-memcheck", 8),
    ("audio-ops-synccheck", 8),
    ("audio-ops-racecheck", 8),
)
NATIVE_VARIANTS = {"cuda": "cuda:unroll1", "cuda2": "cuda:unroll2", "sass": "sass:paired"}


def proof_files():
    """Only named proof inputs, never filenames from receipts or corpus directories."""
    for stage in ("pilot", "development", "confirmation"):
        for name in ("plan.json", "ticks.jsonl", "summary.json"):
            yield f"{stage}/{name}"
    for kind in ("cuda", "sass"):
        for name in ("build.json", "ring.cubin", "cuobjdump.sass", "nvdisasm.sass"):
            yield f"build/{kind}/{name}"
    yield "build/sass/legality.jsonl"
    yield "build/sass/roundtrip.json"
    # Pinned Cubit layout: one standalone entry with six pointers and static shared memory.
    yield "build/sass/frozen/input_00000_section_00013.sass"
    yield "build/sass/rebuilt/input_00000.cubin"
    for op in NATIVE_VARIANTS:
        for name in ("machine.json", "observed.cubin", "observed.sass"):
            yield f"native/{op}/machine/{name}"
        yield f"native/{op}/sanitizers/sanitizers.json"
        for tool in TOOLS:
            for ext in ("log", "json"):
                yield f"native/{op}/sanitizers/{tool}.{ext}"
    for arm in ("exact", "fused", *BACKENDS):
        yield f"audio/{arm}/isolation.json"
        if arm in BACKENDS:
            for name in ("proof.json", "trace.json", "trace.sqlite", "trace.nsys-rep"):
                yield f"audio/{arm}/{name}"
    for arm in ("graph", "exact", "fused"):
        for suffix in (".json", "-trace.json", "-profiled.json", "-profiled.sqlite", "-profiled.nsys-rep"):
            yield f"reference/{arm}/audio-graph{suffix}"
    for directory, trials in FUSED_CHECKS:
        folder = Path("reference/fused") / directory
        yield (folder / "audio-ops.json").as_posix()
        if trials == 8:
            yield (folder / "tool.log").as_posix()
    base = "reference/qualification"
    for item in (
        "environment", "control-inventory", "cupti", "correctness", "demo/full", "ops", "device-smoke"
    ):
        yield f"{base}/{item}.json"
    for tool in ("memcheck", "synccheck", "production-memcheck", "production-synccheck"):
        yield f"{base}/{tool}.log"
    for mode in DECODER_MODES:
        yield f"{base}/trace-{mode}.json"
        for ext in ("json", "sqlite", "nsys-rep"):
            yield f"{base}/traces/{mode}.{ext}"


def proof_hashes(root):
    hashes = {}
    for name in proof_files():
        path = root / name
        required(path.is_file() and path.stat().st_size > 0, "missing or empty evidence: " + name)
        hashes[name] = file_hash(path)
    return hashes


def check_native_probes(root, host, pilot, development):
    # A failed development variant may have no setup receipt. The complete pilot
    # still identifies the exact image and function for all three probes.
    for op, prefix in NATIVE_VARIANTS.items():
        native = pilot[prefix + ":graph"]["native"]
        required(native["symbol"] == SYMBOLS[op], "wrong native specialization")
        for mode in ("graph", "eager"):
            key = f"{prefix}:{mode}"
            required(
                pilot[key]["native"] == native
                and (key not in development or development[key]["native"] == native),
                "native build changed across modes or stages",
            )
        machine_check(root / "native" / op, op, host, native)


def machine_check(root, op, host, native):
    probe = root / "machine"
    record = load(probe / "machine.json")
    build, symbol, image = read_image(op, Path(os.environ["AUDIO_SASS_BUILD"]), 120)
    listing = probe / "observed.sass"
    code = text_section(image, symbol)
    required(
        record["status"] == "PASS"
        and record["identity"] == host
        and record["op"] == op
        and record["symbol"] == symbol == native["symbol"]
        and native["source_sha256"] == build["source_sha256"]
        and all(native[k] == v for k, v in build["functions"][symbol].items())
        and record["loaded_byte_identity"] is True
        and record["loaded_cubin_crc"] > 0
        and record["dropped"] == 0
        and record["replays"] == 64
        and record["receipt"] == build
        and record["operator_screen"]["status"] == "PASS"
        and file_hash(listing) == record["listing_sha256"]
        and file_hash(probe / "observed.cubin")
        == record["observed_sha256"]
        == native["image_sha256"]
        == build["image_sha256"],
        "unbound or missing executed-code proof",
    )
    counts = [0] * (len(code) // 16)
    for row in record["samples"]:
        required(
            0 <= row["pc"] < len(code) and not row["pc"] % 16 and row["samples"] > 0,
            "invalid PC sample",
        )
        counts[row["pc"] // 16] = row["samples"]
    required(
        sampled_words(symbol, code, listing.read_text(), counts) == record["samples"],
        "sampled instruction text changed",
    )
    sanitizer = root / "sanitizers"
    receipt = load(sanitizer / "sanitizers.json")
    required(
        receipt["op"] == op and receipt["status"] == "PASS" and set(receipt["tools"]) == set(TOOLS),
        "missing sanitizer run",
    )
    for tool in TOOLS:
        evidence = receipt["tools"][tool]
        log, row = sanitizer / f"{tool}.log", sanitizer / f"{tool}.json"
        check_log(tool, log.read_text())
        test = load(row)
        required(
            file_hash(log) == evidence["log_sha256"]
            and file_hash(row) == evidence["exercise_sha256"]
            and test["identity"] == host
            and test["native"] == native
            and test["op"] == op
            and test["cases"] == list(CASES)
            and test["status"] == "PASS",
            "sanitizer identity drift",
        )


def label_for(lock, backend):
    if backend in ("exact", "fused"):
        return backend
    b, variant, mode = lock["settings"][backend].split(":")
    required(b == backend and mode == "graph", "no adapter for a winning eager-only layout")
    return f"audio-sass:{b}:{variant}"


def encoder_binding(arm, label, stats, builds, fused_sha):
    # Valid both before feeding the first packet and after a complete session.
    count = 150 if arm in ("exact", "fused") else 1
    required(
        stats["kind"] == label
        and stats["captures"] == stats["setup_replays"] == count
        and stats["setup_device_cursor_check"] is True
        and stats["failed"] is False,
        "wrong encoder or graph setup",
    )
    if arm != "exact":
        required(stats["audio_binary_sha256"] == fused_sha, "changed audio ops")
    if arm in BACKENDS:
        namespace, backend, variant = label.split(":")
        required(
            namespace == "audio-sass"
            and backend == arm == stats["backend"]
            and variant == stats["variant"]
            and stats["native"] == builds[f"{arm}:{variant}:graph"],
            "wrong live graph or native image",
        )


def session_evidence(root, backend, lock, meta, fused_sha, checkpoint):
    label = label_for(lock, backend)
    isolated = load(root / "isolation.json")
    required(
        isolated["status"] == "PASS"
        and isolated["audio"] == label
        and (isolated["decoder"], isolated["frontend"], isolated["delay_ms"])
        == ("full", "processor", 480)
        and isolated["driver_sha256"]
        == load(Path(__file__).with_name("voxtral.lock.json"))["bench/live_isolation.py"]
        and [(r["left"], r["right"]) for r in isolated["repeats"]]
        == [(0, 1), (1, 0), (2, 3), (4, 0), (0, 1)]
        and len(isolated.get("encoders", [])) == 2
        and all(isolated[k] == v for k, v in meta.items()),
        "missing interleaved session / cancellation / reset proof",
    )
    for encoder in isolated["encoders"]:
        encoder_binding(backend, label, encoder, lock["builds"], fused_sha)
    if backend in ("exact", "fused"):
        return
    p = load(root / "proof.json")
    trace = load(root / "trace.json")
    enc = p["encoder"]
    encoder_binding(backend, label, enc, lock["builds"], fused_sha)
    required(
        p["status"] == trace["status"] == "PASS"
        and p["identity"] == lock["identity"]
        and p["vox"] == meta
        and p["checkpoint_sha256"] == checkpoint
        and p["audio"] == label
        and p["stable_graph_executable"] is True
        and p["checked_continuations"] == enc["replays"] == 480
        and enc["captures"] == 1
        and enc["fill_replays"] == 149
        and not enc["failed"]
        and enc["eager_fill_ticks"] == 0
        and p["through_row"] == 2076
        and "first_mismatch" not in p
        and trace["graph_launches"] == 2
        and trace["kernel_nodes_per_replay"] > 1
        and (backend not in ("cuda", "sass") or trace["native_per_replay"] == 32),
        "strict graph or checkpoint proof missing",
    )
    for path, key in [
        ("trace.sqlite", "sqlite_sha256"),
        ("trace.nsys-rep", "raw_sha256"),
        ("proof.json", "proof_sha256"),
    ]:
        required(file_hash(root / path) == trace[key], "changed raw proof: " + path)
    # Collection diagnostics cannot silently be converted into a clean result.
    required(
        not trace["warnings"], "Nsight collection warnings: review and recapture before held-out use"
    )


def reference_check(folder, name, meta, fused_sha, checkpoint):
    trace = load(folder / "audio-graph-trace.json")
    required(not trace["warnings"], "upstream audio trace warnings")
    for filename in ("audio-graph.json", "audio-graph-profiled.json"):
        p = load(folder / filename)
        enc = p["encoder"]
        eager = 149 if name == "graph" else 0
        required(
            p["status"] == "PASS"
            and p["variant"] == enc["kind"] == name
            and all(p[k] == meta[k] for k in ("device", "revision", "model_revision"))
            and p["checkpoint_sha256"] == checkpoint
            and p["checked_continuations"] == 352
            and not enc["failed"]
            and enc["captures"] == enc["setup_replays"] == 150 - eager
            and enc["eager_fill_ticks"] == eager
            and enc["replays"] == 352 - eager
            and (name != "fused" or enc["audio_binary_sha256"] == fused_sha),
            "wrong upstream audio proof or profiled variant",
        )
    if name == "fused":
        verifier = load(Path(__file__).with_name("voxtral.lock.json"))["bench/check_audio_ops.py"]
        for subdir, trials in FUSED_CHECKS:
            directory = folder / subdir
            r = load(directory / "audio-ops.json")
            required(
                r["status"] == "PASS"
                and r["revision"] == meta["revision"]
                and r["verifier_sha256"] == verifier
                and r["build"]["binary_sha256"] == fused_sha
                and r["build"]["device"] == meta["device"]
                and r["checked"] == r["trials"] == r["graph_replays"] == trials,
                "missing or mixed fused primitive evidence",
            )
            if trials == 8:
                check_log(subdir.removeprefix("audio-ops-"), (directory / "tool.log").read_text())


def preflight(root, recipe):
    from vox import assets
    from vox.doctor import diagnose
    from vox.audio_ops import Ops
    from bench.live_matrix import gate

    pinned_vox()
    host = identity(torch.device("cuda"))
    lock = frozen(recipe, host)
    required(lock == select(root / "development"), "recipe differs from original selection")
    pilot, dev = root / "pilot", root / "development"
    verified_pilot = verify_timings(pilot)
    screen = load(pilot / "plan.json")
    required(
        verified_pilot["phase"] == "pilot"
        and verified_pilot["status"] == "COMPLETE"
        and full_sweep(screen)
        and screen["source"] == lock["source"]
        and (screen["layers"], screen["ticks"], screen["blocks"]) == (32, 8, 1)
        and screen["identity"] == host
        and all(screen["setup"][k]["native"] == v for k, v in lock["builds"].items())
        and load(dev / "plan.json")["parent_sha256"] == file_hash(pilot / "summary.json"),
        "missing or changed pilot",
    )
    result = verify_timings(root / "confirmation")
    plan = load(root / "confirmation/plan.json")
    required(
        result["phase"] == "confirmation"
        and result["status"] == "COMPLETE"
        and not result["missing"]
        and result["selected"] == lock["settings"]
        and plan["identity"] == host
        and plan["source"] == lock["source"]
        and set(plan["requested"]) == set(lock["settings"].values())
        and plan["fixture_sha256"] == lock["fixture_sha256"]
        and plan["parent_sha256"] == file_hash(recipe)
        and (plan["layers"], plan["ticks"], plan["blocks"]) == (32, 480, 12)
        and all(plan["setup"][k]["native"] == v for k, v in lock["builds"].items()),
        "unmatched confirmation or changed build",
    )
    required(host["role"] in ("primary", "development"), "unsupported board")
    doctor = diagnose(role="release" if host["role"] == "primary" else "development")
    meta = assets.identity()
    required(doctor["binary_sha256"] == meta["binary_sha256"], "decoder identity changed")
    upstream = root / "reference"
    fused_sha = Ops().digest
    inventory = load(upstream / "qualification/control-inventory.json")
    required(
        Path(os.environ["AUDIO_SASS_BUILD"]).resolve() == (root / "build").resolve(),
        "use the build inside the evidence root",
    )
    hashes = proof_hashes(root)
    for mode in DECODER_MODES:
        item = inventory["modes"][mode]
        required(not item["warnings"], "decoder trace warnings")
        for ext, field in (
            ("json", "token_sha256"), ("sqlite", "sqlite_sha256"), ("nsys-rep", "raw_sha256")
        ):
            required(
                hashes[f"reference/qualification/traces/{mode}.{ext}"] == item[field],
                "changed decoder trace: " + mode,
            )
    checkpoint = assets.FILES["model.safetensors"]
    for name in ("graph", "exact", "fused"):
        receipt = gate(upstream / "qualification", upstream / name)
        required(receipt == dict(**meta, factor=3), "wrong upstream decoder proof")
        reference_check(upstream / name, name, meta, fused_sha, checkpoint)
    for name in ("exact", "fused", *BACKENDS):
        session_evidence(root / "audio" / name, name, lock, meta, fused_sha, checkpoint)
    check_native_probes(root, host, screen["setup"], load(dev / "plan.json")["setup"])
    return (
        dict(
            proof_sha256=hashes,
            identity=host,
            vox=meta,
            labels={arm: label_for(lock, arm) for arm in ("exact", "fused", *BACKENDS)},
            builds=lock["builds"],
            recipe_sha256=file_hash(recipe),
            confirmation_sha256=file_hash(root / "confirmation/summary.json"),
            audio_binary_sha256=fused_sha,
            status="PASS",
            role=host["role"],
        ),
        lock,
    )


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--frozen", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    try:
        result, _ = preflight(a.root, a.frozen)
    except Exception as exc:
        dump(a.out, dict(status="BLOCKED", error=f"{type(exc).__name__}: {exc}"))
        raise
    dump(a.out, result)
    print("PASS: eligibility only, not a performance or accuracy result")


if __name__ == "__main__":
    main()
