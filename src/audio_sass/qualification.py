"""Fail-closed evidence binding for the optional paced study. No corpus access."""

import os
from pathlib import Path
import torch
from .benchmark import verify as verify_timings
from .build import SYMBOLS, text_section
from .driver import read_image
from .evidence import dump, file_hash, identity, load, required, pinned_vox
from .freeze import frozen, select
from .layout import BACKENDS
from .machine import sampled_words
from .sanitize import CASES, TOOLS, check_log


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


def session_evidence(root, backend, lock, meta, fused_sha):
    label = label_for(lock, backend)
    isolated = load(root / "isolation.json")
    required(
        isolated["status"] == "PASS"
        and isolated["audio"] == label
        and (isolated["decoder"], isolated["frontend"], isolated["delay_ms"])
        == ("full", "processor", 480)
        and len(isolated["repeats"]) == 5
        and all(isolated[k] == v for k, v in meta.items()),
        "missing interleaved session / cancellation / reset proof",
    )
    if backend in ("exact", "fused"):
        return
    p = load(root / "proof.json")
    trace = load(root / "trace.json")
    enc = p["encoder"]
    native = lock["builds"][lock["settings"][backend]]
    required(
        p["status"] == trace["status"] == "PASS"
        and p["identity"] == lock["identity"]
        and p["vox"] == meta
        and p["audio"] == enc["kind"] == label
        and enc["native"] == native
        and enc["audio_binary_sha256"] == fused_sha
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
        and (not native or trace["native_per_replay"] == 32),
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
    required(
        verified_pilot["phase"] == "pilot"
        and load(pilot / "plan.json")["identity"] == host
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
    for name in ("graph", "exact", "fused"):
        receipt = gate(upstream / "qualification", upstream / name)
        proof = load(upstream / name / "audio-graph.json")
        required(
            receipt == dict(**meta, factor=3) and proof["variant"] == name,
            "wrong upstream decoder/reference proof",
        )
        if name == "fused":
            required(proof["encoder"]["audio_binary_sha256"] == fused_sha, "different fused primitives")
    for name in ("exact", "fused", *BACKENDS):
        session_evidence(root / "audio" / name, name, lock, meta, fused_sha)
        if name in ("cuda", "sass"):
            native = lock["builds"][lock["settings"][name]]
            op = next(key for key, symbol in SYMBOLS.items() if symbol == native["symbol"])
            machine_check(root / "native" / op, op, host, native)
    return (
        dict(
            identity=host,
            vox=meta,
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
