#!/usr/bin/env python3
"""Audit the shipped local evidence without inferring GPU qualification."""
from pathlib import Path
from audio_sass.benchmark import verify
from audio_sass.evidence import code_hash, file_hash, load, required

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main():
    for previous in (RESULTS, RESULTS / "dev2"):
        old = load(previous / "install.json")
        first = previous / "cpu-pilot"
        historical = verify(first)
        required(
            historical["role"] == "cpu-only"
            and not historical["release_qualified"]
            and old["code_sha256"] == load(first / "plan.json")["identity"]["code_sha256"],
            "earlier CPU run drifted",
        )
    current = RESULTS / "dev3"
    pilot = current / "cpu-pilot"
    plan = load(pilot / "plan.json")
    summary = verify(pilot)
    install = load(current / "install.json")
    required(
        install["status"] == "PASS"
        and install["code_sha256"] == plan["identity"]["code_sha256"] == code_hash(),
        "wheel, benchmark or source drift",
    )
    wheel = ROOT / "dist" / install["wheel"]
    if wheel.exists():
        required(file_hash(wheel) == install["wheel_sha256"], "local wheel changed")
    required(
        (plan["layers"], plan["ticks"], plan["blocks"]) == (32, 200, 1)
        and summary["role"] == "cpu-only"
        and not summary["release_qualified"]
        and not summary["full_window_comparisons"]
        and set(summary["missing"]) == {"flash_attn", "flashinfer", "cuda", "sass"},
        "not the CPU-only pilot",
    )
    reference, physical = (load(current / p) for p in ("hf-cpu-exact.json", "hf-cpu.json"))
    required(
        physical["continuations"] == reference["continuations"] == 352
        and reference["strict_bits"] == "PASS"
        and reference["first_mismatches"] == {}
        and physical["strict_bits"] == "FAIL"
        and physical["first_mismatches"]["hidden"]["decision"] == 150,
        "HF evidence changed",
    )
    local = {r["decision"]: r for r in physical["layer0_attention_same_operands"]}
    required(
        local[150]["first_slot"] == 3
        and not local[150]["cyclic_permutation"]
        and local[154]["cyclic_permutation"]
        and local[150]["physical_vs_exact"]["bit_mismatches"] == 21
        and local[150]["padded_left_vs_exact"]["bit_mismatches"] == 0,
        "lost layout diagnostic",
    )
    for seed in (817, 818, 819):
        record = load(current / f"compact-{seed}.json")
        control = record["compact"]
        required(
            record["strict_bits"] == "PASS"
            and not record["release_qualification"]
            and record["continuations"] == 352
            and record["encoder_rows"] == 1564
            and not record["first_mismatches"]
            and not control["mismatch_ticks"]
            and control["model_seed"] == seed
            and control["feature_seed"] == 2602
            and control["checks"]
            == {
                name: 353
                for name in (
                    "attention0",
                    "attention1",
                    "conv1",
                    "conv2",
                    "hidden",
                    "projection",
                    "k0",
                    "v0",
                    "k1",
                    "v1",
                )
            }
            and control["query_windows_checked"] == 1408
            and control["persistent_addresses_checked"] == 14
            and control["gather_payload_bytes_per_layer_per_continuation"] == 6168576,
            "wrong compact diagnostic",
        )
    source = file_hash(ROOT / "src/audio_sass/kernels/ring_sm120.sass")
    forms, sim = (
        load(current / p) for p in ("sm120-form-check.json", "sm120-source-simulation.json")
    )
    required(
        source == sim["source_sha256"] == forms["source_sha256"]
        and sim["instructions"] == forms["instruction_count"] == 378
        and sum(row["ctas"] for row in sim["cases"]) == 32,
        "changed SASS source or simulated coverage",
    )
    clock = load(current / "virtual-clock.json")["sessions"][-1]
    required(
        clock == dict(samples=14400000, decisions=11260, live_ticks=11242, drain_ticks=17),
        "wrong virtual clock",
    )
    print("PASS: CPU receipts consistent; strict physical failure retained; no GPU qualification")


if __name__ == "__main__":
    main()
