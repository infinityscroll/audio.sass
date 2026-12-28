#!/usr/bin/env python3
"""Audit the shipped local evidence without inferring GPU qualification."""
from pathlib import Path
from audio_sass.benchmark import verify
from audio_sass.assembly import compare_instructions, CANONICAL_TABLE
from audio_sass.build import legality, TABLE, CUBIT_REV
from audio_sass.evidence import code_hash, file_hash, load, required

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main():
    for previous in (RESULTS, RESULTS / "dev2", RESULTS / "dev3", RESULTS / "dev4", RESULTS / "dev5"):
        old = load(previous / "install.json")
        first = previous / "cpu-pilot"
        historical = verify(first)
        required(
            historical["role"] == "cpu-only"
            and not historical["release_qualified"]
            and old["code_sha256"] == load(first / "plan.json")["identity"]["code_sha256"],
            "earlier CPU run drifted",
        )
    current = RESULTS / "dev6"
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
    fill = load(RESULTS / "dev5" / "cpu-width-negative.json")
    required(
        fill["seen"] == 163 and fill["fixed_bf16_kv_equal"] and not fill["tail_nonzeros"]
        and fill["width167_exact"] != fill["width753_compact"],
        "lost compact width counterexample",
    )
    # Preserve dev4 against its recorded source identity and raw receipt. The
    # new wrapper is not evidence that the earlier build executed on a GPU.
    current = RESULTS / "dev4"
    required(load(current / "install.json")["code_sha256"] ==
             "bb8047b8c52b7b398378af2bea17e584c03c3fe72460356f0542d3033da83ced",
             "dev4 source receipt changed")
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
    folder = current / "assembly"
    evidence = load(folder / "evidence.json")
    required(
        evidence["status"] == "ASSEMBLED_NOT_EXECUTED" and not evidence["gpu_qualified"],
        "wrong scope",
    )
    for label, filename in (
        ("ring", "src/audio_sass/kernels/ring_sm120.sass"),
        ("interleaved", "experiments/pipeline/probe.sass"),
    ):
        entry = evidence["programs"][label]
        scheduled = folder / f"{label}-decoded.sass"
        (strict,) = load(folder / f"{label}-strict.json")
        (kernel,) = strict["report"]["kernels"]
        log = folder / f"{label}-accepted.jsonl"
        legality(load(log))
        required(
            file_hash(log) == entry["legality_sha256"]
            and file_hash(folder / f"{label}-rejected.jsonl") == entry["prior_legality_sha256"]
            and file_hash(ROOT / filename) == entry["source_sha256"]
            and file_hash(scheduled) == entry["scheduled_sha256"] == kernel["source_sha256"]
            and entry["cubit"] == CUBIT_REV
            and entry["table_sha256"] == TABLE
            and strict["table_sha256"] == CANONICAL_TABLE
            and entry["image_sha256"] == strict["sha256"]
            and entry["shared_section_bytes"] == 9600
            and entry["constant0_bytes"] == 944
            and strict["rebuilt_elf_byte_identical"] is True
            and strict["report"]["passed"] is True
            and kernel["matched"] == entry["instructions"] == 378
            and compare_instructions((ROOT / filename).read_text(), scheduled.read_text()) == 378,
            "source/encoding evidence drift",
        )
    clock = load(current / "virtual-clock.json")["sessions"][-1]
    required(
        clock == dict(samples=14400000, decisions=11260, live_ticks=11242, drain_ticks=17),
        "wrong virtual clock",
    )
    print("PASS: CPU receipts consistent; strict physical failure retained; no GPU qualification")


if __name__ == "__main__":
    main()
