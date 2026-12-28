#!/usr/bin/env python3
"""Offline audit of the shipped RTX PRO 6000 development receipts, not qualification.

Run from the checkout: PYTHONPATH=src:. python -B tools/verify_gpu.py
No device, checkpoint, original cubins, Voxtral installation or network required.
"""

from hashlib import sha256
import json
from pathlib import Path
import re

from audio_sass import benchmark, freeze, sanitize
from audio_sass.build import SYMBOLS, legality
from audio_sass.evidence import PRO, REVISION, file_hash, load, required
from audio_sass.layout import BACKENDS
from audio_sass.live import _capture_counts
from audio_sass.machine import sampled_words
from audio_sass.qualification import NATIVE_VARIANTS, encoder_binding, label_for
from audio_sass.statistics import SEED

ROOT = Path(__file__).resolve().parents[1] / "results/pro6000"
FROZEN = "761dab22e56fd7032bf7fa0fd9afca9e0e96bef5e3f1a60fac3304d7068b9aea"
INDEX = "573700a2775c2ab8f1874cfd94681d7b3778768baa386a28e47e07fb7c12cae7"


def verify_index(root):
    manifest = load(root / "manifest.json")
    hashes = manifest["sha256"]
    # Anchor the path -> digest map as well as checking every file against it.
    index = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    required(
        manifest["schema"] == 1
        and manifest["hardware"] == PRO
        and len(hashes) == 91
        and sha256(index).hexdigest() == INDEX,
        "wrong PRO 6000 receipt index",
    )
    files = set()
    for path in root.rglob("*"):
        required(not path.is_symlink(), f"unexpected link: {path}")
        if path.is_file() and path != root / "manifest.json":
            files.add(path.relative_to(root).as_posix())
    required(files == hashes.keys(), f"missing or unindexed receipts: {files ^ hashes.keys()}")
    for name, digest in hashes.items():
        required(file_hash(root / name) == digest, f"receipt changed: {name}")


def check_plan(plan, phase, identity, parent, ticks, blocks, labels, builds):
    required(
        plan["phase"] == phase
        and plan["parent_sha256"] == parent
        and plan["identity"] == identity
        and plan["source"] == "vox-debug"
        and plan["clock"] == "CUDA events on owner stream"
        and plan["seed"] == SEED
        and (plan["layers"], plan["ticks"], plan["blocks"]) == (32, ticks, blocks)
        and plan["requested"] == labels
        and not plan["failures"]
        and {k: v["native"] for k, v in plan["setup"].items()} == builds,
        f"{phase}: changed identity, parent, schedule or builds",
    )


def timings(root, lock):
    host = lock["identity"]
    hardware = load(root / "host.json")
    required(
        host["device"] == PRO
        and host["role"] == "development"
        and host["capability"] == [12, 0]
        and all(host[k] == hardware[k] for k in ("device", "torch", "driver", "python", "cuda"))
        and hardware["bf16"] == "PASS",
        "not the development GPU",
    )
    flash = load(root / "flash/installed.json")
    installed = {Path(k).name: v for k, v in flash["sha256"].items()}
    required(
        flash["distribution"] == host["packages"]["flash-attn"]
        and all(
            installed[k] == v
            for k, v in host["external_sha256"].items()
            if k.startswith("flash_attn")
        ),
        "FlashAttention binary or interface differs from the timed installation",
    )
    pilot = load(root / "pilot/plan.json")
    labels = pilot["requested"]
    required(len(labels) == 20 and freeze.full_sweep(pilot), "incomplete pilot sweep")
    builds = {name: setup["native"] for name, setup in pilot["setup"].items()}
    check_plan(pilot, "pilot", host, None, 8, 1, labels, builds)
    development = load(root / "development/plan.json")
    check_plan(
        development,
        "development",
        host,
        file_hash(root / "pilot/summary.json"),
        480,
        12,
        labels,
        builds,
    )
    # select() itself replays benchmark.verify on the unmodified development data.
    required(
        file_hash(root / "frozen.json") == FROZEN and freeze.select(root / "development") == lock,
        "development does not reproduce the recorded freeze",
    )
    confirmation = load(root / "confirmation/plan.json")
    check_plan(
        confirmation,
        "confirmation",
        host,
        FROZEN,
        480,
        12,
        list(lock["settings"].values()),
        lock["builds"],
    )

    # Separate exploratory graph-only pilot. Never select it into the historical freeze.
    latency = load(root / "latency/timing/plan.json")
    graph = load(root / "native/latency/graph.json")
    graph_labels = [name for name in labels if name.endswith(":graph")]
    graph_builds = {k: builds[k] for k in graph_labels}
    graph_builds[lock["settings"]["sass"]] = graph["native"]
    check_plan(latency, "pilot", graph["identity"], None, 480, 12, graph_labels, graph_builds)
    required(
        latency["fixture_sha256"] == confirmation["fixture_sha256"] == lock["fixture_sha256"]
        and graph["identity"]["code_sha256"] != host["code_sha256"]
        and graph["native"]["image_sha256"] != builds[lock["settings"]["sass"]]["image_sha256"],
        "changed debug tape or conflated latency and confirmation",
    )
    counts = {}
    for folder, total in (
        ("pilot", 160),
        ("development", 115200),
        ("confirmation", 28800),
        ("latency/timing", 57600),
    ):
        # benchmark.verify checks every raw block, arm order, latency and summary statistic.
        result = (
            load(root / folder / "summary.json")
            if folder == "development"
            else benchmark.verify(root / folder)
        )
        counts[folder] = sum(s["all"]["n"] for s in result["timings_ms"].values())
        required(
            result["status"] == "COMPLETE"
            and not result["release_qualified"]
            and not result["missing"]
            and counts[folder] == total,
            f"{folder}: timing coverage",
        )
        if folder != "pilot":
            effects = result["full_window_comparisons"]
            required(
                result["selected"] == lock["settings"]
                and effects["sass"]["fastest"] == lock["settings"]["flash_attn"]
                and effects["sass"]["reduction"] < 0 < effects["sass_vs_cuda"]["reduction"],
                f"{folder}: full-window result changed",
            )
    return builds, counts


def listing_text(path, expected):
    receipt = load(path)
    text = "".join(receipt["lines"])
    required(
        sha256(text.encode()).hexdigest() == receipt["sha256"] == expected,
        f"changed listing: {path}",
    )
    return text


def instruction_bytes(listing, symbol):
    """Read only this function. cuobjdump prints low then high 64-bit halves."""
    sections = re.split(r"(?m)^\s*Function\s*:\s*(\S+)\s*$", listing)
    matches = [body for name, body in zip(sections[1::2], sections[2::2]) if name == symbol]
    required(len(matches) == 1, f"missing or ambiguous function: {symbol}")
    pattern = (
        r"/\*([0-9a-fA-F]+)\*/[^\n]*?/\* (0x[0-9a-fA-F]{16}) \*/" r"\s*/\* (0x[0-9a-fA-F]{16}) \*/"
    )
    code = bytearray()
    for offset, low, high in re.findall(pattern, matches[0]):
        required(int(offset, 16) == len(code), f"{symbol}: missing or unordered instruction")
        for half in (low, high):
            code.extend(int(half, 16).to_bytes(8, "little"))
    return bytes(code)


def check_pcs(record, listing, native):
    symbol = native["symbol"]
    code = instruction_bytes(listing, symbol)
    required(
        len(code) == native["words"] * 16 and sha256(code).hexdigest() == native["text_sha256"],
        f"{symbol}: text section mismatch",
    )
    counts = [0] * native["words"]
    for sample in record["samples"]:
        pc, n = sample["pc"], sample["samples"]
        required(
            type(pc) is int
            and 0 <= pc < len(code)
            and pc % 16 == 0
            and type(n) is int
            and n > 0
            and not counts[pc // 16],
            "invalid PC sample",
        )
        counts[pc // 16] = n
    required(
        sampled_words(symbol, code, listing, counts) == record["samples"],
        f"{symbol}: sampled opcode or instruction bytes differ",
    )


def machine(folder, op, host, native):
    record = load(folder / "machine.json")
    build, symbol = record["receipt"], SYMBOLS[op]
    required(
        record["status"] == record["operator_screen"]["status"] == "PASS"
        and record["identity"] == host
        and record["op"] == op
        and record["symbol"] == native["symbol"] == symbol
        and record["loaded_byte_identity"] is True
        and record["loaded_cubin_crc"] > 0
        and record["dropped"] == 0
        and record["replays"] == 64
        and record["observed_sha256"] == build["image_sha256"] == native["image_sha256"]
        and build["sm"] == native["binary_version"] == 120
        and build["source_sha256"] == native["source_sha256"]
        and build["functions"][symbol] == {k: native[k] for k in ("words", "text_sha256")},
        f"{folder.name}: unbound machine evidence",
    )
    listing = folder.with_name("cuda") if op == "cuda2" else folder
    check_pcs(record, listing_text(listing / "cuobjdump.json", record["listing_sha256"]), native)
    if op == "sass":
        listing_text(folder / "scheduled.json", build["scheduled_sha256"])
        report = folder / "legality.jsonl"
        legality(load(report))
        required(
            file_hash(report) == build["legality_sha256"]
            and build["roundtrip"] == "strict"
            and build["instructions"] == native["words"] == len(record["samples"]) == 378,
            "missing SASS coverage or legality evidence",
        )
    return len(record["samples"])


def sanitizer(folder, op, tool, host, native):
    exercise = load(folder / f"{tool}.json")
    log = (folder / f"{tool}.txt").read_text()
    sanitize.check_log(tool, log)
    required(
        exercise["status"] == "PASS"
        and exercise["op"] == op
        and exercise["identity"] == host
        and exercise["native"] == native
        and exercise["cases"] == list(sanitize.CASES)
        and json.dumps(exercise["cases"]) in log.splitlines()
        and log.count("SUMMARY:") == 1,
        f"{op}/{tool}: wrong or incomplete exercise",
    )


def check_graph(graph, layers, backend):
    required(
        graph["status"] == "PASS"
        and graph["ordered_kv"] == "bitwise"
        and graph["backend"] == backend
        and (graph["layers"], graph["ticks"], graph["terminal_rows"]) == (layers, 480, 2076)
        and graph["independent_caches"] == 2
        and graph["captures_per_cache"] == 1
        and len(set(graph["checked_ticks"])) == 20
        and graph["checked_layer_ticks"] == layers * 20,
        f"{backend}: wrong synthetic graph or coverage",
    )


def native_checks(root, host, builds):
    # The early two-layer smokes predate the freeze and some dependency installs.
    # Do not present them as full-stack runs from the later build.
    for backend in (*BACKENDS, "compact"):
        graph = load(root / f"initial/api-{backend}.json")
        name = f"{backend}:{graph['variant']}:graph"
        check_graph(graph, 2, backend)
        required(
            graph["native"] == (None if backend == "compact" else builds[name])
            and graph["identity"]["code_sha256"] != host["code_sha256"],
            "wrong early build",
        )
    base = load(root / "api6-sass.json")
    check_graph(base, 32, "sass")
    required(
        base["identity"] == host and base["native"] == builds["sass:paired:graph"],
        "wrong full-stack SASS build",
    )
    pcs = {}
    for op, variant in NATIVE_VARIANTS.items():
        folder = root / "native" / op
        native = builds[variant + ":graph"]
        required(native == builds[variant + ":eager"], "native image differs by mode")
        pcs[op] = machine(folder, op, host, native)
        for tool in sanitize.TOOLS:
            sanitizer(folder, op, tool, host, native)
    for name in ("latency", "interleaved"):
        folder = root / "native" / name
        graph = load(folder / "graph.json")
        identity = graph["identity"]
        check_graph(graph, 32, "sass")
        required(
            identity == dict(host, code_sha256=identity["code_sha256"])
            and identity != host
            and graph["input_sha256"] == base["input_sha256"]
            and graph["native"]["image_sha256"] != base["native"]["image_sha256"],
            f"{name}: wrong exploratory graph",
        )
        pcs[name] = machine(folder, "sass", identity, graph["native"])
    initial = load(root / "initial/filtered-initcheck.json")
    required(
        initial["status"] == "STOPPED"
        and initial["uninitialized_global_reads"] == 99
        and initial["uninitialized_host_copy_reports"] == 1
        and load(root / "initial/pc-blocked.json")["status"] == "BLOCKED",
        "lost initial negative evidence",
    )
    return pcs


def parity(root, lock, vox):
    proof = load(root / "compact-proof.json")
    encoder = proof["encoder"]
    required(
        proof["identity"] == lock["identity"]
        and proof["vox"] == vox
        and proof["audio"] == "compact:chronological"
        and proof["status"] == "PASS"
        and proof["checked_continuations"] == 480
        and proof["through_row"] == 2076
        and proof["stable_graph_executable"]
        and proof["release_qualified"] is False
        and encoder["release_qualification"] is False,
        "missing separate 480-step compact diagnostic",
    )
    _capture_counts("compact", "diagnostic:compact:chronological", encoder, 480)
    for arm in BACKENDS:
        r = load(root / f"strict/{arm}.json")
        first = r["first_mismatch"]
        step = 150 if arm == "sdpa" else 1
        required(
            r["identity"] == lock["identity"]
            and r["vox"] == vox
            and r["checkpoint_sha256"] == proof["checkpoint_sha256"]
            and r["audio"] == label_for(lock, arm)
            and r["status"] == "FAIL"
            and first["field"] == "hidden"
            and first["decision"] == step
            and first["seen"] == r["through_row"] + 4 == 156 + 4 * step
            and 0 < first["bit_mismatches"] <= first["elements"] == 5120,
            f"{arm}: expected strict BF16 failure not preserved",
        )
    return encoder["audio_binary_sha256"]


def check_delivery(run, exact):
    required(
        run["complete"]
        and run["reused"]
        and not run["unconsumed"]
        and run["clock"] == "paced"
        and run["delay_ms"] == 480
        and run["samples"] == 49600
        and len(run["packets"]) == 155
        and run["pcm_f32le_sha256"] == exact["pcm_f32le_sha256"]
        and run["stop_reason"] == exact["stop_reason"] == "audio-cap"
        and run["final_text"] == exact["final_text"] == run["events"][-1]["text"]
        and run["events"][-1]["kind"] == "final"
        and run["final_text"].strip()
        and len(run["ids"]) == 49
        and run["ids"] == exact["ids"]
        and [t["token"] for t in run["ticks"]] == run["ids"]
        and [t["index"] for t in run["ticks"]] == list(range(49)),
        "paced recording, IDs, text or stop changed",
    )
    for i, packet in enumerate(run["packets"], 1):
        required(
            packet["end_sample"] == 320 * i
            and run["origin_ns"] + i * 20_000_000
            == packet["due_ns"]
            <= packet["ready_ns"]
            <= packet["dequeued_ns"],
            "packet gap or early delivery",
        )
    # Use the scheduled end of PCM, not the later observed EOF callback.
    cutoff = run["origin_ns"] + 62500 * run["samples"]
    commits = [
        e
        for e in run["events"]
        if e["kind"] == "commit" and e["text"].strip() and e["received_ns"] < cutoff
    ]
    required(len(commits) == 6, "expected six nonempty pre-EOF commits")
    return len(commits)


def speech(root, lock):
    folder = root / "speech"
    plan, summaries = load(folder / "plan.json"), load(folder / "deliveries.json")
    required(
        plan["identity"] == lock["identity"]
        and plan["freeze_sha256"] == FROZEN
        and plan["vox"]["revision"] == REVISION
        and plan["vox"]["device"] == PRO
        and plan["input"] == "174-84280-0009"
        and plan["order"] == ["exact", "fused", *BACKENDS]
        and summaries.keys() == set(plan["order"])
        and all(plan[k] == lock[k] for k in ("decoder", "frontend", "delay_ms")),
        "wrong debug speech plan",
    )
    audio_sha = parity(root, lock, plan["vox"])
    exact = load(folder / "exact.json")
    for arm in [*plan["order"], "compact"]:
        if arm == "compact":
            run = load(root / "compact-speech.json")
            label, warm = "diagnostic:compact:chronological", run["warm_graph"]
            required(
                run["graph_reused_after_reset"]
                and run["identity"] == plan["identity"]
                and run["vox"] == plan["vox"]
                and run["file_sha256"] == plan["clip_sha256"],
                "wrong compact speech receipt",
            )
            summary = run
        else:
            run, summary = load(folder / f"{arm}.json"), summaries[arm]
            label, warm = label_for(lock, arm), summary["warmup_graph"]
            required(
                summary["status"] == "COMPLETE"
                and summary["match_exact"] is True
                and summary["label"] == label
                and summary["decisions"] == len(run["ids"])
                and summary["final_text"] == run["final_text"]
                and summary["stop"] == run["stop_reason"]
                and summary["warmup_decisions"] == 218,
                f"{arm}: inconsistent speech summary",
            )
        required(
            check_delivery(run, exact) == summary["commits_before_eof"], f"{arm}: commit count"
        )
        for stats, steps in ((warm, 217), (run["audio"], 48)):
            _capture_counts(arm, label, stats, steps)
            encoder_binding(arm, label, stats, lock["builds"], audio_sha)


def audit(root=ROOT):
    verify_index(root)
    lock = load(root / "frozen.json")
    builds, counts = timings(root, lock)
    pcs = native_checks(root, lock["identity"], builds)
    speech(root, lock)
    return counts, pcs


def main():
    counts, pcs = audit()
    print("PASS: 91 PRO 6000 receipts; raw ticks:", counts)
    print("Distinct sampled PCs:", pcs)
    print("12 clean sanitizer logs; initial filtered initcheck stopped after reports")
    print("8 debug replays: 49 matching IDs, text and stop; 6 pre-EOF commits each")
    print("Strict BF16: all five FAIL; separate compact diagnostic PASS (480 steps)")
    print("Full-window p50: FlashAttention faster than SASS, SASS faster than CUDA")
    print("Development only. Latency is a separate pilot; no release or WER qualification.")


if __name__ == "__main__":
    main()
