#!/usr/bin/env python3
"""Extract only aggregate timings from the two already-collected encoder replays."""
import argparse
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3
import subprocess

REVISION = "d6dbb708a17232048d2476b2d3917b0732c4cb13"


def profile(repo, sql):
    def read(path):
        ref = f"{REVISION}:results/live/{path}.json"
        return json.loads(subprocess.check_output(["git", "-C", repo, "show", ref]))

    a = read("board-a/proof/audio-graph")
    receipt = read("board-a/proof/audio-graph-trace")
    b = read("board-b/fused-encoder/audio-graph")
    fused = read("board-b/fused-encoder/audio-graph-trace")
    if not all(d["status"] == "PASS" for d in (a, receipt, b, fused)):
        raise ValueError("incomplete prior receipts")
    with sql.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != receipt["sqlite_sha256"]:
            raise ValueError("requires the pre-fusion board-a encoder trace, not a different profile")
    columns = ("attention", "gather", "append")
    kernels = (
        "fmha_cutlassF_bf16_aligned_64x64_rf_sm80(",
        "_cuda_scatter_gather_internal_kernel<(bool)0,",
        "index_copy_kernel_impl<at::native::OpaqueType<(int)2>",
    )
    shots = []
    with closing(sqlite3.connect(sql.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        q = """SELECT k.correlationId,s.value,count(*),sum(k.end-k.start),min(k.start)
                 FROM CUPTI_ACTIVITY_KIND_KERNEL AS k JOIN StringIds AS s ON s.id=k.demangledName
                GROUP BY k.correlationId,s.value ORDER BY 5"""
        launches = {}
        for cid, name, count, ns, _ in db.execute(q):
            row = launches.setdefault(
                cid, {c: {"kernel_count": 0, "sum_ns": 0} for c in (*columns, "other")}
            )
            bucket = next((c for c, pattern in zip(columns, kernels) if pattern in name), "other")
            row[bucket]["kernel_count"] += count
            row[bucket]["sum_ns"] += ns
        for row in launches.values():
            counts = [row[c]["kernel_count"] for c in columns]
            if counts != [32, 32, 64] or sum(v["kernel_count"] for v in row.values()) != 1802:
                raise ValueError("unexpected historical kernel signature")
            shots.append(row)
    if len(shots) != 2 or len(shots) != receipt["graph_launches"]:
        raise ValueError("unexpected number of graph invocations")
    total = sum(d["sum_ns"] for shot in shots for d in shot.values())
    target = sum(shot[c]["sum_ns"] for c in columns for shot in shots)
    full = read("board-a/critical/graph-full.profile")
    if full["status"] != "OK":
        raise ValueError("flagged critical-path profile")
    return {
        "scope": "Prior work only. Separate PRO 6000 development runs; no audio_sass, no RTX 5090.",
        "revision": REVISION,
        "board_a": {
            "device": a["device"],
            "sqlite_sha256": receipt["sqlite_sha256"],
            "collection_warnings": receipt["warnings"],
            "attribution": dict(zip(columns, kernels)),
            "full_window_graph": shots,
            "target_groups_mean_ms_per_32_layers": target / 2e6,
            "fraction_of_summed_kernel_durations": target / total,
            "critical_graph_full_separate_run": {
                phase: {
                    k: {"ticks": v["ranges"], "mean_ms": v["mean_ms"]}
                    for k, v in group["phases"].items()
                    if k in ("encoder", "decoder")
                }
                for phase, group in full["steady_by_encoder_window"].items()
            },
        },
        "board_b": {
            "device": b["device"],
            "reference": "fused, exact shapes",
            "captures": b["encoder"]["captures"],
            "setup_ms": b["encoder"]["setup_ms"],
            "parity_continuations": b["checked_continuations"],
            "kernel_nodes_per_replay": fused["kernel_nodes_per_replay"],
            "collection_warnings": fused["warnings"],
        },
        "limits": "Sum, not union, wall latency or a speedup. Gather identification by implementation, "
        "launch count and pinned source. No timing extrapolation to fused or external controls.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("sqlite", type=Path)
    args = parser.parse_args()
    print(json.dumps(profile(args.repo, args.sqlite), indent=2, allow_nan=False))
