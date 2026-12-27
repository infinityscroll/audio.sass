"""Strict checkpoint parity with the pinned Voxtral dynamic SDPA, debug PCM only."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
from uuid import uuid4
import torch
from .evidence import dump, required, load, identity, file_hash, pinned_vox
from .oracle import same_bits, errors

TICKS = 480  # two 1024-slot physical wraps and more than one entire retained window


def strict(actual, ref, seen, doc):
    state = actual.cache
    required(state.seen == ref.cache.get_seq_length() == seen, "host clock mismatch")
    required(state.positions.tolist() == [list(range(seen, seen + 4))], "device clock mismatch")

    def check(name, got, expected):
        if not same_bits(got, expected):
            doc["first_mismatch"] = dict(field=name, seen=seen, decision=(seen - 156) // 4)
            doc["first_mismatch"].update(errors(got, expected))
            raise AssertionError(f"{name}: strict BF16 gate failed at row {seen}")

    for name in ("conv1", "conv2"):
        check(name, state.padding.layers[name].cache, ref.padding_cache.layers[name].cache)
    check("hidden", actual.last_hidden_state, ref.last_hidden_state)
    check("adapter", actual.pooler_output, ref.pooler_output)
    required(len(ref.cache.layers) == len(state.kv) == 32, "layer count changed")
    for i, layer in enumerate(ref.cache.layers):
        k, v = state.ordered(i)
        check(f"K{i}", k, layer.keys)
        check(f"V{i}", v, layer.values)


@torch.inference_mode()
def run(label, doc, trace):
    import numpy as np
    from vox import assets
    from vox.incremental import chunk, encoded
    from vox.fill_graph import create
    from vox.runtime import load_model, pcm, processor
    from bench.check_audio_graph import TICKS as REFERENCE_TICKS
    from .voxtral import VoxtralGraph

    required(REFERENCE_TICKS == 352, "pinned trace contract changed")
    pinned_vox()
    doc.update(
        identity=identity(torch.device("cuda")),
        vox=assets.identity(),
        checkpoint_sha256=assets.FILES["model.safetensors"],
    )
    source = np.resize(
        np.concatenate([pcm(path) for _, path in assets.cases("debug")]), (TICKS + 12) * 1280
    )
    model = load_model("sdpa")
    proc = processor()
    graph = create(label, model, 39)
    required(isinstance(graph, VoxtralGraph), "adapter not selected")
    handle = graph._graph.raw_cuda_graph_exec()
    required(bool(handle), "missing instantiated graph handle")
    actual = ref = ptrs = outs = None

    def verify_call(decision):
        nonlocal ptrs, outs
        seen = 156 + 4 * decision
        strict(actual, ref, seen, doc)
        addresses = tuple(t.data_ptr() for t in actual.cache.mutable_tensors())
        required(len(addresses) == len(set(addresses)), "aliased persistent buffers")
        required(ptrs is None or ptrs == addresses, "moved persistent buffers")
        ptrs = addresses
        if decision:
            pair = actual.last_hidden_state.data_ptr(), actual.pooler_output.data_ptr()
            required(outs is None or pair == outs, "graph outputs moved")
            outs = pair
        required(handle == graph._graph.raw_cuda_graph_exec(), "graph executable changed")
        doc["through_row"] = seen

    for i in range(TICKS + 1):
        batch = chunk(proc, source, i - 1)
        ref = encoded(model, batch, ref)
        actual = graph(batch, actual)
        verify_call(i)
    stats = graph.stats()
    required(
        stats["captures"] == stats["setup_replays"] == 1
        and not stats["failed"]
        and stats["encoder_positions"] == 156 + 4 * TICKS
        and stats["replays"] == TICKS
        and stats["fill_replays"] == 149
        and stats["eager_fill_ticks"] == 0
        and stats["blocking_h2d_continuations"] == TICKS,
        "wrong capture coverage",
    )
    doc.update(
        encoder=stats,
        checked_continuations=TICKS,
        stable_graph_executable=True,
        gate="finite BF16 bits at every decision: conv tails, hidden, projector, all retained K/V; "
        "host and device cursors, stable buffers and graph executable",
    )
    if trace:
        # Reset and run the pinned 352+2 trace contract. Keep reference checks
        # OUTSIDE the profiler range. The original exact/fused auditor is reused.
        graph.reset()
        actual = ref = None
        for i in range(REFERENCE_TICKS + 1):
            batch = chunk(proc, source, i - 1)
            actual = graph(batch, actual)
            ref = encoded(model, batch, ref)
        seen = 156 + 4 * REFERENCE_TICKS
        strict(actual, ref, seen, doc)
        suffix = [chunk(proc, source, i) for i in (REFERENCE_TICKS, REFERENCE_TICKS + 1)]
        for batch in suffix:
            ref = encoded(model, batch, ref)
        tag = uuid4().hex
        labels = [f"vox.audio.{tag}.{seen + 4 * i}" for i in range(2)]
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for batch, name in zip(suffix, labels, strict=True):
                with torch.cuda.nvtx.range(name):
                    actual = graph(batch, actual)
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        strict(actual, ref, seen + 8, doc)
        required(handle == graph._graph.raw_cuda_graph_exec(), "recapture after reset")
        doc.update(trace_labels=labels, trace_final_encoder_rows=seen + 8)
    doc["peak_with_reference_bytes"] = torch.cuda.max_memory_allocated()


def audit(root):
    from bench.check_audio_graph import audit as upstream_audit

    report = load(root / "proof.json")
    sql = root / "trace.sqlite"
    raw = root / "trace.nsys-rep"
    required(report["status"] == "PASS" and raw.stat().st_size > 0, "missing strict proof or trace")
    with closing(sqlite3.connect(sql.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        result = upstream_audit(db, report)
        if report["encoder"]["native"] is not None:
            symbol = report["encoder"]["native"]["symbol"]
            counts = db.execute(
                """SELECT count(*),count(distinct k.graphNodeId)
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                WHERE s.value=? AND k.graphId>0""",
                (symbol,),
            ).fetchone()
            required(tuple(counts) == (64, 32), "native layer count differs from 2 x 32")
            result["native_per_replay"] = 32
    result.update(
        status="PASS",
        proof_sha256=file_hash(root / "proof.json"),
        raw_sha256=file_hash(raw),
        sqlite_sha256=file_hash(sql),
    )
    dump(root / "trace.json", result)
    print(result["kernel_nodes_per_replay"], "verified nodes per replay;", result["warnings"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio")
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--trace", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = p.parse_args()
    if args.audit:
        audit(args.out)
        return
    if not args.audio or not args.audio.startswith("audio-sass:"):
        p.error("specify an opt-in --audio audio-sass:BACKEND[:VARIANT]")
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "proof.json"
    required(not target.exists(), "existing evidence")
    doc = dict(audio=args.audio, scope="cyclic debug PCM only, strict audio parity, no decoder timing")
    try:
        run(args.audio, doc, args.trace)
    except BaseException as exc:
        dump(target, dict(doc, status="FAIL", error=f"{type(exc).__name__}: {exc}"))
        raise
    dump(target, dict(doc, status="PASS"))
    print("PASS", TICKS, "continuations")


if __name__ == "__main__":
    main()
