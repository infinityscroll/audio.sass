"""Separate paired, paced dev clip using the installed Ordered4 v1 client.

Keep module imports light: the independent PCM sender uses multiprocessing
spawn and must never load the model. Timestamps saved relative to source start.
"""

import argparse
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import json
import sys

ARMS = ("fused", "ordered4")
N = 6
SAMPLES = 254720
PACKET = 320
CLIP = "1673-143396-0006"


def require(x, reason):
    if not x:
        raise ValueError(reason)


def hashvalue(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def record(run, graph, b, i, j, arm):
    from bench.resident import check_counts
    from audio_sass_ordered4.replay import _coverage

    require(
        run["complete"]
        and not run["unconsumed"]
        and run["samples"] == SAMPLES
        and run["clock"] == "paced"
        and run["delay_ms"] == 480
        and b.audio_graph is graph
        and run["audio"] == graph.stats()
        and b.owner.frontend == "cached"
        and b.owner.mode == "full"
        and b.owner.profile == "none"
        and not b.capture_ms,
        "invalid client",
    )
    steps = len(run["ids"]) - 1
    if arm == "fused":
        check_counts("fused/full/cached", run["audio"], steps)
    else:
        _coverage(run["audio"], "v1", steps)
    require(b.native.position == int(b.native.ctrl[1].item()) == 39 + steps, "decoder cursor")
    t0 = run["origin_ns"]

    def stamps(row, keys):
        return [row[k] - t0 if k in row else None for k in keys]

    packets = [
        (p["end_sample"], *stamps(p, ("due_ns", "ready_ns", "dequeued_ns"))) for p in run["packets"]
    ]
    ticks = [
        (
            t["index"],
            t["required"],
            t["draining"],
            *stamps(t, ("ready_ns", "begin_ns", "id_ns", "delivered_ns")),
        )
        for t in run["ticks"]
    ]
    events = [
        (e["index"], e["kind"], bool(e["text"].strip()), e["draining"], e["received_ns"] - t0)
        for e in run["events"]
    ]
    payload = [
        (e["index"], e["kind"], e["text"], e["draining"], e["audio_samples"]) for e in run["events"]
    ]
    return dict(
        block=i,
        slot=j,
        arm=arm,
        selection=run["audio"]["kind"],
        captures=run["audio"]["captures"],
        replays=run["audio"]["replays"],
        pcm_sha256=run["pcm_f32le_sha256"],
        ids_sha256=hashvalue(run["ids"]),
        text_sha256=hashvalue(run["final_text"]),
        callbacks_sha256=hashvalue(payload),
        stop=run["stop_reason"],
        packets=packets,
        ticks=ticks,
        events=events,
        final_ns=run["final_ns"] - t0,
        eof_ns=run["eof_ns"] - t0,
        high_water=run["peak_pending_samples"],
        setup_ms=run["session_setup_ms"],
    )


def samples(row):
    packets = row["packets"]
    ticks = row["ticks"]
    events = row["events"]
    require(
        len(packets) * PACKET == SAMPLES
        and row["eof_ns"] >= packets[-1][-1]
        and row["final_ns"] >= row["eof_ns"],
        "missing input",
    )
    for i, (end, due, ready, dequeued) in enumerate(packets, 1):
        require(end == i * PACKET and end * 62500 == due <= ready <= dequeued, "invalid packet")
    require(
        row["stop"] == "audio-cap"
        and len(ticks) == 209
        and row["replays"] == 208
        and (row["selection"], row["captures"])
        == (("fused", 150) if row["arm"] == "fused" else ("experimental:ordered4:v1", 1)),
        "wrong graph or incomplete output",
    )
    measured = dict(
        ready_to_commit=[],
        ready_to_text=[],
        scheduled_to_id=[],
        ready_to_delivery=[],
        ready_to_id=[],
        input_jitter=[],
        due_to_commit=[],
    )
    for i, (idx, end, draining, ready, begin, host, delivered) in enumerate(ticks):
        require(
            i == idx
            and end == (9000 if not i else (7 + i) * 1280 + 200)
            and draining == (end > SAMPLES)
            and 0 < begin <= host <= delivered <= row["final_ns"],
            "invalid tick",
        )
        if draining:
            require(ready is None and begin >= row["eof_ns"], "invalid drain")
            continue
        packet = packets[(end - 1) // PACKET]
        require(packet[2] == ready and packet[3] <= begin, "wrong releasing packet")
        if not i:
            continue
        measured["scheduled_to_id"].append((host - end * 62500) / 1e6)
        measured["ready_to_id"].append((host - ready) / 1e6)
        measured["ready_to_delivery"].append((delivered - ready) / 1e6)
    for idx, kind, visible, draining, received in events:
        _, end, d, ready, _, host, delivered = ticks[idx]
        require(d == draining and host <= received <= row["final_ns"], "callback chronology")
        if draining or not visible or kind == "final":
            continue
        require(received <= delivered and kind in ("partial", "commit"), "undelivered text")
        measured["ready_to_text"].append((received - ready) / 1e6)
        if kind == "commit":
            measured["ready_to_commit"].append((received - ready) / 1e6)
            measured["due_to_commit"].append((received - end * 62500) / 1e6)
    measured["input_jitter"] = [(p[2] - p[1]) / 1e6 for p in packets]
    require(
        len(measured["scheduled_to_id"]) == 191 and measured["ready_to_commit"], "empty coverage"
    )
    return measured


def summarize(folder):
    from audio_sass.evidence import load, file_hash
    from audio_sass.statistics import describe, paired, balance

    plan = load(folder / "plan.json")
    require(
        plan["source_sha256"] == file_hash(__file__)
        and plan["order"] == balance(ARMS, N)
        and plan["clip"] == CLIP,
        "wrong source or order",
    )
    records = [json.loads(r) for r in (folder / "visits.jsonl").read_text().splitlines()]
    require(len(records) == 2 * N, "missing visit")
    grouped = {}
    final = {a: [] for a in ARMS}
    for k, r in enumerate(records):
        i, j = divmod(k, 2)
        arm = plan["order"][i][j]
        require(
            [r["block"], r["slot"], r["arm"]] == [i, j, arm]
            and all(
                r[key] == records[0][key]
                for key in ("stop", "ids_sha256", "text_sha256", "callbacks_sha256", "pcm_sha256")
            ),
            "unmatched visit",
        )
        for metric, values in samples(r).items():
            grouped.setdefault(metric, {a: [] for a in ARMS})[arm].append(values)
        final[arm].append((r["final_ns"] - SAMPLES * 62500) / 1e6)
    metrics = {}
    for key, x in grouped.items():
        flat = {a: [v for b in x[a] for v in b] for a in ARMS}
        q = {a: describe(flat[a]) for a in ARMS}
        if key != "input_jitter":
            q["effect_p95"] = paired(x, ["fused"], "ordered4", percentile=95)
        metrics[key] = q
    return dict(
        scope=plan["scope"],
        units="ms",
        pairs=N,
        intervention="Ordered4 v1 vs fused",
        metrics=metrics,
        visits_sha256=file_hash(folder / "visits.jsonl"),
        plan_sha256=file_hash(folder / "plan.json"),
        misses_over_80ms={
            a: sum(v > 80 for block in grouped["scheduled_to_id"][a] for v in block) for a in ARMS
        },
        finalization={a: describe(v) for a, v in final.items()},
        dropped_samples=0,
    )


def run(args):
    import torch
    import audio_sass_ordered4 as installed
    from audio_sass_ordered4.replay import _compare
    from audio_sass.evidence import dump, load, identity, file_hash
    from audio_sass.statistics import balance
    from bench.live_replay import Client
    from vox.runtime import pcm
    from vox.assets import cases
    from vox.fill_graph import create

    receipt = load(args.installed)
    require(
        receipt["status"] == "PASS"
        and receipt["installed"][1] == installed.__version__
        and Path(installed.__file__).is_relative_to(Path(sys.prefix)),
        "need tested installation",
    )
    engine = installed.load(args.build)
    original = engine._graph
    require(original.stats()["native"]["image_sha256"] == receipt["image_sha256"], "changed binary")
    graphs = {"ordered4": original, "fused": create("fused", engine._owner.model, 39)}
    (path,) = tuple(p for r, p in cases("debug") if r["id"] == CLIP)
    plan = dict(
        order=balance(ARMS, N),
        clip=CLIP,
        clip_sha256=file_hash(path),
        samples=SAMPLES,
        packet=PACKET,
        source_sha256=file_hash(__file__),
        installed_sha256=file_hash(args.installed),
        identity=identity(torch.device("cuda")),
        primary="p95 ready_to_commit: release of the required PCM packet to the nonempty committed-text callback (non-drain).",
        scope="Development: one repeated 15.92 s public clip, six paired visits. Milliseconds from the sender timestamp before enqueue. Not word-end or independent WER. 480 ms model delay, direct decoder and cached CPU frontend.",
    )
    dump(args.out / "plan.json", plan)
    with closing(Client(engine, "burst")) as client, (args.out / "visits.jsonl").open("x") as fp:
        b = client.session.backend
        require(b.audio_graph is original, "not installed graph")
        reference = client.burst(pcm(path))
        b.audio_graph = graphs["fused"]
        client.reuse("burst")
        _compare(reference, client.burst(pcm(path)))
        for i, block in enumerate(plan["order"]):
            for j, arm in enumerate(block):
                torch.cuda.synchronize()
                b.audio_graph = graphs[arm]
                client.reuse("paced")
                r = client.paced(path, packet_size=PACKET)
                torch.cuda.synchronize()
                _compare(reference, r)
                row = record(r, graphs[arm], b, i, j, arm)
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=fp, flush=True)
                metric = samples(row)
                print(
                    i,
                    arm,
                    "commits",
                    len(metric["ready_to_commit"]),
                    "steady ticks",
                    len(metric["scheduled_to_id"]),
                    flush=True,
                )
    d = summarize(args.out)
    dump(args.out / "summary.json", d)
    print(d["metrics"]["ready_to_commit"], d["misses_over_80ms"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("build", "installed", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args)
