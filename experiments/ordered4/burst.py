"""Compare three exact audio graphs inside the same resident Voxtral client.

Exploratory unpaced service diagnostic, separate from the operator protocol.
All arms share one model, direct decoder, cached CPU frontend and callback code.
No fixed-size graph substitution on an in-progress stream.
"""

import argparse
from pathlib import Path
from hashlib import sha256
from contextlib import closing
import json
import numpy as np
import torch

from audio_sass.evidence import identity, dump, file_hash, load, pinned_vox, required
from audio_sass.statistics import balance, describe, paired, SEED, DRAWS
from audio_sass.compact import compact_graph
from .replay import ordered_graph, _compare

LABELS = ("fused", "compact", "ordered4")
BLOCKS, TICKS = 12, 200


def fingerprint(obj):
    return sha256(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def extract(run, label, client, graph, block, slot):
    from bench.resident import check_counts, memory

    b = client.session.backend
    s = run["audio"]
    count = len(run["ids"]) - 1
    required(
        b.audio_graph is graph
        and b.owner.mode == "full"
        and b.owner.frontend == "cached"
        and s == graph.stats()
        and b.owner.profile == "none"
        and not b.capture_ms,
        "wrong selection",
    )
    if label == "fused":
        check_counts("fused/full/cached", s, count)
    else:
        expected = (
            "diagnostic:compact:chronological" if label == "compact" else "experimental:ordered4:v1"
        )
        required(
            s["kind"] == expected
            and s["captures"] == s["setup_replays"] == s["eager_prefills"] == 1
            and s["fill_replays"] == 149
            and s["replays"] == s["blocking_h2d_continuations"] == count
            and s["encoder_positions"] == 156 + 4 * count
            and not s["failed"],
            "incorrect audio capture",
        )
    native = b.native
    required(
        run["clock"] == "burst"
        and run["complete"]
        and not run["unconsumed"]
        and run["delay_ms"] == 480
        and native.position == int(native.ctrl[1].item()) == 39 + count,
        "bad completion",
    )
    ticks = run["ticks"]
    steady = [x for x in ticks if x["index"] and not x["draining"]]
    required(
        len(steady) == TICKS
        and all(
            t["index"] == i and t["begin_ns"] <= t["id_ns"] <= t["delivered_ns"]
            for i, t in enumerate(ticks)
        ),
        "clock",
    )
    events = [
        (e["kind"], e["index"], e["text"], e["draining"], e["audio_samples"]) for e in run["events"]
    ]
    return dict(
        label=label,
        block=block,
        slot=slot,
        pcm_sha256=run["pcm_f32le_sha256"],
        ids_sha256=fingerprint(run["ids"]),
        text_sha256=fingerprint(run["final_text"]),
        callbacks_sha256=fingerprint(events),
        decisions=len(run["ids"]),
        stop=run["stop_reason"],
        drain=count - TICKS,
        end_cursor=native.position,
        callbacks=len(events),
        commits=sum(e[0] == "commit" for e in events),
        captures=s["captures"],
        replays=s["replays"],
        graph=s["kind"],
        samples=run["samples"],
        used_bytes=memory(),
        reset_ms=run["session_setup_ms"],
        service_ns=[x["delivered_ns"] - x["begin_ns"] for x in steady],
        id_ns=[x["id_ns"] - x["begin_ns"] for x in steady],
        prefix_ns=ticks[0]["delivered_ns"] - ticks[0]["begin_ns"],
        drain_ns=run["final_ns"] - run["eof_ns"],
        wall_ns=run["final_ns"] - run["origin_ns"],
    )


def summarize(folder):
    plan = load(folder / "plan.json")
    required(
        plan["source_sha256"] == file_hash(__file__)
        and plan["order"] == balance(LABELS, BLOCKS)
        and plan["ticks"] == TICKS
        and plan["frontend"] == "cached"
        and plan["decoder"] == "full"
        and plan["delay_ms"] == 480,
        "wrong protocol",
    )
    rows = [json.loads(line) for line in (folder / "raw.jsonl").read_text().splitlines()]
    required(len(rows) == (BLOCKS + 1) * len(LABELS), "incomplete")
    keys = (
        "pcm_sha256",
        "ids_sha256",
        "text_sha256",
        "callbacks_sha256",
        "decisions",
        "stop",
        "drain",
        "end_cursor",
        "callbacks",
        "commits",
        "samples",
    )
    x = {name: [] for name in LABELS}
    all_ms = {name: [] for name in LABELS}
    for i, row in enumerate(rows):
        b, k = divmod(i, len(LABELS))
        arm = (LABELS if b == 0 else plan["order"][b - 1])[k]
        required(
            row["block"] == b - 1
            and row["slot"] == k
            and arm == row["label"]
            and all(row[key] == rows[0][key] for key in keys)
            and row["stop"] == "audio-cap"
            and row["end_cursor"] == 38 + row["decisions"]
            and row["replays"] == row["decisions"] - 1
            and row["captures"] == (150 if arm == "fused" else 1)
            and len(row["service_ns"]) == len(row["id_ns"]) == TICKS
            and all(
                type(a) is type(c) is int and 0 < a <= c
                for a, c in zip(row["id_ns"], row["service_ns"])
            )
            and row["wall_ns"] >= sum(row["service_ns"]) + row["prefix_ns"]
            and row["used_bytes"] < 30 * 2**30,
            "changed outcomes or invalid clock",
        )
        if b:
            x[arm].append([a / 1e6 for a in row["service_ns"]])
            all_ms[arm].append(row["wall_ns"] / 1e6)
    report = dict(
        units="ms",
        labels=LABELS,
        pairs=BLOCKS,
        ticks_per_visit=TICKS,
        raw_sha256=file_hash(folder / "raw.jsonl"),
        plan_sha256=file_hash(folder / "plan.json"),
        scope=plan["scope"],
        service={a: describe(np.ravel(x[a])) for a in x},
        wall={a: describe(all_ms[a]) for a in x},
        effects={},
    )
    weights = np.random.default_rng(SEED).multinomial(BLOCKS, [1 / BLOCKS] * BLOCKS, size=DRAWS)
    for control in LABELS[:-1]:
        a, b = [np.mean(x[k], axis=1) for k in ("ordered4", control)]
        effects = 1 - (weights @ a) / (weights @ b)
        report["effects"][control] = dict(
            steady_mean_reduction=1 - a.mean() / b.mean(),
            mean_paired_95=np.quantile(effects, [0.025, 0.975], method="inverted_cdf").tolist(),
            p95_service=paired(x, [control], "ordered4", percentile=95),
            faster_blocks=int((a < b).sum()),
        )
    return report


@torch.inference_mode()
def run(args):
    from vox import assets
    from vox.online import LiveTranscriber
    from vox.fill_graph import create
    from bench.live_replay import Client, tape
    from bench.resident import memory

    pinned_vox()
    proof = load(args.pass_record)
    required(
        proof["status"] == "PASS"
        and proof["variant"] == "v1"
        and proof["checked_continuations"] == 480
        and proof["speech"]["same_as_eager"]
        and proof["vox"] == assets.identity()
        and proof["identity"] == identity(torch.device("cuda")),
        "missing matching state proof",
    )
    engine = LiveTranscriber(audio="eager", frontend="cached", decoder="full", delay_ms=480)
    data = tape(TICKS, engine.layout)
    graphs = dict(
        fused=create("fused", engine.model, 39),
        compact=compact_graph(engine.model),
        ordered4=ordered_graph(engine.model, args.build, "v1"),
    )
    stats = {k: g.stats() for k, g in graphs.items()}
    required(stats["ordered4"]["native"] == proof["encoder"]["native"], "different image")
    plan = dict(
        source_sha256=file_hash(__file__),
        proof_sha256=file_hash(args.pass_record),
        identity=proof["identity"],
        vox=proof["vox"],
        scope="Unpaced cyclic dev-clean PCM. Per-tick service from processing start to client delivery, excluding prefill and drain. Wall includes both. Serial arms, one request at a time. Not scheduled or acoustic word delay, WER or a new speaker sample.",
        order=balance(LABELS, BLOCKS),
        warmup=LABELS,
        delay_ms=480,
        decoder="full",
        frontend="cached",
        ticks=TICKS,
        audio_setup=stats,
        registered_bytes=memory(),
        seed=SEED,
        draws=DRAWS,
    )
    dump(args.out / "plan.json", plan)
    with closing(Client(engine, "burst")) as client, (args.out / "raw.jsonl").open("x") as fp:
        backend = client.session.backend
        ref = None
        for block, visit in enumerate([LABELS] + plan["order"]):
            for slot, arm in enumerate(visit):
                torch.cuda.synchronize()
                backend.audio_graph = graphs[arm]
                if ref is not None:
                    client.reuse("burst")
                torch.cuda.synchronize()
                record = client.burst(data)
                torch.cuda.synchronize()
                if ref is None:
                    ref = record
                _compare(ref, record)
                row = extract(record, arm, client, graphs[arm], block - 1, slot)
                print(json.dumps(row, allow_nan=False), file=fp, flush=True)
                print(
                    block - 1,
                    arm,
                    len(row["service_ns"]),
                    round(np.mean(row["service_ns"]) / 1e6, 4),
                    flush=True,
                )
    summary = summarize(args.out)
    dump(args.out / "summary.json", summary)
    print(summary["service"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--pass-record", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    run(args)
