"""Single public-clip integration diagnostic. Not held-out, not the gated live study.

Use only with the audited Voxtral patch, the pinned V5-compatible decoder and a
verified development freeze. Replay every backend even if final strings differ.
Never promotes a backend or declares an ASR performance winner.
"""

import argparse
from pathlib import Path
import torch
from audio_sass.evidence import dump, identity, pinned_vox, required, file_hash
from audio_sass.freeze import frozen
from audio_sass.layout import BACKENDS
from audio_sass.qualification import label_for


@torch.inference_mode()
def run(args):
    from vox.assets import cases, identity as vox_identity
    from vox.online import LiveTranscriber
    from bench.live_replay import Client, tape

    pinned_vox()
    board = identity(torch.device("cuda"))
    spec = frozen(args.frozen, board)
    clip, path = next(cases("debug"))
    required(clip["id"] == "174-84280-0009", "not the public diagnostic clip")
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        scope="One warm paced public debug recording per encoder. Not a WER study or a latency comparison.",
        input=clip["id"],
        clip_sha256=file_hash(path),
        identity=board,
        freeze_sha256=file_hash(args.frozen),
        order=["exact", "fused", *BACKENDS],
        decoder="full",
        frontend="processor",
        delay_ms=480,
        vox=vox_identity(),
    )
    dump(args.out / "plan.json", meta)
    engine = LiveTranscriber(audio="exact", decoder="full", frontend="processor")
    warmup = tape(200, engine.layout)
    first = None
    status = {}
    for backend in meta["order"]:
        client = None
        try:
            kind = engine.audio = label_for(spec, backend)
            client = Client(engine, "burst")
            warm = client.burst(warmup)
            client.reuse("paced")
            r = client.paced(path, packet_size=320)
            torch.cuda.synchronize()
            required(r["complete"] and not r["unconsumed"], "dropped or unconsumed input")
            required(r["samples"] == 49600 and len(r["packets"]) == 155, "wrong input count")
            for t in r["packets"]:
                required(t["due_ns"] <= t["ready_ns"] <= t["dequeued_ns"], "early input")
            cutoff = r["origin_ns"] + 62500 * r["samples"]
            before = [
                e
                for e in r["events"]
                if e["kind"] == "commit" and e["text"].strip() and e["received_ns"] < cutoff
            ]
            required(before, "no committed text before EOF")
            if backend in BACKENDS:
                required(
                    r["audio"]["captures"] == 1 and r["audio"]["replays"] == len(r["ids"]) - 1,
                    "did not use one graph per stream",
                )
            key = r["ids"], r["final_text"], r["stop_reason"], r["pcm_f32le_sha256"]
            if backend == "exact":
                first = key
            summary = dict(
                status="COMPLETE",
                label=kind,
                decisions=len(r["ids"]),
                commits_before_eof=len(before),
                first_commit_ms=(before[0]["received_ns"] - r["origin_ns"]) / 1e6,
                final_ms=(r["events"][-1]["received_ns"] - r["origin_ns"]) / 1e6,
                final_text=r["final_text"],
                stop=r["stop_reason"],
                match_exact=key == first if first is not None else None,
                late_steady=sum(
                    t["id_ns"] - t["due_ns"] > 80_000_000
                    for t in r["ticks"]
                    if t["index"] and not t["draining"]
                ),
                warmup_decisions=len(warm["ids"]),
                warmup_graph=warm["audio"],
            )
            dump(args.out / f"{backend}.json", r)
        except Exception as exc:
            summary = dict(status="FAILED", reason=f"{type(exc).__name__}: {exc}")
        finally:
            if client:
                client.close()
        status[backend] = summary
        print(
            backend,
            summary["status"],
            summary.get("match_exact"),
            summary.get("final_text", summary.get("reason")),
            flush=True,
        )
    dump(args.out / "deliveries.json", status)
    required(
        all(s.get("match_exact") is True for s in status.values()), "not all debug results agreed"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
