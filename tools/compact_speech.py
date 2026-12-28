"""Paced speech on one graph. Run with the pinned adapter and public debug inputs."""

import argparse
from pathlib import Path
import torch
from audio_sass.compact import compact_graph
from audio_sass.evidence import dump, identity, pinned_vox, required, file_hash


def attach(session):
    """Opt into chronological compaction before the stream accepts its first packet."""
    b = session.backend
    if b.owner.audio != "eager" or b.expected or b.audio_graph is not None or session.ids:
        raise RuntimeError("need a fresh unstarted eager encoder session")
    b.audio_graph = compact_graph(b.owner.model)
    return b.audio_graph


@torch.inference_mode()
def run(out):
    from vox.assets import cases, identity as model_identity
    from vox.online import LiveTranscriber
    from bench.live_replay import Client, tape

    pinned_vox()
    clip, path = next(cases("debug"))
    required(clip["id"] == "174-84280-0009", "expected the 3.1 s public clip")
    engine = LiveTranscriber(audio="eager", decoder="full", delay_ms=480, frontend="processor")
    c = Client(engine, "burst")
    try:
        graph = attach(c.session)
        handle = graph._graph.raw_cuda_graph_exec()
        warm = c.burst(tape(200, engine.layout))
        c.reuse("paced")
        c.show = True
        r = c.paced(path, packet_size=320)
        torch.cuda.synchronize()
        required(handle and handle == graph._graph.raw_cuda_graph_exec(), "graph changed")
        required(
            r["audio"]["captures"] == 1 and r["audio"]["replays"] == len(r["ids"]) - 1,
            "wrong replay count",
        )
        required(
            warm["audio"]["replays"] > 149 and warm["audio"]["fill_replays"] == 149,
            "not exercised through saturation",
        )
        required(r["complete"] and not r["unconsumed"] and len(r["packets"]) == 155, "input loss")
        n = sum(
            e["kind"] == "commit"
            and bool(e["text"].strip())
            and e["received_ns"] < r["origin_ns"] + 62500 * r["samples"]
            for e in r["events"]
        )
        required(n > 0, "no word before EOF")
        r.update(
            identity=identity(torch.device("cuda")),
            vox=model_identity(),
            file_sha256=file_hash(path),
            commits_before_eof=n,
            warm_graph=warm["audio"],
            graph_reused_after_reset=True,
            scope="single public debug replay with printing enabled; not timing data",
        )
        dump(out, r)
        print(r["final_text"], n, "pre-EOF commits")
    finally:
        c.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
