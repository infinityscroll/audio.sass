"""One experimental encoder integration. Frozen decoder and public debug audio only."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
from audio_sass.cache import _check_qkv, _no_alias
from audio_sass.evidence import dump, identity, pinned_vox, required
from audio_sass.vox_check import strict
from audio_sass.voxtral import VoxtralGraph, _RingState
from vox.audio_graph import AudioGraph
from vox.audio_ops import Ops
from vox.assets import cases, identity as model_identity
from vox.incremental import chunk, encoded
from vox.online import LiveTranscriber
from vox.runtime import pcm
from .bench import Module, Tile


class Integrated(Tile):
    @contextmanager
    def tick(self):
        with self._exclusive():
            stream = torch.cuda.current_stream()
            cursor = 0

            def step(i, q, k, v):
                nonlocal cursor
                self._check_owner()
                required(cursor == i and i < 32, "layer order")
                _check_qkv(q, k, v, self.device)
                _no_alias(self.kv, q, k, v)
                required(not any(t.data_ptr() % 16 for t in (q, k, v)), "misaligned vector")
                self.module.launch(
                    "part8", 6 * 32, 256, stream, self.scratch, q, k, v, self.kv[i], self.positions
                )
                self.module.launch("finish8", 128, 64, stream, self.out[i], self.scratch)
                cursor += 1
                return self.out[i]

            yield step
            required(cursor == 32, "missing layer")
            self.positions.add_(4)


class Candidate(VoxtralGraph):
    def __init__(self, model, mod):
        self.label, self.backend, self.variant = "experimental:tile4:warp8", "tile4", "warp8"
        self.module = mod
        AudioGraph.__init__(self, model)

    def state_type(self, model):
        spec = SimpleNamespace(inputs=SimpleNamespace(device=model.device), layers=32)
        cache = Integrated(spec, self.module, 8)
        cache.native = self.module.build
        return _RingState(model, cache, Ops())

    def stats(self):
        report = super().stats()
        report.update(
            partial_bytes=self._state.cache.scratch.nbytes,
            release_qualified=False,
            region="one encoder graph; two attention kernels per layer",
        )
        return report


@torch.inference_mode()
def run(folder, out):
    from bench.live_replay import Client, tape

    pinned_vox()
    engine = LiveTranscriber(audio="eager", decoder="full", delay_ms=480, frontend="processor")
    clip, path = next(cases("debug"))
    required(clip["id"] == "174-84280-0009", "wrong public input")
    mod = Module(folder)
    out.mkdir(exist_ok=False, parents=True)
    control = Client(engine, "burst")
    try:
        ref = control.burst(pcm(path))
        dump(out / "eager.json", ref)
    finally:
        control.close()
    c = Client(engine, "burst")
    graph = Candidate(engine.model, mod)
    try:
        c.session.backend.audio_graph = graph
        handle = graph._graph.raw_cuda_graph_exec()
        warm = c.burst(tape(200, engine.layout))
        c.reuse("paced")
        delivered = c.paced(path, packet_size=320)
        torch.cuda.synchronize()
        before = sum(
            e["kind"] == "commit"
            and bool(e["text"].strip())
            and e["received_ns"] < delivered["origin_ns"] + 62500 * delivered["samples"]
            for e in delivered["events"]
        )
        equal = all(
            ref[k] == delivered[k]
            for k in ("ids", "stop_reason", "final_text", "pcm_f32le_sha256", "samples")
        )
        delivered.update(
            scope="one public development clip, not WER or comparative latency",
            identity=identity(torch.device("cuda")),
            vox=model_identity(),
            same_as_eager=equal,
            pre_eof_commits=before,
            warm_graph=warm["audio"],
            graph_reused=bool(handle and handle == graph._graph.raw_cuda_graph_exec()),
        )
        dump(out / "tile4.json", delivered)
        print("matched:", equal, "pre-EOF:", before, delivered["final_text"], flush=True)
        required(
            delivered["graph_reused"]
            and delivered["complete"]
            and before > 0
            and not delivered["unconsumed"],
            "incomplete replay",
        )
    finally:
        c.close()
    # A matching transcript is not bit parity. Check the first real continuation independently.
    graph.reset()
    source = pcm(path)
    got = expected = None
    doc = dict(scope="first continuation only", status="INCOMPLETE")
    try:
        for i in range(2):
            batch = chunk(engine.proc, source, i - 1)
            got = graph(batch, got)
            expected = encoded(engine.model, batch, expected)
            strict(got, expected, 156 + 4 * i, doc)
        doc["status"] = "PASS"
    except AssertionError as exc:
        doc.update(status="FAIL", error=str(exc))
    finally:
        dump(out / "first-bit-check.json", doc)
    print("strict check:", doc, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.build, a.out)
