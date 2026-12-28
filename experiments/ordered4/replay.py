"""Opt-in Ordered4 diagnostic: strict real encoder replay, then paced public speech.

Run against a trusted local build and the pinned, patched Voxtral checkout. The
fresh --out directory receives proof.json, including on the first failed gate.
No registration, changes to the decoder, or fallback to another attention path.
"""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from uuid import uuid4

import numpy as np
import torch
from audio_sass.evidence import dump, file_hash, identity, pinned_vox
from audio_sass.layout import D, DIRECT, H, LAYERS, Q
from audio_sass.vox_check import TICKS, strict

PREFIX = 156
CLIPS = ("174-84280-0009", "1673-143396-0006")
SAMPLES, DECISIONS, PACKET = 49600, 49, 320


class _GateError(AssertionError):
    """Only fixed field names from this file are safe to put in a receipt."""


def _require(ok, field):
    if not ok:
        raise _GateError(field)


def ordered_graph(model, build, variant="v1"):
    """Capture one owned session. Pass the build directory, not a kernel image.

    Like VoxtralGraph, outputs are borrowed on the caller's stream until the
    next call. reset() reuses the executable; the next input must be a prefix.
    """
    from vox.audio_graph import AudioGraph
    from vox.audio_ops import Ops
    from audio_sass.voxtral import VoxtralGraph, _RingState
    from .driver import Module, OrderedCache

    class State(_RingState):
        def mutable_tensors(self):
            yield from super().mutable_tensors()
            yield self.cache.work

    class Graph(VoxtralGraph):
        def __init__(self):
            self.backend, self.variant = "ordered4", variant
            self.label = f"experimental:ordered4:{variant}"
            # Bypass only the registry parser. Keep the pinned model guards,
            # chain, capture stream, host staging and fill-to-replay dispatch.
            AudioGraph.__init__(self, model)

        def state_type(self, model):
            cfg = model.model.audio_tower.config
            _require(
                (cfg.hidden_act, cfg.num_attention_heads, cfg.intermediate_size, cfg.rms_norm_eps)
                == ("silu", H, 5120, 1e-5),
                "audio tower",
            )
            self.module = Module(Path(build))
            cache = OrderedCache(
                device=model.device, layers=LAYERS, module=self.module, variant=variant
            )
            _require(
                cache.capacity == DIRECT == 1024
                and cache.kv.shape == (LAYERS, 2, H, DIRECT, D)
                and cache.kv.dtype == torch.bfloat16
                and cache.kv.is_contiguous()
                and cache.positions.shape == (1, Q)
                and cache.positions.dtype == torch.int64
                and cache.device == model.device,
                "KV layout",
            )
            return State(model, cache, Ops())

        def stats(self):
            r = super().stats()
            state = self._state
            buffers = tuple(state.mutable_tensors())
            r.update(
                capacity=state.cache.capacity,
                work_bytes=state.cache.work.nbytes,
                mutable_bytes=sum(t.nbytes for t in buffers),
                mutable_buffers=len(buffers),
                release_qualified=False,
            )
            return r

    return Graph()


def _spans(tensors):
    # Comparing just data_ptr() misses partially overlapping views.
    spans = []
    for t in tensors:
        _require(t.nbytes and t.data_ptr(), "empty buffer")
        # Native RMS preserves the dense [1,4,1280] stride (5120,1,4).
        # A dense permutation also occupies exactly nbytes starting at data_ptr.
        width = 1
        for stride, size in sorted(zip(t.stride(), t.shape)):
            if size > 1:
                _require(stride == width, "non-dense buffer")
                width *= size
        spans.append((t.data_ptr(), t.data_ptr() + t.nbytes))
    ordered = sorted(spans)
    _require(all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])), "storage alias")
    return spans  # preserve field order so a buffer swap also fails


def _binding(graph, decoder=None):
    """Process-local invariants only; never persist handles or addresses."""
    state, out = graph._state, graph._captured
    handle = graph._graph.raw_cuda_graph_exec()
    _require(bool(handle), "graph executable")
    _require(
        state.kv is state.cache.kv and state.positions is state.cache.positions, "cache binding"
    )
    tensors = [*state.mutable_tensors(), out.last_hidden_state, out.pooler_output]
    _require(any(t is state.cache.work for t in tensors), "missing shared scratch")
    if decoder is not None:
        tensors.extend(
            (
                decoder.audio,
                decoder.ctrl,
                decoder.kv,
                decoder.scores,
                decoder.scratch,
                decoder.logits,
            )
        )
    _require(all(t.device == state.kv.device for t in tensors), "buffer device")
    return handle, graph._host.data_ptr(), _spans(tensors)


def _coverage(stats, variant, ticks):
    _require(
        stats["kind"] == f"experimental:ordered4:{variant}"
        and stats["variant"] == variant
        and stats["backend"] == "ordered4"
        and stats["native"]
        and stats["native"].get("selected") == variant
        and stats["captures"] == stats["setup_replays"] == stats["eager_prefills"] == 1
        and stats["setup_device_cursor_check"]
        and not stats["failed"]
        and stats["prefix_positions"] == PREFIX
        and stats["replays"]
        == stats["staged_continuations"]
        == stats["blocking_h2d_continuations"]
        == ticks
        and stats["fill_replays"] == min(149, ticks)
        and stats["eager_fill_ticks"] == stats["cuda_cast_continuations"] == 0
        and stats["encoder_positions"] == PREFIX + Q * ticks,
        "capture coverage",
    )


def _sequence(engine, graph, binding, source, ticks, doc):
    from vox.incremental import chunk, encoded

    actual = ref = None
    for i in range(ticks + 1):
        doc["decision"] = i
        batch = chunk(engine.proc, source, i - 1)
        ref = encoded(engine.model, batch, ref)
        actual = graph(batch, actual)
        seen = PREFIX + Q * i
        doc["encoder"] = graph.stats()
        strict(actual, ref, seen, doc)
        _require(
            actual.cache is graph._state and _binding(graph) == binding, "storage or graph moved"
        )
        if i:
            _require(
                actual.last_hidden_state is graph._captured.last_hidden_state
                and actual.pooler_output is graph._captured.pooler_output,
                "captured outputs changed",
            )
        _coverage(doc["encoder"], graph.variant, i)
        doc.update(through_row=seen, checked_continuations=i)
    del doc["decision"]
    doc.update(stable_graph_executable=True, stable_disjoint_buffers=True)


def _profile(engine, graph, binding, source, doc):
    """Reproduce bench.check_audio_graph.audit's 352 + 2 Nsight contract."""
    from bench.check_audio_graph import TICKS as warm
    from vox.incremental import chunk, encoded

    _require(warm == 352, "profile contract")
    graph.reset()
    actual = ref = None
    for i in range(warm + 1):
        batch = chunk(engine.proc, source, i - 1)
        ref = encoded(engine.model, batch, ref)
        actual = graph(batch, actual)
    seen = PREFIX + Q * warm
    strict(actual, ref, seen, doc)
    suffix = [chunk(engine.proc, source, i) for i in (warm, warm + 1)]
    for batch in suffix:
        ref = encoded(engine.model, batch, ref)
    tag = uuid4().hex
    labels = [f"vox.audio.{tag}.{seen + i * Q}" for i in range(2)]
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    try:
        for batch, name in zip(suffix, labels, strict=True):
            with torch.cuda.nvtx.range(name):
                actual = graph(batch, actual)
        torch.cuda.synchronize()
    finally:
        torch.cuda.profiler.stop()
    strict(actual, ref, seen + 2 * Q, doc)
    _require(_binding(graph) == binding, "profile recapture")
    _coverage(graph.stats(), graph.variant, warm + 2)
    doc.update(trace_labels=labels, trace_final_encoder_rows=seen + 2 * Q)


def _receipt(run, layout):
    """Check the independent 16 kHz clock and retain no PCM, IDs or transcript."""
    origin = run["origin_ns"]
    end = origin + SAMPLES * 62500
    _require(
        run["clock"] == "paced"
        and run["delay_ms"] == 480
        and run["samples"] == SAMPLES
        and run["complete"]
        and not run["unconsumed"]
        and run["stop_reason"] in ("eos", "audio-cap")
        and len(run["ticks"]) == len(run["ids"]) == DECISIONS
        and len(run["packets"]) * PACKET == SAMPLES
        and run["eof_ns"] >= end,
        "incomplete paced replay",
    )
    for i, p in enumerate(run["packets"], 1):
        _require(
            p["end_sample"] == i * PACKET
            and origin + i * PACKET * 62500 == p["due_ns"] <= p["ready_ns"] <= p["dequeued_ns"],
            "packet clock",
        )
    for i, t in enumerate(run["ticks"]):
        right = layout.bounds(i)[1]
        _require(
            t["index"] == i
            and t["position"] == 38 + i
            and t["token"] == run["ids"][i]
            and t["required"] == right
            and t["samples"] == min(right, SAMPLES)
            and t["draining"] == (right > SAMPLES)
            and origin + t["samples"] * 62500 <= t["begin_ns"] <= t["id_ns"] <= t["delivered_ns"],
            "decision clock",
        )
    for e in run["events"]:
        t = run["ticks"][e["index"]]
        _require(
            t["index"] == e["index"]
            and t["samples"] == e["audio_samples"]
            and t["draining"] == e["draining"]
            and t["id_ns"] == e["id_ns"] <= e["received_ns"] <= run["final_ns"],
            "callback clock",
        )
    commits = [e for e in run["events"] if e["kind"] == "commit"]
    _require("".join(e["text"] for e in commits).strip() == run["final_text"], "committed text")
    before = [
        e for e in commits if e["text"].strip() and not e["draining"] and e["received_ns"] < end
    ]
    _require(before, "no pre-EOF commits")
    return dict(
        clock=run["clock"],
        samples=SAMPLES,
        packets=len(run["packets"]),
        decisions=DECISIONS,
        drain_decisions=sum(t["draining"] for t in run["ticks"]),
        pcm_f32le_sha256=run["pcm_f32le_sha256"],
        stop_reason=run["stop_reason"],
        ids_sha256=sha256(json.dumps(run["ids"], separators=(",", ":")).encode()).hexdigest(),
        final_text_sha256=sha256(run["final_text"].encode()).hexdigest(),
        pre_eof_commits=len(before),
        pre_eof_decisions=[e["index"] for e in before],
        pre_eof_receipt_ms=[(e["received_ns"] - origin) / 1e6 for e in before],
    )


def _compare(ref, got):
    # Compare the actual values, not hashes or a previously published transcript.
    for key in ("samples", "pcm_f32le_sha256", "ids", "stop_reason", "final_text"):
        _require(ref[key] == got[key], key)

    def events(r):
        return [
            (e["index"], e["kind"], e["text"], e["audio_samples"], e["draining"])
            for e in r["events"]
        ]

    _require(events(ref) == events(got), "text callbacks")


def _application(engine, graph, binding, path, samples, doc):
    from bench.live_replay import Client

    # Unmodified, direct full decoder for both arms. The synchronized strict
    # checks above never run on the independent packet clock.
    with closing(Client(engine, "burst")) as client:
        backend = client.session.backend
        _require(backend.audio_graph is None, "eager reference")
        warm = client.burst(samples)
        client.reuse("paced")
        ref = client.paced(path, packet_size=PACKET)
        _compare(warm, ref)
        doc["eager"] = _receipt(ref, engine.layout)
        _require(ref["audio"]["kind"] == "eager", "eager selection")
        backend.audio_graph = graph
        client.reuse("paced")  # invokes graph.reset() in the pinned backend
        _require(backend.audio_graph is graph and _binding(graph) == binding, "reset recapture")
        combined = _binding(graph, backend.native)
        got = client.paced(path, packet_size=PACKET)
        torch.cuda.synchronize()
        doc["candidate"] = _receipt(got, engine.layout)
        _compare(ref, got)
        _require(
            doc["eager"]["pre_eof_decisions"] == doc["candidate"]["pre_eof_decisions"],
            "pre-EOF commits",
        )
        _require(
            backend.native.position == int(backend.native.ctrl[1].item()) == 39 + DECISIONS - 1,
            "decoder cursor",
        )
        _coverage(got["audio"], graph.variant, DECISIONS - 1)
        seen = PREFIX + Q * (DECISIONS - 1)
        _require(
            graph._state.seen == seen
            and graph._state.positions.tolist() == [list(range(seen, seen + Q))],
            "live encoder cursor",
        )
        _require(
            got["audio"] == doc["encoder"] and _binding(graph, backend.native) == combined,
            "live graph binding",
        )
        doc.update(same_as_eager=True, graph_reused=True, decoder="full", packet_samples=PACKET)


@torch.inference_mode()
def run(args, doc):
    pinned_vox()
    from vox import assets

    doc["phase"] = "environment"
    doc.update(
        identity=identity(torch.device("cuda")),
        vox=assets.identity(),
        checkpoint_sha256=assets.FILES["model.safetensors"],
    )
    from vox.online import LiveTranscriber
    from vox.runtime import pcm

    doc["phase"] = "debug input"
    clips = list(assets.cases("debug"))
    _require(TICKS == 480 and tuple(row["id"] for row, _ in clips) == CLIPS, "debug contract")
    doc["clips"] = [{k: row[k] for k in ("id", "sha256", "samples")} for row, _ in clips]
    samples = [pcm(p) for _, p in clips]
    _require(tuple(map(len, samples)) == (SAMPLES, 254720), "speech length")
    source = np.resize(np.concatenate(samples), (TICKS + 12) * 1280)
    doc["cyclic_pcm_f32le_sha256"] = sha256(source.tobytes()).hexdigest()
    doc["phase"] = "checkpoint"
    engine = LiveTranscriber(audio="eager", decoder="full", delay_ms=480, frontend="processor")
    _require(
        engine.layout.prefix == 39 and engine.layout.decisions(SAMPLES) == DECISIONS,
        "prompt layout",
    )
    doc["phase"] = "capture"
    doc["driver_sha256"] = file_hash(Path(__file__).with_name("driver.py"))
    graph = ordered_graph(engine.model, args.build, args.variant)
    doc["audio"] = graph.label
    binding = _binding(graph)
    doc["phase"] = "cyclic strict"
    _sequence(engine, graph, binding, source, 1 if args.quick else TICKS, doc)
    doc["peak_with_reference_bytes"] = torch.cuda.max_memory_allocated()
    if args.quick:
        return
    if args.profile:
        doc["phase"] = "profile"
        _profile(engine, graph, binding, source, doc)
    doc["phase"] = "speech strict"
    speech = doc["speech"] = dict(clip=CLIPS[0])
    # Unlike cyclic PCM, this stream reaches EOF. Match Session's zero-filled
    # windows, including all 17 drain decisions, before opening a paced client.
    padded = np.pad(samples[0], (0, engine.layout.padded(SAMPLES) - SAMPLES))
    graph.reset()
    _sequence(engine, graph, binding, padded, DECISIONS - 1, speech)
    doc["phase"] = "paced speech"
    _application(engine, graph, binding, clips[0][1], samples[0], speech)


def _safe(value):
    # A build may record compiler paths. Never save these or arbitrary exception
    # messages. Preserve the first field even if an error norm overflowed.
    if isinstance(value, dict):
        return {_safe(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(x) for x in value]
    if isinstance(value, str) and ("/" in value or "\\" in value):
        return "[omitted]"
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="fresh directory for proof.json")
    p.add_argument("--variant", default="v1")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="prefix and first continuation only")
    mode.add_argument(
        "--profile", action="store_true", help="also isolate two full-window calls for Nsight"
    )
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.variant):
        p.error("expected an operation name")
    args.out.mkdir(parents=True, exist_ok=False)
    doc = dict(
        phase="pinned Voxtral",
        status="FAIL",
        variant=args.variant,
        quick=args.quick,
        profile=args.profile,
        scope="Public debug PCM at 480 ms delay only; not WER or comparative timing",
        gate="HF SDPA finite BF16 bits: conv tails, hidden, adapter, every retained key and value at all 32 layers",
        replay_sha256=file_hash(__file__),
        release_qualified=False,
    )
    try:
        run(args, doc)
        doc.update(status="QUICK_PASS" if args.quick else "PASS", phase="complete")
    except BaseException as exc:
        doc["error_type"] = type(exc).__name__
        active = doc.get("speech", doc)
        if "first_mismatch" in active:
            doc["first_mismatch"] = active["first_mismatch"]
        elif isinstance(exc, _GateError) or str(exc) in (
            "host clock mismatch",
            "device clock mismatch",
            "layer count changed",
        ):
            doc["first_mismatch"] = dict(field=str(exc), decision=active.get("decision"))
        raise
    finally:
        dump(args.out / "proof.json", _safe(doc))
    print(
        doc["status"],
        args.variant,
        doc["checked_continuations"],
        "cyclic continuations",
        flush=True,
    )


if __name__ == "__main__":
    main()
