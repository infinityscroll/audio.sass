"""Untimed direct CUPTI activity check of the installed graph plus a contamination test."""

import argparse
import ctypes as c
from pathlib import Path

from audio_sass.evidence import load, dump, file_hash, required


class Event(c.Structure):
    _fields_ = [
        (k, c.c_uint64)
        for k in "api correlation begin end device context stream graph node kind x y".split()
    ]


def read(bridge, fn):
    import torch

    arr = (Event * 4096)()
    n, drops = c.c_size_t(), c.c_size_t()
    torch.cuda.synchronize()
    required(bridge.mark() == 0, "flush before")
    result = fn()
    torch.cuda.synchronize()
    rc = bridge.read_events(arr, len(arr), c.byref(n), c.byref(drops))
    required(rc == 0 and drops.value == 0, "unexpected dropped events")
    return sorted(arr[: n.value], key=lambda e: e.begin), result


def check(rows):
    graph = [e for e in rows if e.api == 1]
    kernels = [e for e in rows if e.api == 2]
    copies = [e for e in rows if e.api == 3]
    required(
        len(rows) == 803 and len(graph) == len(copies) == 1 and len(kernels) == 801,
        "wrong activity count",
    )
    g, h = graph[0], copies[0]
    required(
        g.kind == 0
        and h.kind == 1
        and h.graph == h.node == 0
        and h.x == 2048
        and h.end <= kernels[0].begin
        and all(r.end > r.begin > 0 and r.correlation for r in rows),
        "wrong host staging",
    )
    required(
        all(
            k.correlation == g.correlation
            and k.node
            and k.graph
            and k.device == h.device == 0
            and k.context == h.context
            and k.kind in (0, 1, 2)
            for k in kernels
        ),
        "disconnected graph",
    )
    required(
        len({(k.graph, k.stream, k.context) for k in kernels}) == 1
        and len({k.node for k in kernels}) == 801,
        "changed endpoint",
    )
    required(
        [(e.kind, e.x, e.y) for e in kernels if e.kind] == [(1, 384, 128), (2, 128, 384)] * 32,
        "not all layers",
    )
    span = 0
    end = 0
    for r in sorted(kernels + copies, key=lambda t: t.begin):
        span += max(0, r.end - max(end, r.begin))
        end = max(end, r.end)
    return dict(
        kernels=len(kernels),
        copies=len(copies),
        h2d=h.x,
        score8=32,
        value8=32,
        graph_launches=1,
        uncorrelated=0,
        dropped=0,
        active_union_ns=span,
    ), [(k.graph, k.stream, k.node, k.kind) for k in kernels]


def run(args):
    import torch
    import audio_sass_ordered4 as installed
    from audio_sass.vox_check import strict
    from vox.incremental import chunk, encoded
    from bench.live_replay import tape

    bridge = c.CDLL(str(args.lib.resolve()))
    bridge.read_events.argtypes = [
        c.POINTER(Event),
        c.c_size_t,
        c.POINTER(c.c_size_t),
        c.POINTER(c.c_size_t),
    ]
    proof = load(args.proof)
    torch.cuda.set_device(0)
    torch.empty(1, device="cuda")
    required(proof["status"] == "PASS" and bridge.initialize() == 0, "CUPTI setup")
    client = installed.load(args.build)
    graph = client._graph
    required(graph.stats()["native"] == proof["encoder"]["native"], "different build")
    with torch.inference_mode():
        audio = tape(358, client.layout)
        # Only use full-window, post-fill calls for counting. Independent
        # eager reference and diagnostics run outside the synchronized drains.
        ref = actual = None
        for i in range(353):
            batch = chunk(client.proc, audio, i - 1)
            ref = encoded(client._owner.model, batch, ref)
            actual = graph(batch, actual)
        start = 156 + 352 * 4
        strict(actual, ref, start, {})
        rows = []
        first = None
        for i in range(3):
            batch = chunk(client.proc, audio, 352 + i)
            ref = encoded(client._owner.model, batch, ref)

            def tagged():
                y = graph(batch, actual)
                if i == 2:
                    sentinel.add_(1)
                return y

            sentinel = torch.zeros(1, device="cuda")
            events, actual = read(bridge, tagged)
            strict(actual, ref, start + 4 * (i + 1), {})
            if i == 2:
                required(
                    len(events) == 804
                    and sum(e.api == 2 and not e.graph for e in events) == 1
                    and sentinel.item() == 1,
                    "no contamination",
                )
                try:
                    check(events)
                except ValueError:
                    rejected = True
                else:
                    raise AssertionError("unexpected child accepted")
            else:
                row, signature = check(events)
                required(first is None or first == signature, "node sequence changed")
                first = signature
                rows.append(row)
        dump(
            args.out,
            dict(
                scope="Untimed direct CUPTI activity for two full installed encoder replays, strict state check after each; separate extra-kernel negative.",
                source_sha256=file_hash(__file__),
                bridge_source_sha256=file_hash(Path(__file__).with_suffix(".cpp")),
                bridge_sha256=file_hash(args.lib),
                image_sha256=proof["encoder"]["native"]["image_sha256"],
                proof_sha256=file_hash(args.proof),
                rows=rows,
                first_prefix=start,
                same_node_sequence=True,
                extra_direct_kernel_rejected=rejected,
                through_row=start + 12,
                status="PASS",
            ),
        )
        print("PASS", rows, "negative", rejected)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "proof", "lib", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    run(cli.parse_args())
