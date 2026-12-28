"""Independent strict diagnostic for the chronological one-graph encoder. No new timing arm."""

from pathlib import Path
import argparse
import torch
import numpy as np
from audio_sass.compact import compact_graph
from audio_sass.vox_check import strict, TICKS
from audio_sass.evidence import identity, dump, pinned_vox, required
from vox import assets
from vox.incremental import chunk, encoded
from vox.runtime import load_model, pcm, processor


@torch.inference_mode()
def run(r):
    pinned_vox()
    r.update(
        identity=identity(torch.device("cuda")),
        vox=assets.identity(),
        checkpoint_sha256=assets.FILES["model.safetensors"],
    )
    source = np.resize(
        np.concatenate([pcm(p) for _, p in assets.cases("debug")]), (TICKS + 12) * 1280
    )
    model = load_model("sdpa")
    proc = processor()
    graph = compact_graph(model)
    handle = graph._graph.raw_cuda_graph_exec()
    required(bool(handle), "no graph executable")
    actual = ref = fixed = outs = None
    for i in range(TICKS + 1):
        batch = chunk(proc, source, i - 1)
        ref = encoded(model, batch, ref)
        actual = graph(batch, actual)
        seen = 156 + 4 * i
        strict(actual, ref, seen, r)
        ptrs = tuple(t.data_ptr() for t in actual.cache.mutable_tensors())
        required(len(ptrs) == len(set(ptrs)), "storage aliases")
        fixed = fixed or ptrs
        required(
            ptrs == fixed and graph._graph.raw_cuda_graph_exec() == handle, "storage or graph moved"
        )
        if i:
            pair = actual.last_hidden_state.data_ptr(), actual.pooler_output.data_ptr()
            outs = outs or pair
            required(pair == outs, "outputs moved")
        r["through_row"] = seen
    g = graph.stats()
    required(
        g["captures"] == g["setup_replays"] == 1
        and not g["failed"]
        and g["replays"] == TICKS
        and g["fill_replays"] == 149
        and g["eager_fill_ticks"] == 0
        and g["encoder_positions"] == 2076,
        "capture coverage",
    )
    r.update(
        status="PASS",
        checked_continuations=TICKS,
        stable_graph_executable=True,
        encoder=g,
        gate="Exact BF16 conv tails, hidden, adapter and every retained K and V per layer and step",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    path = p.parse_args().out
    if path.exists():
        p.error("use a fresh path")
    r = dict(
        audio="compact:chronological",
        scope="separate diagnostic on cyclic debug PCM, not a ranked arm",
        release_qualified=False,
    )
    try:
        run(r)
    except Exception as exc:
        r.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        dump(path, r)
    print("PASS", r["checked_continuations"])
