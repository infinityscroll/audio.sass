"""Independent hardware trace stimulus. One layer, not a timing or model run."""

import sys
from pathlib import Path
import torch
from audio_sass.evidence import identity, dump, required
from audio_sass.tape import synthetic
from .bench import Module, Arm, TileArm


@torch.inference_mode()
def main(build, out):
    torch.cuda.set_device(0)
    tape = synthetic(torch.device("cuda"), 1, 2)
    mod = Module(build)
    host = identity(torch.device("cuda"))
    required(
        host["external_sha256"]["flash_attn_2_cuda.cpython-312-x86_64-linux-gnu.so"]
        == "2e626fc7e74ca02d09a406f6a335dc376049eae713b02d67398559a14e1191a9",
        "not the benchmark FlashAttention binary",
    )
    arms = [Arm(tape, "flash_attn", "auto", "graph"), TileArm(tape, mod, 4), TileArm(tape, mod, 8)]
    for arm in arms:
        arm.cache.reset(tape.prefix)
        for _ in range(150):
            arm.submit()
        arm.check_clock(150)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    try:
        for arm in arms:
            with torch.cuda.nvtx.range(arm.name):
                arm.submit()
                arm.submit()
            torch.cuda.synchronize()
    finally:
        torch.cuda.profiler.stop()
    for arm in arms:
        arm.check_clock(152)
    dump(
        out,
        dict(
            identity=host,
            build=mod.build,
            order=[arm.name for arm in arms],
            before=756,
            after=764,
            graph_replays_per_arm=2,
            layers=1,
            scope="synthetic full window; untimed diagnostic on separate hardware",
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
