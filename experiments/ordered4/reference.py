"""Record which masked SDPA runs for representative 4-by-N BF16 queries.

Synthetic dispatch evidence only. The strict model gate independently checks
actual Voxtral states. Run `probe` under Nsight, export to sqlite, then `audit`
with the corresponding CUDA ELF from the recorded Torch library.
"""

import argparse
from pathlib import Path
import sqlite3
from contextlib import closing
import subprocess

from audio_sass.evidence import dump, file_hash, identity, load, required
from experiments.tile4.native_trace import analyze

WIDTHS = (160, 164, 752, 753)


def probe(out):
    import torch
    from .pilot import reference

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    with torch.inference_mode():
        g = torch.Generator(device="cuda").manual_seed(2602)
        cases = []
        for w in WIDTHS:

            def draw(n):
                return torch.randn(n, 32, 64, device="cuda", generator=g).bfloat16()

            x = draw(4), draw(w), draw(w)
            cases.append(x)
            required(bool(torch.isfinite(reference(*x)).all()), "nonfinite warmup")
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for w, x in zip(WIDTHS, cases, strict=True):
                with torch.cuda.nvtx.range(f"sdpa.{w}"):
                    reference(*x)
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        dump(
            out,
            dict(
                widths=WIDTHS,
                identity=identity(torch.device("cuda")),
                torch_library_sha256=file_hash(
                    Path(torch.__file__).parent / "lib/libtorch_cuda.so"
                ),
                source_sha256=file_hash(__file__),
            ),
        )


def dispatch(db):
    db.row_factory = sqlite3.Row
    labels = list(db.execute("select * from NVTX_EVENTS where eventType=59 order by start"))
    required([r["text"] for r in labels] == [f"sdpa.{w}" for w in WIDTHS], "bad ranges")
    kernels = list(
        db.execute(
            "select k.*,s.value as symbol from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.mangledName order by k.start"
        )
    )
    calls = list(db.execute("select * from CUPTI_ACTIVITY_KIND_RUNTIME"))
    result = []
    for tag, n in zip(labels, WIDTHS, strict=True):
        ids = {
            c["correlationId"]
            for c in calls
            if c["globalTid"] == tag["globalTid"]
            and c["returnValue"] == 0
            and tag["start"] <= c["start"] < c["end"] <= tag["end"]
        }
        nodes = [
            k
            for k in kernels
            if k["correlationId"] in ids and k["globalPid"] == tag["globalTid"] & ~0xFFFFFF
        ]
        fmha = [k for k in nodes if "fmha_cutlassF" in k["symbol"]]
        required(
            len(fmha) == 1 and "bf16_aligned_64x64_rf_sm80" in fmha[0]["symbol"],
            "unexpected SDPA dispatch",
        )
        row = fmha[0]
        result.append(
            dict(
                columns=n,
                symbol=row["symbol"],
                kernel_nodes=len(nodes),
                grid=[row["gridX"], row["gridY"], row["gridZ"]],
                threads=[row["blockX"], row["blockY"], row["blockZ"]],
                registers=row["registersPerThread"],
            )
        )
    required(
        sum(r["kernel_nodes"] for r in result) == len(kernels)
        and len({(k["deviceId"], k["globalPid"], k["contextId"], k["streamId"]) for k in kernels})
        == 1,
        "unattributed calls",
    )
    return result


def audit(args):
    doc = load(args.probe)
    required(
        doc["source_sha256"] == file_hash(__file__)
        and doc["widths"] == list(WIDTHS)
        and file_hash(args.library) == doc["torch_library_sha256"],
        "wrong program or Torch library",
    )
    with closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("pragma trusted_schema=OFF")
        records = dispatch(db)
    names = sorted({r["symbol"] for r in records})
    asm = subprocess.check_output(["cuobjdump", "--dump-sass", str(args.cubin)], text=True)
    report = analyze(args.cubin.read_bytes(), asm, names)
    dump(
        args.out,
        dict(
            doc,
            dispatch=records,
            static=report,
            database_sha256=file_hash(args.database),
            report_sha256=file_hash(args.report),
            cubin_sha256=file_hash(args.cubin),
            scope="Synthetic BF16 attention dispatch only; masks included. Static opcode counts are not dynamic work.",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    actions.add_parser("probe").add_argument("--out", type=Path, required=True)
    a = actions.add_parser("audit")
    for flag in ("database", "report", "probe", "library", "cubin", "out"):
        a.add_argument("--" + flag, type=Path, required=True)
    args = cli.parse_args()
    if args.action == "probe":
        probe(args.out)
    else:
        audit(args)
