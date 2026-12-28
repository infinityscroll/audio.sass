"""Bind the two model replays to the selected kernels; no timing assertions.

Use a trusted binary and a separate `replay --profile` Nsight node export. Reuse
both the pinned Voxtral correlation audit and Tile4's ELF instruction verifier.
"""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess

from audio_sass.evidence import dump, file_hash, load, required, pinned_vox
from audio_sass.layout import LAYERS
from experiments.tile4.native_trace import analyze
from .driver import describe, VARIANTS


def match(rows, variant):
    """Graph identity and all other child nodes are checked by the model audit."""
    a, b = VARIANTS[variant]
    expected = [spec[0] for spec in (a, b)] * LAYERS
    known = {spec[0] for pair in VARIANTS.values() for spec in pair}
    groups = {}
    signatures = {}
    for r in rows:
        r = dict(r)
        token, symbol = r.pop("correlationId"), r.pop("symbol")
        if symbol not in known:
            continue
        groups.setdefault(token, []).append(symbol)
        required(signatures.setdefault(symbol, r) == r, "kernel geometry changed")
    required(
        len(groups) == 2 and all(child == expected for child in groups.values()),
        "incorrect Ordered4 replay",
    )
    for symbol, ctas, threads in (a, b):
        k = signatures[symbol]
        required(
            (k["gridX"], k["gridY"], k["gridZ"]) == (ctas, 1, 1)
            and (k["blockX"], k["blockY"], k["blockZ"]) == (threads, 1, 1)
            and k["registersPerThread"] > 0,
            "unexpected native launch",
        )
    return signatures


def run(args):
    pinned_vox()
    from bench.check_audio_graph import audit

    doc = load(args.proof)
    image = args.build / "ordered.cubin"
    desc = describe(image.read_bytes())
    variant = doc["variant"]
    required(
        doc["profile"]
        and doc["status"] == "PASS"
        and doc["checked_continuations"] == 480
        and doc["speech"]["same_as_eager"]
        and doc["encoder"]["native"]
        == dict(desc, selected=variant, kernels=[list(k) for k in VARIANTS[variant]])
        and load(args.build / "build.json") == desc
        and args.report.stat().st_size > 0,
        "missing profiled pass or changed build",
    )
    with closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("pragma trusted_schema=OFF")
        result = audit(db, doc)
        symbols = match(
            db.execute(
                "SELECT correlationId,s.value AS symbol,gridX,gridY,gridZ,blockX,blockY,blockZ,registersPerThread,staticSharedMemory,dynamicSharedMemory "
                "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.mangledName ORDER BY k.start"
            ),
            variant,
        )
    asm = subprocess.check_output(["cuobjdump", "--dump-sass", str(image)], text=True)
    listing = analyze(image.read_bytes(), asm, symbols)
    required(
        all(desc["functions"][k]["text_sha256"] == v["text_sha256"] for k, v in listing.items()),
        "instruction verification",
    )
    dump(
        args.out,
        dict(
            result,
            program=variant,
            symbols=symbols,
            native=listing,
            attention_nodes_per_graph=LAYERS * 2,
            image_sha256=desc["image_sha256"],
            report_sha256=file_hash(args.report),
            database_sha256=file_hash(args.database),
            profile_sha256=file_hash(args.proof),
            reader_sha256=file_hash(__file__),
            scope="Two full-window encoder+projector replays. Untimed. Includes 32 pairs of native attention nodes per graph.",
        ),
    )
    print(
        "PASS", result["kernel_nodes_per_replay"], "total kernel nodes per replay;", list(symbols)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "database", "report", "proof", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    run(cli.parse_args())
