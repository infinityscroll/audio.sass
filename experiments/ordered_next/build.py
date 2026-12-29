"""Off-device SM120 rebuild and comparison. Does not load or launch either cubin."""

import argparse
from hashlib import sha256
from pathlib import Path
import re
import runpy
import shutil
import sqlite3
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

from audio_sass.evidence import dump, file_hash, load, required
from experiments.ordered4 import driver

PATCH = Path(__file__).with_name("ordered.patch").resolve()
BASE_SOURCE = "ea2af1a061a3bd85b2ee07f5a15a1c5268e88251adecd3d26819c94a7b39580e"
BASE_IMAGE = "cf0a33aabd8154d2d12e7c672cc33bb9da7089da840a9459d45991efa0a8d2a7"
NEXT_SOURCE = "a3673fd6476aef156e903fb89f7690a2f725a95bc405193e479592f8a4fedc45"
NEXT_IMAGE = "17625f239201dd90d86b1d75fe83c28ef780c84654345999d887f9498b5cad9d"


def generate(base, work):
    """Apply only to an isolated copy. Refuse stale input and unexpected output."""
    required(sha256(base).hexdigest() == BASE_SOURCE, "not the measured ordered.cu")
    src = work / "ordered.cu"
    with src.open("xb") as stream:
        stream.write(base)
    subprocess.run(
        ["patch", "--batch", "--silent", "--fuzz=0", "-p1", "-i", PATCH], cwd=work, check=True
    )
    required(file_hash(src) == NEXT_SOURCE, "wrong patched source")
    return src


def check_next(folder):
    """Independent pins for a trusted adapter; Module still checks the entire build.json."""
    required(file_hash(folder / "ordered.cu") == NEXT_SOURCE, "wrong candidate source")
    required(file_hash(folder / "ordered.cubin") == NEXT_IMAGE, "wrong candidate cubin")
    record = load(folder / "build.json")
    required(
        record["source_sha256"] == NEXT_SOURCE
        and record["image_sha256"] == NEXT_IMAGE
        and record["flags"] == driver.FLAGS
        and record["functions"]
        == driver.describe((folder / "ordered.cubin").read_bytes())["functions"],
        "wrong candidate binding",
    )


def _consumer(sass, candidate):
    """Exact pinned PCs, not a simulator. Warp 0 after producer exit; normal reciprocal."""
    body = sass.split("\nvalue8:\n")[1].split("\n//--")[0]
    words = re.findall(r"/\*([0-9a-f]+)\*/\s+(?:@\S+\s+)?([A-Z0-9_.]+)", body)
    op = {int(pc, 16): name for pc, name in words}

    def block(first, last):
        return [op[pc] for pc in range(first, last + 1, 16)]

    # Follow the full 753-column arm. Include every encoded slot in these
    # basic blocks (including predicated-off fillers); skip reciprocal slow path.
    if candidate:
        path = block(0x0F70, 0x2CE0) + block(0x2D30, 0x2DF0)
    else:
        path = (
            block(0x0F40, 0x10B0)
            + block(0x10C0, 0x1430) * 12
            + block(0x1440, 0x1480)
            + block(0x14E0, 0x15A0)
        )
    mma = [i for i, name in enumerate(path) if name == "HMMA.1688.F32.BF16"]
    matrices = [i for i, name in enumerate(path) if name == "LDSM.16.MT88.4"]
    required(
        len(mma) == 96
        and len(matrices) == 48
        and path.count("FADD") == 24
        and path.index("MUFU.RCP") > mma[-1]
        and path[-1] == "EXIT",
        "unexpected k8 path",
    )
    return dict(
        path_slots=len(path),
        branches=path.count("BRA"),
        hmma_k8=len(mma),
        ldmatrix_x4=len(matrices),
        scalar_lds=path.count("LDS"),
        lds128=path.count("LDS.128"),
        # Positive: the first V load of the next tile precedes this tile's last MMA.
        v_lookahead_slots=[mma[8 * b - 1] - matrices[4 * b] for b in range(1, 12)],
    )


def _inspect(folder, candidate):
    image = folder / "ordered.cubin"
    record = load(folder / "build.json")
    required(file_hash(image) == (NEXT_IMAGE if candidate else BASE_IMAGE), "unreviewed image")
    sass = subprocess.check_output(["nvdisasm", "-c", image], text=True)
    (folder / "nvdisasm.sass").write_text(sass)
    log = (folder / "compile.log").read_text()
    resources = {}
    for name in ("score8", "value8"):
        section = log.split("Function properties for " + name + "\n")[1].split("Compile time")[0]
        required("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in section, name)
        regs, shared = re.search(r"Used (\d+) registers, .*? (\d+) bytes smem", section).groups()
        resources[name] = dict(
            **record["functions"][name],
            registers=int(regs),
            static_shared_bytes=int(shared),
            spill_bytes=0,
        )
    return dict(resources=resources, full_consumer=_consumer(sass, candidate))


def trace_summary(path):
    """Only the names and intervals from the separate two-replay encoder profile."""
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        rows = list(
            db.execute(
                "SELECT s.value, k.end-k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                "JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"
            )
        )
    finally:
        db.close()
    labels = [name for name, _ in rows]
    required(len(labels) == 1602 and labels[:801] == labels[801:], "wrong graph replays")
    required(
        sum(a == "score8" and b == "value8" for a, b in zip(labels, labels[1:])) == 64,
        "missing ordered pairs",
    )
    result = {}
    for name in ("score8", "value8"):
        times = [ns for key, ns in rows if key == name]
        required(len(times) == 64 and min(times) > 0, "wrong kernel intervals")
        result[name] = dict(count=len(times), total_ns=sum(times), median_ns=median(times))
    return result


def build(folder, trace=None):
    required(not folder.exists(), "choose a fresh build directory")
    required(
        "V13.2.86" in subprocess.check_output(["nvcc", "--version"], text=True),
        "use the measured CUDA 13.2.86 toolkit",
    )
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        src = generate(driver.SOURCE.read_bytes(), work)
        # Execute an unchanged trusted driver alongside the generated source, not
        # a driver from the output directory. No edits to the imported v1 module.
        local = shutil.copyfile(driver.__file__, work / "driver.py")
        runpy.run_path(str(local))["build"](folder)
        shutil.copyfile(src, folder / src.name)
    check_next(folder)
    base = folder / "baseline"
    driver.build(base)
    measured, candidate = load(base / "build.json"), load(folder / "build.json")
    required(measured["source_sha256"] == BASE_SOURCE, "wrong v1 source")
    required(
        [k for k, v in measured["functions"].items() if candidate["functions"][k] != v]
        == ["value8"],
        "expected only value8 to change",
    )
    report = dict(
        scope="Off-device codegen only. Full consumer: warp 0 after producer exit, normal reciprocal.",
        patch_sha256=file_hash(PATCH),
        v1=_inspect(base, False),
        next=_inspect(folder, True),
    )
    if trace:
        report["separate_v1_trace"] = trace_summary(trace)
    dump(folder / "comparison.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True, help="fresh, outside the checkout")
    parser.add_argument("--trace", type=Path, help="optional original model.sqlite, read-only")
    args = parser.parse_args()
    build(args.build, args.trace)
