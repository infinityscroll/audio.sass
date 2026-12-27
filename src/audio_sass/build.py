"""Build native images explicitly on Linux/NVIDIA. Importing the wheel never compiles."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import torch

KERNELS = Path(__file__).resolve().parent / "kernels"
CUBIT_REV = "7fa5791cd3cb21692bc11bd4760c665c2ec3e371"
TABLE = "651aadb0d9146b94196400d18cc58043f39e1e66529d0bb8f5f9e506b4fc348a"
SOURCES = {"cuda": "ring.cu", "sass": "ring_sm120.sass"}
SYMBOLS = {"cuda": "audio_sass_cuda", "cuda2": "audio_sass_cuda2", "sass": "audio_sass_sm120"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def architecture(kind):
    if platform.system() != "Linux" or not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError("build/load requires a Linux NVIDIA CUDA host")
    major, minor = torch.cuda.get_device_capability()
    if major < 8 or (kind == "sass" and (major, minor) != (12, 0)):
        raise RuntimeError("CUDA needs SM80+; hand SASS is only for SM120")
    return 10 * major + minor


def text_section(data, symbol):
    """Read exactly one ELF64 CUDA function's original 128-bit instruction words."""
    if len(data) < 64 or data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", data, 18)[0] != 190:
        raise ValueError("not a little-endian NVIDIA ELF64 cubin")
    off = struct.unpack_from("<Q", data, 40)[0]
    size, n, si = struct.unpack_from("<HHH", data, 58)
    if size != 64 or si >= n or off + n * size > len(data):
        raise ValueError("invalid cubin section table")

    def section(i):
        name, _, flags, _, start, length = struct.unpack_from("<IIQQQQ", data, off + i * size)
        return name, flags, data[start : start + length], length

    strings = section(si)[2]
    found = []
    for i in range(n):
        name, flags, blob, length = section(i)
        label = strings[name : strings.index(b"\0", name)]
        if label.lower().startswith((b".ptx", b".nv_ptx", b".nv.ptx", b".nvfatbin", b".nv_fatbin")):
            raise ValueError("no PTX or fatbinary fallback permitted")
        if label == b".text." + symbol.encode():
            if not flags & 4 or not length or length != len(blob) or length % 16:
                raise ValueError("invalid CUDA text section")
            found.append(blob)
    if len(found) != 1:
        raise ValueError(f"expected one .text.{symbol}")
    return found[0]


def legality(report):
    """Conservative static screen. Even a clean report is not hardware validation."""
    if (
        report["schema"] != "cubit-legality-1"
        or report["kernel"] != SYMBOLS["sass"]
        or not report["sync_classes"]
        or report["instructions"] <= 0
    ):
        raise ValueError("wrong Cubit report or sync classes disabled")
    for key in ("scoreboard", "flow", "store_paths", "dep"):
        if report[key]["findings"] != []:
            raise ValueError(f"Cubit {key} findings; inspect legality.jsonl, do not run")
    if report["dep"]["blind"] or report["scoreboard"]["unresolved_edges"]:
        raise ValueError("incomplete Cubit analysis")
    hazards = (
        "arch_illegal_trap715",
        "bar_defer_blocking_slip_past",
        "opex_y1_stall_ge12",
        "scoreboard_54_overflow",
        "wx_yield_s01_hazards",
        "lds_addr_war",
        "bar0_partial_count",
        "depbar_stall_violations",
        "s2ur_hazards",
    )
    if any(report.get(k) for k in hazards) or report.get("rfc_zero_write_snoop", {}).get("errors"):
        raise ValueError("SM120 hazard checks did not pass")


def _run(argv, log, *, cwd=None, env=None):
    completed = subprocess.run(
        argv, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    log.write_text(completed.stdout)
    if completed.returncode:
        raise RuntimeError(f"{argv[0]} failed; see {log}")
    return completed.stdout


def _assemble(source, image, repo):
    repo = repo.resolve()
    if (
        subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
        != CUBIT_REV
    ):
        raise RuntimeError(f"use Cubit {CUBIT_REV}")
    subprocess.run(
        ["git", "-C", repo, "diff", "--exit-code", "HEAD", "--", "src", "tables"], check=True
    )
    binary = repo / "target/release/cubit"
    table = repo / "tables/sm120.json.gz"
    if digest(table.read_bytes()) != TABLE:
        raise RuntimeError("SM120 table changed")
    out = image.parent
    env = {k: v for k, v in os.environ.items() if not k.startswith("CUBIT_")}
    report = out / "legality.jsonl"
    flags = dict(
        CUBIT_SYNC_CLASSES="1",
        CUBIT_VERIFY="1",
        CUBIT_VERIFY_FLOW="1",
        CUBIT_VERIFY_JSON=str(report),
        CUBIT_DEP_VERIFY="1",
        CUBIT_DEP_TABLE="sm120",
    )
    _run(
        [binary, "asm", "-t", table, source, "-o", image],
        out / "cubit.log",
        cwd=repo,
        env={**env, **flags},
    )
    (record,) = (json.loads(line) for line in report.read_text().splitlines())
    legality(record)
    _run(
        [
            binary,
            "roundtrip-strict",
            "-t",
            table,
            image,
            "--report",
            out / "roundtrip.json",
            "--sass-dir",
            out / "frozen",
            "--rebuilt-dir",
            out / "rebuilt",
        ],
        out / "roundtrip.log",
        cwd=repo,
        env=env,
    )
    from .assembly import verify_roundtrip

    data = image.read_bytes()
    symbol = SYMBOLS["sass"]
    checked = verify_roundtrip(out, source, data, text_section(data, symbol), symbol)
    if checked["instructions"] != record["instructions"]:
        raise ValueError("legality and semantic audit instruction count differ")
    return dict(
        **checked,
        cubit=CUBIT_REV,
        table_sha256=TABLE,
        assembler_sha256=digest(binary.read_bytes()),
        legality_sha256=digest(report.read_bytes()),
        roundtrip="strict",
    )


def build(kind, root, cubit=None):
    sm = architecture(kind)
    source = KERNELS / SOURCES[kind]
    out = (root / kind).resolve()
    out.mkdir(parents=True, exist_ok=False)
    image = out / "ring.cubin"
    if kind == "cuda":
        flags = ["-std=c++17", "-O3", "-lineinfo", "-Xptxas=-v", "--cubin", f"-arch=sm_{sm}"]
        _run(["nvcc", *flags, source, "-o", image], out / "ptxas.log")
        extra = dict(
            nvcc=subprocess.check_output(["nvcc", "--version"], text=True).strip(), flags=flags
        )
    else:
        extra = _assemble(source, image, cubit)
    data = image.read_bytes()
    listing = _run(["cuobjdump", "--dump-sass", image], out / "cuobjdump.sass")
    nv = _run(["nvdisasm", "-hex", image], out / "nvdisasm.sass")
    if re.search(r"\b(?:error|illegal|unknown)\b", nv, re.I):
        raise RuntimeError("nvdisasm flagged the binary")
    functions = {}
    for op, symbol in SYMBOLS.items():
        if op.startswith(kind):
            section = text_section(data, symbol)
            if symbol not in listing or symbol not in nv:
                raise RuntimeError("entry missing from NVIDIA disassembly")
            functions[symbol] = dict(text_sha256=digest(section), words=len(section) // 16)
    receipt = dict(
        kind=kind,
        sm=sm,
        source_sha256=digest(source.read_bytes()),
        image_sha256=digest(data),
        functions=functions,
        **extra,
    )
    (out / "build.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=SOURCES)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cubit", type=Path, help="pinned source tree containing target/release/cubit")
    args = p.parse_args()
    if args.kind == "sass" and not args.cubit:
        p.error("--cubit is required for sass")
    print(json.dumps(build(args.kind, args.out, args.cubit), indent=2))


if __name__ == "__main__":
    main()
