#!/usr/bin/env python3
"""CPU-only Cubit preflight of the two handwritten schedules. No NVIDIA tools or driver.

Never writes build.json: this diagnostic cannot act as a native build directory.
"""
import argparse
import json
from pathlib import Path
import platform
import struct
import subprocess

from audio_sass import build

ROOT = Path(__file__).resolve().parents[1]
PROGRAMS = {
    "ring": ROOT / "src/audio_sass/kernels/ring_sm120.sass",
    "interleaved": ROOT / "experiments/pipeline/probe.sass",
}
LOCK = "dc7fcb5e0e2af11ca4586fc06979a1d31185a3054c1f45aac213da29126622fe"


def footprint(image):
    """Check the CUDA 13 SM120 ELF convention of this pinned standalone assembler."""
    if struct.unpack_from("<I", image, 48)[0] != 0x06007802:
        raise ValueError("wrong Cubit SM120 ELF flags")
    base = struct.unpack_from("<Q", image, 40)[0]
    width, count, strings = struct.unpack_from("<HHH", image, 58)
    if width != 64 or not 0 < strings < count or base + count * width > len(image):
        raise ValueError("invalid section table")
    sections = [struct.unpack_from("<IIQQQQIIQQ", image, base + i * width) for i in range(count)]
    offset, size = sections[strings][4:6]
    names = image[offset : offset + size]

    def one(stem):
        label = (stem + "." + build.SYMBOLS["sass"]).encode()
        [(i, row)] = [
            (i, row)
            for i, row in enumerate(sections)
            if names[row[0] : names.index(b"\0", row[0])] == label
        ]
        return i, row

    entry, _ = one(".text")
    _, shared = one(".nv.shared")
    _, constant = one(".nv.constant0")
    # Eight 260-float panels + 32 maxima + 32 masses, above the reserved prefix.
    if not (
        shared[7] == constant[7] == entry
        and shared[1] == 8
        and shared[5] == 1024 + 8576
        and constant[1] == 1
        and constant[5] == 0x380 + 6 * 8
    ):
        raise ValueError("shared or six-pointer parameter footprint mismatch")
    return dict(shared_section_bytes=shared[5], constant0_bytes=constant[5], elf_flags="0x06007802")


def preflight(repo, folder):
    repo, folder = repo.resolve(), folder.resolve()
    if build.digest((repo / "Cargo.lock").read_bytes()) != LOCK:
        raise ValueError("wrong Cubit dependency lock")
    subprocess.run(
        ["git", "-C", repo, "diff", "--exit-code", "HEAD", "--", "Cargo.toml", "Cargo.lock"],
        check=True,
    )
    folder.mkdir(parents=True, exist_ok=False)
    result = dict(
        scope="Local CPU Cubit assembly and self-round-trip only; no NVIDIA decode, CUDA load or execution",
        system=platform.system(),
        machine=platform.machine(),
        cargo_lock_sha256=LOCK,
        gpu_qualified=False,
        programs={},
    )
    for label, source in PROGRAMS.items():
        out = folder / label
        out.mkdir()
        image = out / "ring.cubin"
        checks = build._assemble(source, image, repo)
        data = image.read_bytes()
        text = build.text_section(data, build.SYMBOLS["sass"])
        result["programs"][label] = dict(
            checks,
            **footprint(data),
            source_sha256=build.digest(source.read_bytes()),
            image_sha256=build.digest(data),
            text_sha256=build.digest(text),
            image_bytes=len(data),
            text_bytes=len(text),
            rebuilt_elf_byte_identical=True,
        )
    if len({p["text_sha256"] for p in result["programs"].values()}) != 2:
        raise ValueError("unexpectedly identical trial and primary text")
    result["status"] = "ASSEMBLED_NOT_EXECUTED"
    (folder / "assembly.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cubit",
        type=Path,
        required=True,
        help="trusted pinned Rust checkout with target/release/cubit",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="new local folder, separate from AUDIO_SASS_BUILD"
    )
    args = parser.parse_args()
    print(json.dumps(preflight(args.cubit, args.out), indent=2))
