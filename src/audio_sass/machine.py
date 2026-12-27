"""Separate CUPTI proof of loaded image bytes and sampled replay PCs. No timings."""

import argparse
import ctypes as C
import os
from pathlib import Path
import re
import shutil
import torch
from .build import KERNELS, SYMBOLS, _run, architecture, text_section
from .driver import read_image
from .evidence import dump, file_hash, identity, required
from .runner import Arm
from .tape import synthetic


def _bridge(out):
    home = (
        Path(os.environ["CUDA_HOME"])
        if "CUDA_HOME" in os.environ
        else Path(shutil.which("nvcc")).resolve().parents[1]
    )
    extras = home / "extras/CUPTI"
    source = KERNELS / "pc_probe.cpp"
    so = out / "pc_probe.so"
    _run(
        [
            "c++",
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            f"-I{home}/include",
            f"-I{home}/include/cccl",
            f"-I{extras}/include",
            source,
            f"-L{extras}/lib64",
            f"-L{home}/lib64",
            f"-Wl,-rpath,{extras}/lib64",
            f"-Wl,-rpath,{home}/lib64",
            "-lcupti",
            "-lcuda",
            "-o",
            so,
        ],
        out / "bridge.log",
    )
    api = C.CDLL(str(so))
    ptr = C.POINTER(C.c_uint64)
    for func, types in (
        (api.watch, [C.c_char_p, C.c_size_t]),
        (api.seal, [ptr]),
        (api.begin_range, []),
        (api.close_probe, []),
        (api.end_range, [C.c_char_p, C.c_size_t, ptr]),
    ):
        func.restype = C.c_char_p
        func.argtypes = types
    return api


def _ok(reason):
    if reason:
        raise RuntimeError(reason.decode())


def sampled_words(symbol, code, listing, counts):
    """Bind dynamic offsets to bytes, mnemonic and the exact function in cuobjdump."""
    inside = False
    opcodes = {}
    for line in listing.splitlines():
        heading = re.search(r"Function\s*:\s*(\S+)", line)
        if heading:
            inside = heading.group(1) == symbol
        row = re.search(r"/\*([a-fA-F0-9]+)\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]*)\b", line)
        if inside and row:
            offset = int(row.group(1), 16)
            required(offset not in opcodes, "ambiguous disassembly offset")
            opcodes[offset] = row.group(2)
    records = []
    required(len(code) == 16 * len(counts), "sample record count mismatch")
    for i, n in enumerate(counts):
        if not n:
            continue
        pc = i * 16
        required(pc in opcodes and n > 0, "unknown PC or invalid sample")
        records.append(
            dict(pc=pc, samples=int(n), opcode=opcodes[pc], word_le=code[pc : pc + 16].hex())
        )
    # A symbol, graph launch or an EXIT sample alone is not evidence of the hot loop.
    required(
        any(x["opcode"].startswith(("FFMA", "MUFU.EX2")) for x in records)
        and any(x["opcode"].startswith(("LDG", "STG")) for x in records),
        "need both arithmetic and global-memory PCs from this image",
    )
    return records


@torch.inference_mode()
def prove(op, out):
    kind = "cuda" if op.startswith("cuda") else "sass"
    spec = identity(torch.device("cuda"))
    root = Path(os.environ["AUDIO_SASS_BUILD"]).resolve()
    receipt, symbol, image = read_image(op, root, architecture(kind))
    code = text_section(image, symbol)
    api = _bridge(out)
    tape = synthetic(torch.device("cuda"), 32, 4)
    torch.cuda.synchronize()
    try:
        _ok(api.watch(image, len(image)))
        variant = dict(cuda="unroll1", cuda2="unroll2", sass="paired")[op]
        arm = Arm(tape, kind, variant, "graph")  # first module load in this fresh process
        crc = C.c_uint64()
        _ok(api.seal(C.byref(crc)))
        gate = arm.validate(tape)
        arm.cache.positions.copy_(torch.arange(1020, 1024, device="cuda")[None])
        torch.cuda.synchronize()
        _ok(api.begin_range())
        for _ in range(64):
            arm.submit()
        torch.cuda.synchronize()
        counts = (C.c_uint64 * (len(code) // 16))()
        _ok(api.end_range(symbol.encode(), len(counts), counts))
    except BaseException as original:
        try:
            _ok(api.close_probe())
        except BaseException as cleanup:
            original.add_note(f"PC probe cleanup also failed: {cleanup!r}")
        raise
    else:
        _ok(api.close_probe())
    required(arm.cache.positions.tolist() == [[1276, 1277, 1278, 1279]], "wrong replay clock")
    # Re-disassemble the same byte buffer the resource callback matched.
    local_image = out / "observed.cubin"
    local_image.write_bytes(image)
    listing = _run(["cuobjdump", "--dump-sass", local_image], out / "observed.sass")
    samples = sampled_words(symbol, code, listing, counts)
    return dict(
        status="PASS",
        identity=spec,
        op=op,
        symbol=symbol,
        receipt=receipt,
        loaded_byte_identity=True,
        loaded_cubin_crc=crc.value,
        replays=64,
        dropped=0,
        operator_screen=gate,
        observed_sha256=file_hash(local_image),
        listing_sha256=file_hash(out / "observed.sass"),
        samples=samples,
        scope="CUPTI MODULE_LOADED exact bytes + hardware sampled PCs during replay. "
        "Not an exhaustive instruction trace or a performance measurement.",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--op", choices=SYMBOLS, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        result = prove(args.op, args.out)
    except Exception as e:
        dump(args.out / "machine.json", dict(status="BLOCKED", error=f"{type(e).__name__}: {e}"))
        raise
    dump(args.out / "machine.json", result)
    print(result["status"], result["symbol"], len(result["samples"]), "distinct sampled PCs")


if __name__ == "__main__":
    main()
