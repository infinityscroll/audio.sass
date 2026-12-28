"""Build and run Ordered4 on SM120; no import-time compiler or device work.

Use trusted local builds only. Source and ELF checks catch stale files, not a
malicious build directory. The low-level launch assumes cache-owned storage.
"""

import argparse
import ctypes as C
from pathlib import Path
import subprocess
import weakref

import torch
from audio_sass.build import digest, text_section
from audio_sass.cache import AttentionCache
from audio_sass.evidence import dump, file_hash, load, required
from audio_sass.layout import D, DIRECT, H, LAYERS, Q
from audio_sass.ops import _check, _no_alias
from experiments.tile4.bench import Module as _Base, checked

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "ordered.cu"
FLAGS = ["-std=c++17", "--cubin", "-arch=sm_120", "-O3", "-Xptxas=-v"]
# name: (symbol, CTAs, threads) in submission order
VARIANTS = {
    "v1": (("score8", 12 * H, 128), ("value8", 4 * H, 384)),
    "v2": (("score16", 12 * H, 128), ("value16", 4 * H, 384)),
    "v3": (("score16", 12 * H, 128), ("pipe16", 4 * H, 384)),
}
SYMBOLS = sorted({name for ops in VARIANTS.values() for name, *_ in ops})
WORK = (H, 12, 4, 32, 2)


def describe(raw):
    table = {}
    for name in SYMBOLS:
        section = text_section(raw, name)
        table[name] = dict(text_sha256=digest(section), words=len(section) // 16)
    return dict(
        functions=table, flags=FLAGS, image_sha256=digest(raw), source_sha256=file_hash(SOURCE)
    )


def build(folder):
    folder.mkdir(parents=True, exist_ok=False)
    elf = folder / "ordered.cubin"
    result = subprocess.run(
        ["nvcc", *FLAGS, str(SOURCE), "-o", str(elf)], capture_output=True, text=True
    )
    (folder / "compile.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError("nvcc failed; inspect compile.log")
    listing = subprocess.check_output(["cuobjdump", "-sass", str(elf)], text=True)
    (folder / "ordered.sass").write_text(listing)
    for name in SYMBOLS:
        body = listing.split("Function : " + name + "\n", 1)[1].split("Function :", 1)[0]
        size = "8" if name.endswith("8") else "16"
        required(
            all(op in body for op in ("HMMA.168" + size + ".F32.BF16", "LDGSTS", "LDSM")),
            "wrong native code: " + name,
        )
    report = describe(elf.read_bytes())
    dump(folder / "build.json", report)
    print(report)


class Module(_Base):
    """The launch ABI is shared with Tile4. Only the symbols and image change."""

    def __init__(self, folder):
        required(
            torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0),
            "use one Linux SM120 GPU",
        )
        torch.cuda.set_device(0)
        required(not torch.cuda.is_current_stream_capturing(), "load before capture")
        torch.empty(1, device="cuda")  # materialize the primary context
        raw = (folder / "ordered.cubin").read_bytes()
        self.build = describe(raw)
        required(self.build == load(folder / "build.json"), "source or binary changed")
        self.image = C.create_string_buffer(raw)
        self.api = lib = C.CDLL("libcuda.so.1")
        self.module = handle = C.c_void_p()
        checked(lib.cuModuleLoadData(C.byref(handle), self.image))
        self.functions = {}
        for name in SYMBOLS:
            fn = C.c_void_p()
            checked(lib.cuModuleGetFunction(C.byref(fn), handle, name.encode()))
            self.functions[name] = fn
        lib.cuLaunchKernel.argtypes = [
            C.c_void_p,
            *([C.c_uint] * 7),
            C.c_void_p,
            C.POINTER(C.c_void_p),
            C.c_void_p,
        ]


class _Plan:
    """Use AttentionCache's layer-order, exclusivity, reset and clock logic."""

    def __init__(self, cache):
        self.cache = weakref.proxy(cache)

    def prepare(self, positions):
        c = self.cache
        _check(positions, (1, Q), torch.int64, c.device, "positions")
        _check(c.kv, (c.layers, 2, H, DIRECT, D), torch.bfloat16, c.device, "ring")
        _check(c.work, WORK, torch.float32, c.device, "work")
        _no_alias(c.work, c.kv, positions)
        _no_alias(c.kv, positions)
        required(c.work.data_ptr() % 16 == c.kv.data_ptr() % 16 == 0, "misaligned cache")
        return torch.cuda.current_stream(), positions

    def layer(self, q, k, v, kv, meta):
        c = self.cache
        stream, positions = meta
        _no_alias(c.work, q, k, v)
        required(not any(x.data_ptr() % 16 for x in (q, k, v)), "misaligned input")
        score, value = VARIANTS[c.variant]
        y = torch.empty_like(q)
        c.module.launch(*score, stream, c.work, q, k, v, kv, positions)
        c.module.launch(*value, stream, y, c.work, kv, positions)
        return y


class OrderedCache(AttentionCache):
    """A single stream owns one cursor, the ring and a 384 KiB score buffer."""

    def __init__(self, *, device, module, variant="v1", layers=LAYERS):
        required(torch.device(device).type == "cuda", "CUDA required")
        required(variant in VARIANTS and isinstance(module, Module), "unknown program")
        super().__init__(device=device, backend="sdpa", layers=layers)
        self.capacity = DIRECT
        self.kv = torch.zeros((layers, 2, H, DIRECT, D), device=self.device, dtype=torch.bfloat16)
        self.work = torch.empty(WORK, device=self.device, dtype=torch.float32)
        self.backend, self.variant = "ordered4", variant
        self.module = module
        self.native = dict(
            module.build, selected=variant, kernels=[list(k) for k in VARIANTS[variant]]
        )
        self._paged = _Plan(self)

    def _head_major(self, layer):
        return self.kv[layer]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True, help="a fresh directory")
    build(parser.parse_args().build)
