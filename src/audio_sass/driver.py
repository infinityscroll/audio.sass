"""Launch a checked native-only image on the current PyTorch stream via libcuda."""

from ctypes import CDLL, POINTER, byref, c_char_p, c_int, c_uint, c_void_p, cast, create_string_buffer
import json
import os
from pathlib import Path
from threading import Lock
import torch
from .build import (
    CUBIT_REV,
    KERNELS,
    SOURCES,
    SYMBOLS,
    TABLE,
    architecture,
    digest,
    legality,
    text_section,
)

# Keep modules alive for the life of the process: a user graph can outlive a cache.
_MODULES = {}
_LOCK = Lock()


def read_image(op, root, sm):
    kind = "cuda" if op.startswith("cuda") else "sass"
    directory = root / kind
    receipt = json.loads((directory / "build.json").read_text())
    data = (directory / "ring.cubin").read_bytes()
    symbol = SYMBOLS[op]
    section = text_section(data, symbol)
    if (
        receipt["kind"] != kind
        or receipt["sm"] != sm
        or receipt["source_sha256"] != digest((KERNELS / SOURCES[kind]).read_bytes())
        or receipt["image_sha256"] != digest(data)
        or receipt["functions"][symbol] != dict(text_sha256=digest(section), words=len(section) // 16)
    ):
        raise ValueError("wrong build/device or changed image; rebuild in a new directory")
    if kind == "sass":
        report = (directory / "legality.jsonl").read_bytes()
        if (
            receipt["legality_sha256"] != digest(report)
            or receipt["cubit"] != CUBIT_REV
            or receipt["table_sha256"] != TABLE
            or receipt["roundtrip"] != "strict"
            or sm != 120
        ):
            raise ValueError("unverified SM120 image")
        from .assembly import verify_roundtrip

        analyzed = json.loads(report)
        legality(analyzed)
        actual = verify_roundtrip(directory, KERNELS / SOURCES[kind], data, section, symbol)
        if actual["instructions"] != analyzed["instructions"] or any(
            receipt.get(key) != value for key, value in actual.items()
        ):
            raise ValueError("changed Cubit semantic audit")
    return receipt, symbol, data


def _check(code, where):
    if code:
        raise RuntimeError(f"{where}: CUDA driver result {code}")


class _Module:
    def __init__(self, op):
        sm = architecture(op)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("initialize native images before graph capture")
        if not os.getenv("AUDIO_SASS_BUILD"):
            raise RuntimeError("set AUDIO_SASS_BUILD to a trusted audio_sass.build --out directory")
        self.root = Path(os.environ["AUDIO_SASS_BUILD"]).resolve()
        receipt, symbol, data = read_image(op, self.root, sm)
        self.driver = drv = CDLL("libcuda.so.1")
        if op == "sass":
            # Cubit defaults to CUDA 13 ELF identity. Older loaders may crash
            # before cuModuleLoadData can return a CUDA error (Cubit A14).
            version = c_int()
            _check(drv.cuDriverGetVersion(byref(version)), "cuDriverGetVersion")
            if version.value < 13000:
                raise RuntimeError("SM120 Cubit images require a CUDA 13+ driver")
        self.module = mod = c_void_p()
        self.function = fn = c_void_p()
        self.image = image = create_string_buffer(data)
        _check(drv.cuModuleLoadData(byref(mod), image), "cuModuleLoadData")
        _check(drv.cuModuleGetFunction(byref(fn), mod, symbol.encode()), "cuModuleGetFunction")
        if hasattr(drv, "cuFuncLoad"):
            _check(drv.cuFuncLoad(fn), "cuFuncLoad")
        name = c_char_p()
        owner = c_void_p()
        _check(drv.cuFuncGetModule(byref(owner), fn), "cuFuncGetModule")
        if hasattr(drv, "cuFuncGetName"):
            _check(drv.cuFuncGetName(byref(name), fn), "cuFuncGetName")
            if name.value != symbol.encode():
                raise RuntimeError("different CUfunction resolved")
        if owner.value != mod.value:
            raise RuntimeError("foreign module owns function")
        attrs = {}
        for key, which in [
            ("binary_version", 6),
            ("registers", 4),
            ("shared_bytes", 1),
            ("block_limit", 0),
        ]:
            value = c_int()
            _check(drv.cuFuncGetAttribute(byref(value), which, fn), "cuFuncGetAttribute")
            attrs[key] = value.value
        if attrs["binary_version"] != sm or attrs["block_limit"] < 256:
            raise RuntimeError("incompatible image attributes")
        if op == "sass" and attrs["shared_bytes"] < 8576:
            raise RuntimeError("insufficient static shared memory")
        self.info = dict(
            image_sha256=receipt["image_sha256"],
            source_sha256=receipt["source_sha256"],
            symbol=symbol,
            **receipt["functions"][symbol],
            **attrs,
        )
        drv.cuLaunchKernel.argtypes = [c_void_p, *([c_uint] * 7), c_void_p, POINTER(c_void_p), c_void_p]
        drv.cuLaunchKernel.restype = c_int

    def call(self, q, k, v, kv, positions):
        stream = torch.cuda.current_stream()
        if stream.device != q.device:
            raise RuntimeError("current stream/device mismatch")
        y = torch.empty_like(q)
        tensors = (y, q, k, v, kv, positions)
        for t in tensors:
            t.record_stream(stream)
        values = [c_void_p(t.data_ptr()) for t in tensors]
        params = (c_void_p * 6)(*(cast(byref(p), c_void_p) for p in values))
        _check(
            self.driver.cuLaunchKernel(
                self.function, 128, 1, 1, 256, 1, 1, 0, stream.cuda_stream, params, None
            ),
            "cuLaunchKernel",
        )
        return y


def initialize(op):
    key = (torch.cuda.current_device(), op)
    with _LOCK:
        if key not in _MODULES:
            _MODULES[key] = _Module(op)
        module = _MODULES[key]
        if Path(os.environ["AUDIO_SASS_BUILD"]).resolve() != module.root:
            raise RuntimeError("build root changed; start a new process")
        return dict(module.info)


def launch(op, q, k, v, kv, positions):
    key = (q.device.index, op)
    if key not in _MODULES:
        initialize(op)
    return _MODULES[key].call(q, k, v, kv, positions)
