"""Matched paged controls. Their real APIs, not substitutions with generic SDPA."""

from hashlib import sha256
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path

import torch
from .layout import D, H, Q, PAST, RING, SCALE, FA_PAGE, FA_PAGES, FI_PAGE
from .layout import fa_pages, physical, pack_mask


# SHA-256 of raw upstream Python files, including FA's public re-export.
# This checks frontend identity only, not native build provenance or execution.
_SOURCE_SHA256 = {
    # Dao-AILab/flash-attention @ 928cdea0aaa96ea99a366109cc64d4207a69b84d
    "flash-attn": {
        "flash_attn/__init__.py": "b26af89142495543726c13defd4913c43476accd46eb13f99375c96c9eb5e28c",
        "flash_attn/flash_attn_interface.py": (
            "b34bea722e031533e917e527d317f55ba75095657a139c0cf0335520a7b39bb9"
        ),
    },
    # flashinfer-ai/flashinfer @ v0.7.8
    "flashinfer-python": {
        "flashinfer/page.py": "a1463519e48276b9ec7babecd45a88160fb3c764b274797f3c5fdf961470a6d9",
        "flashinfer/prefill.py": "a85b55b9020eab158b0d29b0500e65738ab3484bb884150980217a496ccd20e1",
    },
}


def _require(package, pinned):
    """Check installed files once per control construction, outside capture."""
    dist = distribution(package)
    actual = dist.version.split("+")[0]
    if actual != pinned:
        raise RuntimeError(f"need {package}=={pinned}, found {actual}")
    files = {str(path) for path in dist.files or ()}
    sources = {}
    for relative, expected in _SOURCE_SHA256[package].items():
        if relative not in files:
            raise RuntimeError(f"{package} does not list {relative}")
        path = Path(dist.locate_file(relative))
        try:
            digest = sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise RuntimeError(f"cannot verify {package} source {path}") from exc
        if digest != expected:
            raise RuntimeError(f"{package} source mismatch for {relative}: SHA-256 {digest}")
        name = relative.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
        sources[name] = path
    # A different checkout on sys.path can shadow an intact installed distribution.
    for name, path in sources.items():
        origin = getattr(import_module(name), "__file__", None)
        if not origin or Path(origin).resolve() != path.resolve():
            raise RuntimeError(f"{name} imported from {origin}, expected {path}")


class FlashAttention:
    capacity = FA_PAGE * FA_PAGES

    def __init__(self, device, variant):
        # The pinned 2.8.4 source uses C++20 for PyTorch >= 2.13 and skips
        # its eager max().item() capacity check specifically during capture.
        _require("flash-attn", "2.8.4")
        from flash_attn import flash_attn_with_kvcache

        self.run = flash_attn_with_kvcache
        self.splits = {"auto": 0, "split1": 1, "split4": 4}[variant]
        self.pages = torch.arange(FA_PAGES, dtype=torch.int32, device=device)

    def prepare(self, positions):
        return fa_pages(positions, self.pages)

    def layer(self, q, k, v, kv, meta):
        table, lengths = meta
        kc, vc = kv.view(2, FA_PAGES, FA_PAGE, H, D).unbind()
        # Bottom-right alignment: query i sees [len+i-749, len+i]. The first
        # page is rotated only after its last visible row ages out. RoPE is done.
        out = self.run(
            q[None],
            kc,
            vc,
            k=k[None],
            v=v[None],
            cache_seqlens=lengths,
            block_table=table,
            causal=True,
            softmax_scale=SCALE,
            window_size=(PAST, 0),
            num_splits=self.splits,
        )
        return out[0].contiguous()


class FlashInfer:
    capacity = RING

    def __init__(self, device, variant):
        _require("flashinfer-python", "0.7.8")
        from flashinfer.page import append_paged_kv_cache
        from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper

        self.append = append_paged_kv_cache
        self.page = FI_PAGE if variant == "page16" else 4
        pages = RING // self.page
        i32 = dict(dtype=torch.int32, device=device)
        self.axis = torch.arange(RING, device=device)
        self.weights = 1 << torch.arange(8, **i32)
        self.batch = torch.zeros(Q, **i32)
        self.workspace = torch.empty(128 << 20, dtype=torch.uint8, device=device)
        self.qptr = torch.empty(2, **i32)
        self.kptr = torch.empty(2, **i32)
        self.index = torch.empty(pages, **i32)
        self.last = torch.empty(1, **i32)
        self.mask = torch.empty(Q * RING // 8, device=device, dtype=torch.uint8)
        self.mptr = torch.empty(2, **i32)
        self.wrapper = BatchPrefillWithPagedKVCacheWrapper(
            self.workspace,
            kv_layout="NHD",
            use_cuda_graph=True,
            backend="fa2",
            qo_indptr_buf=self.qptr,
            paged_kv_indptr_buf=self.kptr,
            paged_kv_indices_buf=self.index,
            paged_kv_last_page_len_buf=self.last,
            custom_mask_buf=self.mask,
            mask_indptr_buf=self.mptr,
        )
        # Fixed identity pages, including the yet-to-fill zero slots. No stale
        # dynamic-length plan. Stage into the wrapper's public graph buffers.
        # Pass a boolean seed so FlashInfer computes mask_indptr in packed bytes.
        self.wrapper.plan(
            torch.tensor([0, Q], **i32),
            torch.tensor([0, pages], **i32),
            torch.arange(pages, **i32),
            torch.tensor([self.page], **i32),
            H,
            H,
            D,
            self.page,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            sm_scale=SCALE,
            pos_encoding_mode="NONE",
            use_fp16_qk_reduction=False,
            custom_mask=torch.ones(Q * RING, dtype=torch.bool, device=device),
        )

    def prepare(self, positions):
        slots, valid = physical(positions, self.axis)
        # The bit packing and the update of the graph's public mask buffer are
        # both recurring work, shared across all 32 layers, inside capture.
        self.mask.copy_(pack_mask(valid, self.weights))
        return slots.int()

    def layer(self, q, k, v, kv, slots):
        planes = kv.view(2, RING // self.page, self.page, H, D).unbind()
        self.append(k, v, self.batch, slots, planes, self.index, self.kptr, self.last, kv_layout="NHD")
        return self.wrapper.run(q, planes).contiguous()
