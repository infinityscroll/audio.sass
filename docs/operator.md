# Operator and cache contract

## Clock and ownership

A session owns `AttentionCache(device=..., backend='exact', variant=None, layers=32)` and all its writable storage. `layers=1..31` is for tests. Call under `torch.inference_mode()` on one owner stream. The interface is inference-only, not an autograd kernel or a general ragged KV cache. Inputs must be finite contiguous BF16 `[4,32,64]` in **row, head, dimension** order. The four Q and K rows already include RoPE; V does not. Q, K, V must not alias any cache writes. The direct implementations require 16-byte aligned vector addresses. They launch on PyTorch's current stream, register tensor lifetimes and return fresh, contiguous output. No host length is read in their inner loop.

```python
# 'layers' is the encoder's sequence of 32 modules. These projection helpers
# stand for the pinned model operations; see audio_sass/voxtral.py for real code.
cache.reset([(layer.keys, layer.values) for layer in prefix.cache.layers])
with cache.tick() as step:
    positions = cache.positions  # int64 [1,4], read-only to the caller
    for i, layer in enumerate(layers):
        q, k, v = project_and_rotate(layer, hidden, positions)
        z = step(i, q, k, v)
        hidden = residual_and_mlp(layer, hidden, z.view(1, 4, 2048))
```

- `reset()` erases the entire ring, including masked slots, and returns the clock to `[0,1,2,3]`. With a prefix, supply one chronological BF16 K,V pair of shape `[1,32,N,64]` per layer, `1 ≤ N ≤ 749`, starting at row zero. `reset` and capture do not swap ring or cursor allocations. `ordered(i)` synchronizes and returns the last `min(seen,749)` K and V rows in `[1,32,N,64]` order for diagnostics. Do not time it.
- `run(tensor)` takes `[layers,3,4,32,64]` and returns a tuple, one result per layer. Missing, duplicate, reordered, nested or stale calls fail. After a partial tick do not reuse the session without resetting it. After a device fault discard the process. Explicitly stop before the model's absolute limit of 524,288 encoder rows, including drain; the integrated `_Chain` enforces that limit. The device-only primitive trusts its owner to maintain legal positions; mutating the clock directly is unsupported.
- `torch.ops.audio_sass.attend(q,k,v,kv,positions,backend='exact',slots=None,bias=None)` is the lower-level PyTorch custom op. The `Tensor(a!)` alias contract declares the single layer's KV mutation. The low-level op **never** advances `positions`. Omit the optional metadata unless reusing the exact same tick's plan. With `exact` and no metadata the raw op reads the length on the host; `AttentionCache` instead maintains the exact width once per tick. Use the cache API for the paged controls.
- Capture after extension initialization and warmup. The implementations use explicit names and fail on unsupported backends. No silent CPU, shape, dtype, graph, or JIT-PTX fallback is made by the native loader. The `exact` fallback is ordinary eager PyTorch on CPU or CUDA and rejects CUDA capture. The separate existing Voxtral `exact` and `fused` graph banks remain unchanged and are the deployment references, not the same object as the eager fallback.

Use the high-level API, rather than constructing raw metadata, for ordinary inference. Prefix tensors must be disjoint from the cache, including views of sliced backing storage. A partial tick or failed reset poisons the session until a successful reset. All low-level output and input tensors must reside on one device. Misconstructed raw slot tables can partially mutate storage before a framework exception: there is no rollback guarantee for caller-supplied metadata.

## Why 753 rows, not 750

At absolute position `p=seen+i`, valid keys are `max(0,p-749)..p`, inclusive. The union for `i=0..3` at saturation has `749+4=753` rows. In that logical order, row `i` sees `i..i+749`. A single causal row mask, trimming to 750 after appending four, or a top-left causal alignment silently changes the problem. With 156 seed rows, decision 149 starts at 748, sees a union of 752 and discards three prior rows. Decision 150 starts at 752, with logical history starting at row three. On the 768-slot ring decision 154 is the first to wrap. Only physical addresses wrap; RoPE is indexed by the absolute int64 vector.

## Five explicit paths and the fallback

| Name | Layout and recurring work | Development variants |
|---|---|---|
| `sdpa` | `[L,2,H,768,D]`, index-copy four K and V rows, no gather. The most recent tag of slot `j` is `end-((end-j) mod 768)`, `end=seen+3`. Exclude negative tags and distances outside `[0,749]`. Share mask construction across layers. | prebuilt additive BF16 bias per tick, or boolean mask |
| `flash_attn` | `[L,2,4 pages,256,H,D]`. Set `start=floor(max(0,seen-749)/256)`, `length=seen-256*start`, rotate four physical page IDs and append inside `flash_attn_with_kvcache(causal=True,window_size=(749,0))`. At most 1,008 rows after appending, below 1,024. The local mask removes the first page's obsolete prefix. | split heuristic, one split, four splits |
| `flashinfer` | `[L,2,pages,page_size,H,D]`, fixed identity pages over 768 rows, one `BatchPrefillWithPagedKVCacheWrapper` graph plan (FA2, BF16, FP32 QK, no extra RoPE). `append_paged_kv_cache` uses physical positions. The shared physical causal/window mask is packed little-endian into the wrapper's graph buffer **each tick**. No stale host lengths or hidden re-plans. | 16- or 4-row pages |
| `cuda` | `[L,2,H,1024,D]`, fixed power-of-two direct addressing. A single C++ kernel per layer writes K,V and performs the masked reduction. No chronological workspace, cache-offset table or host sequence length. | loop unroll 1 and 2 |
| `sass` | Same direct algorithm, geometry, addresses and ABI. Independent handwritten SM120 Cubit source, two alternating fragments. Not CUDA output patched with a new name; not PTX. | paired tiles |
| `exact` (fallback only) | `[L,2,H,768,D]` with chronological gather into the actual `min(seen,749)+4` width before SDPA. Preserve reduction shape and ordering; no padding to 768. | eager, excluded from the five-way score |

Storage for 32 layers of BF16 KV is 192 MiB at 768 rows or 256 MiB at 1,024. These are logical allocations, not measured traffic or peak VRAM. FlashInfer additionally requests 128 MiB workspace and owns internal buffers. All input and output conversion required by a control is included, with the same post-RoPE start and contiguous pre-output-projection end.

## Direct algorithm and SASS provenance

`ring.cu` and `ring_sm120.sass` have a six-pointer ABI `(output, query, new_keys, new_values, layer_ring, positions)`. There are 128 CTAs, one per `(head, query)`, and 256 threads per CTA. A group of eight lanes moves 128 bytes of each BF16 row via eight vector packets. Group `g` evaluates ages `g+32j`. For ages through `i`, operands come **directly from fresh inputs**. Only age zero writes its own row. Other CTAs never read that slot: all historical loads are at least one older than the beginning of the four-row update, and the oldest visible row cannot alias the new ones. No cross-CTA barrier, atomic or read-after-append race is needed.

Each group forms a FP32 dot, scales by `log2(e)/8` and maintains an online peak, exponential mass and 64 weighted sums. Inactive groups take zero mass. A shared-memory transpose skews the eight panels by four banks each, then eight warps merge the 32 partial distributions with a new common peak. Only the final result is rounded to BF16. The hand version explicitly overlaps loading the next tile with the previous computation, interleaves shuffles, unpacks BF16 from integer halves, reserves the initial 0x400 shared bytes and issues a back-edge wait. Cubit supplies instruction scheduling/control fields. CUDA `exp2f` and the SASS `MUFU` path need not round identically; a different online reduction can also differ from library SDPA.

Finite BF16 inputs alone do not guarantee finite results. The direct kernels require dot products and unnormalized weighted sums that fit in FP32. For example, with an empty cache, zero queries and keys, and all values at the largest finite BF16 number, two equal-weight rows overflow the FP32 numerator before division, even though their mean is representable. The kernels do not clip inputs or switch to higher precision.

The `sass` loader requires a driver reporting CUDA 13 or newer before it attempts to load Cubit's default CUDA 13 image. Cubit known issue A14 reports a loader crash on driver 575 (CUDA 12.9). The pinned driver 595.71.05 is outside that warning. This guard does not apply to the nvcc-built `cuda` and `cuda2` images.

Native images are built explicitly, never on import. Use only a trusted `AUDIO_SASS_BUILD` directory: a local digest is not a signature against a malicious binary. Checks cover source, CUDA ELF text boundaries and hashes, architecture, function owner, closure of the static Cubit reports and strict rebuild. Disassembly is **not** proof of execution. In a separate run `machine.py` observes exact image bytes in a CUPTI module-load callback, obtains its CUPTI CRC, samples hard device PCs in a 64-replay range, and matches the symbol, CRC and instruction offsets to the same disassembled bytes. It requires both arithmetic and global-memory PCs and rejects lost samples. This is sampling, not an exhaustive trace. The full encoder node audit additionally checks 32 matching native functions per replay. The CPU interpreter and ISA vocabulary checks do not validate syntax, ELF construction, scoreboards, timing, driver behavior or any actual instruction execution.

## Adapter and source attribution

`integration/voxtral.patch` only adds opt-in dispatch, CLI selection and storage enumeration for the isolation check. No global monkey patch. `audio_sass.voxtral.VoxtralGraph` reuses the pinned `AudioGraph` guards, `_Chain`, convolution padding, staging, HF prefix, and the fused RMS/RoPE/gate primitives and operation order. In particular both rotary products are rounded to BF16 **before** the BF16 add. The same `LiveTranscriber` performs decoding, stage, readback and delivery. The CPU diagnostic supplies tiny CPU equivalents at the internal state seam, never a CUDA substitute. Exact and fused references are unmodified.

Primary implementation references:

- [Audio8 physical mask idea, pinned source](https://github.com/scrappylabsai/audio8-asr-lean/blob/dce4ad14f1fac6a30ecf648119223893824d8e28/engine.py#L248-L277) (adapted mathematically, not its frontend or decoder).
- [FlashAttention interface](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/flash_attn/flash_attn_interface.py) and [paged capacity check](https://github.com/Dao-AILab/flash-attention/blob/928cdea0aaa96ea99a366109cc64d4207a69b84d/csrc/flash_attn/flash_api.cpp#L1434-L1451).
- [FlashInfer paged wrapper](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.8/flashinfer/prefill.py) and [append](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.8/flashinfer/page.py).
- [Cubit](https://github.com/kacper-daftcode/cubit/tree/7fa5791cd3cb21692bc11bd4760c665c2ec3e371), its [scheduler](https://github.com/kacper-daftcode/cubit/blob/7fa5791cd3cb21692bc11bd4760c665c2ec3e371/docs/SCHEDULER_FLAGS.md) and [known issues](https://github.com/kacper-daftcode/cubit/blob/7fa5791cd3cb21692bc11bd4760c665c2ec3e371/docs/KNOWN_ISSUES.md). The hand kernel is original source; no vendor cubin or ISA database ships here.
- [NVIDIA CUPTI PC sampling API](https://docs.nvidia.com/cupti/api/group__CUPTI__PCSAMPLING__API.html) and [resource callbacks](https://docs.nvidia.com/cupti/api/group__CUPTI__CALLBACK__API.html); the bridge targets the 13.2 headers.
