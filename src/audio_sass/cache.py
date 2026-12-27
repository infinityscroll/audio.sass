"""One batch-one stream, private fixed storage, one all-layer clock."""

from contextlib import contextmanager
import platform
from threading import Lock
import torch

from .layout import BACKENDS, VARIANTS, Q, H, D, LAYERS, PAST, RING, DIRECT, physical, exact_plan
from .ops import attend, _check_qkv, _no_alias


class AttentionCache:
    """Inference-only cache for a single ordered audio stream.

    Use ``with cache.tick() as step`` around the complete layer loop. Call
    ``step(i, q, k, v)`` once in order, with post-RoPE BF16 [4,32,64] values.
    Inputs are borrowed on the owner stream. Never retain or call ``step`` after
    the context. On exception discard the partial tick and reset before reuse.
    """

    def __init__(self, *, device, backend="exact", variant=None, layers=LAYERS):
        if type(layers) is not int or not 1 <= layers <= LAYERS:
            raise ValueError("layers must be in 1..32; use 32 for the checkpoint")
        if backend not in (*BACKENDS, "exact"):
            raise ValueError(f"backend must be exact or one of {BACKENDS}")
        self.backend = backend
        options = ("chronological",) if backend == "exact" else VARIANTS[backend]
        self.variant = options[0] if variant is None else variant
        if self.variant not in options:
            raise ValueError(f"unsupported {backend} variant: {self.variant}")
        device = torch.device(device)
        if device.type == "cuda":
            if platform.system() != "Linux" or not torch.cuda.is_available():
                raise RuntimeError("CUDA needs Linux/NVIDIA")
            device = torch.device(
                "cuda", torch.cuda.current_device() if device.index is None else device.index
            )
            if device.index != torch.cuda.current_device() or torch.cuda.is_current_stream_capturing():
                raise RuntimeError("construct on the owning CUDA device before capture")
            if torch.version.hip or not torch.cuda.is_bf16_supported():
                raise RuntimeError("NVIDIA BF16 device required")
            if (
                backend in ("exact", "sdpa")
                and torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()
            ):
                raise RuntimeError("disable reduced-precision math SDPA before creating the cache")
        elif device.type != "cpu" or backend not in ("exact", "sdpa"):
            raise RuntimeError(f"{backend} requires Linux/NVIDIA; no emulated fallback")
        else:
            # CPU allocations always report unindexed cpu, even for cpu:0.
            device = torch.device("cpu")
        self.device = device
        self.layers = layers
        self._lock = Lock()
        self.failed = False
        self._owner = torch.cuda.current_stream(device) if device.type == "cuda" else None
        self.positions = torch.arange(Q, device=device).view(1, Q)
        self._paged = None
        self.native = None
        self.op = backend
        if backend in ("flash_attn", "flashinfer"):
            from .controls import FlashAttention, FlashInfer

            cls = FlashAttention if backend == "flash_attn" else FlashInfer
            self._paged = cls(device, self.variant)
            self.capacity = self._paged.capacity
            shape = (self.capacity, H, D)
        else:
            if backend in ("exact", "sdpa"):
                self._retained = 0
                self.axis = torch.arange(RING, device=device)
                self.capacity = RING
            else:
                from .driver import initialize

                self.op = "cuda2" if self.variant == "unroll2" else backend
                self.native = initialize(self.op)
                self.capacity = DIRECT
            shape = (H, self.capacity, D)
        self.kv = torch.zeros((layers, 2, *shape), device=device, dtype=torch.bfloat16)

    def _check_owner(self):
        if self._owner is not None and torch.cuda.current_stream() != self._owner:
            raise RuntimeError("cache belongs to a different CUDA stream")
        if not torch.is_inference_mode_enabled():
            raise RuntimeError("use torch.inference_mode()")

    @contextmanager
    def capture_stream(self, stream):
        """Permit one synchronized, exclusive setup/capture on a side stream."""
        self._check_owner()
        if self._owner is None or stream.device != self.device or self._lock.locked():
            raise RuntimeError("capture needs idle, same-device, CUDA storage")
        owner = self._owner
        stream.wait_stream(owner)
        with torch.cuda.stream(stream):
            self._owner = stream
            try:
                yield
            finally:
                self._owner = owner
                owner.wait_stream(stream)

    @contextmanager
    def _exclusive(self, reset=False):
        self._check_owner()
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("concurrent or nested cache use")
        try:
            if self.failed and not reset:
                raise RuntimeError("partial tick: reset cache before reuse")
            self.failed = True
            yield
            self.failed = False
        finally:
            self._lock.release()

    def reset(self, prefix=None):
        """Reset in place, optionally seeding a list of HF [1,H,N,D] K,V pairs."""
        with self._exclusive(reset=True):
            n = 0
            if prefix is not None:
                prefix = list(prefix)
                if len(prefix) != self.layers:
                    raise ValueError("one prefix pair per layer required")
                for i, pair in enumerate(prefix):
                    if len(pair) != 2:
                        raise ValueError("prefix requires (key, value) pairs")
                    for j, x in enumerate(pair):
                        if x.ndim != 4 or x.dtype != torch.bfloat16 or x.device != self.device:
                            raise ValueError("prefix must be device-matched 4D BF16")
                        if i == 0 and j == 0:
                            n = x.shape[-2]
                        if x.shape != (1, H, n, D) or not 1 <= n <= PAST:
                            raise ValueError("unexpected HF prefix shape")
                        # A sliced storage may start inside the ring. Check the full
                        # backing range since HF prefixes need not be contiguous.
                        storage = x.untyped_storage()
                        lo, src = self.kv.data_ptr(), storage.data_ptr()
                        if src < lo + self.kv.nbytes and lo < src + storage.nbytes():
                            raise ValueError("prefix overlaps destination")
            # SDPA and FlashInfer can read masked slots. Erase even records from
            # a previous long utterance. This never reallocates captured storage.
            self.kv.zero_()
            if prefix is not None:
                for i, pair in enumerate(prefix):
                    for dst, src in zip(self._head_major(i), pair, strict=True):
                        dst[:, :n].copy_(src[0])
            torch.arange(n, n + Q, out=self.positions.view(-1))
            self._retained = n

    def _head_major(self, layer):
        data = self.kv[layer]
        return data if self._paged is None else data.transpose(1, 2)

    def ordered(self, layer):
        """Diagnostic only: synchronize and materialize HF's retained K,V order."""
        self._check_owner()
        if self.failed or self._lock.locked() or not 0 <= layer < self.layers:
            raise RuntimeError("need an idle, valid layer")
        seen = int(self.positions[0, 0].item())
        idx = torch.arange(max(seen - PAST, 0), seen, device=self.device) % self.capacity
        k, v = self._head_major(layer).index_select(2, idx).unbind()
        return k[None], v[None]

    def _prepare(self):
        if self.backend == "exact":
            return exact_plan(self.positions, self._retained)
        if self._paged is not None:
            return self._paged.prepare(self.positions)
        if self.backend == "sdpa":
            slots, mask = physical(self.positions, self.axis)
            bias = mask.view(1, 1, Q, RING)
            if self.variant == "bias":
                bias = self.kv.new_zeros(bias.shape).masked_fill_(~bias, float("-inf"))
            return slots, bias
        return None, None

    @contextmanager
    def tick(self):
        with self._exclusive():
            meta = self._prepare()
            next_layer = 0
            open_tick = True

            def step(layer, q, k, v):
                nonlocal next_layer
                self._check_owner()
                if (
                    not open_tick
                    or type(layer) is not int
                    or layer != next_layer
                    or layer >= self.layers
                ):
                    raise ValueError("one call per layer in order within this tick")
                _check_qkv(q, k, v, self.device)
                _no_alias(self.kv, q, k, v)
                kv = self.kv[layer]
                if self._paged is not None:
                    result = self._paged.layer(q, k, v, kv, meta)
                else:
                    result = attend(q, k, v, kv, self.positions, self.op, *meta)
                next_layer += 1
                return result

            try:
                yield step
                if next_layer != self.layers:
                    raise ValueError("missing layer: do not advance a partial tick")
                if self.backend == "exact":
                    self._retained = min(self._retained + Q, PAST)
                self.positions.add_(Q)  # the single update; captured for all subsequent replays
            finally:
                open_tick = False

    def run(self, inputs):
        """Convenience call using [layers,3,4,32,64]; no projection or rotation."""
        if inputs.shape != (self.layers, 3, Q, H, D):
            raise ValueError("expected [layers,3,4,32,64]")
        with self.tick() as step:
            return tuple(step(i, *x.unbind()) for i, x in enumerate(inputs.unbind()))
