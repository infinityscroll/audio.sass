"""One reusable CUDA graph for already rotated Q/K/V. No model or audio I/O."""

import torch
from .cache import AttentionCache
from .layout import BACKENDS, LAYERS, Q, H, D
from .ops import _check, _no_alias


class CapturedAttention:
    """Own one stream's attention cache and one replayable graph.

    ``step(x)`` returns owned, stacked [layers, 4, 32, 64] BF16 outputs. For a
    producer already writing on the owner stream, write all of ``input_buffer``
    and call ``replay()``: the returned tuple borrows memory until the next call.
    Inputs are [layers, 3, 4, 32, 64] in Q, K, V order, post absolute-position
    RoPE. Never use a single instance for concurrent streams or independent users.
    """

    def __init__(self, *, backend, device="cuda", variant=None, layers=LAYERS):
        if torch.device(device).type != "cuda":
            raise ValueError("CapturedAttention needs an NVIDIA CUDA device")
        if not torch.is_inference_mode_enabled():
            raise RuntimeError("construct and use CapturedAttention in torch.inference_mode()")
        if backend == "compact":
            if variant is not None:
                raise ValueError("compact has one fixed layout")
            from .compact import CompactCache

            cache = CompactCache(layers=layers, device=device)
        elif backend in BACKENDS:
            cache = AttentionCache(device=device, backend=backend, variant=variant, layers=layers)
        else:
            raise ValueError("select a graph backend; exact is eager only")
        self._cache = cache
        self.backend, self.variant = cache.backend, cache.variant
        self.shape = (layers, 3, Q, H, D)
        self.input_buffer = torch.zeros(self.shape, device=cache.device, dtype=torch.bfloat16)
        side = torch.cuda.Stream(device=cache.device)
        with cache.capture_stream(side):
            for _ in range(3):
                cache.run(self.input_buffer)
            side.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=side):
                self._outputs = cache.run(self.input_buffer)
            self._graph.replay()
        # Validate capture once at setup, never read the device clock on the hot path.
        if cache.positions.tolist() != [list(range(Q * 4, Q * 5))]:
            raise RuntimeError("replay did not advance the cursor once")
        self.reset()

    def reset(self, prefix=None):
        """Reset in place, optionally loading one [1,32,n,64] K/V pair per layer."""
        self._cache.reset(prefix)

    def ordered(self, layer):
        """Synchronizing diagnostic returning retained K,V oldest first."""
        return self._cache.ordered(layer)

    @property
    def positions(self):
        """Read-only by convention: the device positions of the *next* four rows."""
        return self._cache.positions

    def _submit(self, x, owned):
        c = self._cache
        with c._exclusive():
            if x is not None:
                self.input_buffer.copy_(x)
            self._graph.replay()
            return torch.stack(self._outputs) if owned else self._outputs

    def step(self, x):
        """Stage a complete tick and return an output that survives future replays."""
        _check(x, self.shape, torch.bfloat16, self._cache.device, "input")
        _no_alias(self._cache.kv, x)
        return self._submit(x, True)

    def replay(self):
        """Use input_buffer as-is. Return one borrowed [4,32,64] tensor per layer."""
        return self._submit(None, False)
