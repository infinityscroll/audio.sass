"""Frozen, per-layer post-RoPE inputs. No audio or weights enter raw timing logs."""

from dataclasses import dataclass
import hashlib
import torch
from .layout import D, H, LAYERS, Q

PREFIX = 156


@dataclass
class Tape:
    prefix: torch.Tensor  # [L,2,1,H,156,D]
    inputs: torch.Tensor  # [ticks,L,3,4,H,D]
    origin: str

    @property
    def layers(self):
        return self.inputs.size(1)

    def digest(self):
        h = hashlib.sha256()
        for x in (self.prefix, *self.inputs.unbind()):
            h.update(x.contiguous().view(torch.int16).cpu().numpy())
        return h.hexdigest()

    def old(self, tick, layer):
        # Independent chronological history, without modulo or paged indirection.
        prefix = self.prefix[layer, :, 0].transpose(1, 2)
        rows = self.inputs[:tick, layer, 1:].transpose(0, 1).reshape(2, -1, H, D)
        return torch.cat((prefix, rows), 1)[:, -749:]


def synthetic(device, layers, ticks, seed=2602):
    g = torch.Generator(device=device).manual_seed(seed)
    # One float32 draw per layer/tick reduced to BF16; preserve input diversity
    # without a second full-precision tape in memory.
    prefix = torch.randn(layers, 2, 1, H, PREFIX, D, generator=g, device=device).bfloat16()
    rows = torch.empty(ticks, layers, 3, Q, H, D, dtype=torch.bfloat16, device=device)
    for tick in rows:
        tick.copy_(torch.randn(tick.shape, generator=g, device=device))
    return Tape(prefix, rows, f"synthetic:{seed}")


@torch.inference_mode()
def debug(ticks):
    """Teacher inputs from the original fused reference, debug split only."""
    import numpy as np
    from vox.assets import cases
    from vox.fused_graph import FusedState
    from vox.incremental import chunk
    from vox.runtime import load_model, pcm, processor
    from .evidence import pinned_vox

    pinned_vox()

    class RecordRope:
        def __init__(self, ops):
            self.ops = ops
            self.rms, self.gate = ops.rms, ops.gate

        def rope(self, *args):
            self.q, key = self.ops.rope(*args)
            return self.q, key

    class Recorder(FusedState):
        def update(self, key, value, layer, **kwargs):
            for dst, src in zip(self.row[layer], (self.ops.q, key, value), strict=True):
                dst.copy_(src.transpose(1, 2)[0])
            return super().update(key, value, layer, **kwargs)

    model, proc = load_model("sdpa"), processor()
    base = np.concatenate([pcm(path) for _, path in cases("debug")])
    audio = np.resize(base, (ticks + 12) * 1280)
    state = Recorder(model)
    state.ops = RecordRope(state.ops)
    first = state.prefix(chunk(proc, audio, -1).input_features)
    prefix = torch.stack([torch.stack((layer.keys, layer.values)) for layer in first.cache.layers])
    if prefix.shape != (LAYERS, 2, 1, H, PREFIX, D):
        raise RuntimeError("changed HF audio prefix")
    rows = torch.empty(ticks, LAYERS, 3, Q, H, D, dtype=torch.bfloat16, device=model.device)
    staged = torch.empty_like(state.features, device="cpu", pin_memory=True)
    for t, row in enumerate(rows):
        state.row = row
        staged.copy_(chunk(proc, audio, t).input_features)
        state.features.copy_(staged)
        state.forward()
        state.seen += Q
    if state.positions.tolist() != [list(range(PREFIX + Q * ticks, PREFIX + Q * ticks + Q))]:
        raise AssertionError("reference cursor drift")
    return Tape(prefix, rows, "Voxtral fused, debug PCM, cyclic, 480 ms")
