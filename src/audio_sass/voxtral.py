"""Opt-in adapter for the pinned *external* Voxtral checkout. No decoder imports."""

from time import perf_counter_ns
from types import SimpleNamespace
import torch
from vox.audio_graph import AudioGraph, _Padding
from .cache import AttentionCache
from .layout import VARIANTS, Q, H, D, PAST, SCALE


PREFIX = "audio-sass:"


def parse(label):
    parts = label.split(":")
    if len(parts) not in (2, 3) or parts[0] != "audio-sass" or parts[1] not in VARIANTS:
        raise ValueError("expected audio-sass:BACKEND[:VARIANT]")
    backend = parts[1]
    variant = parts[2] if len(parts) == 3 else VARIANTS[backend][0]
    if variant not in VARIANTS[backend]:
        raise ValueError(f"invalid {backend} variant: {variant}")
    return backend, variant


class _RingState:
    """Same continuation order as vox.fused_graph.FusedState except KV/attention.

    Keep only the physical cache, no chronological work buffer. Tests may supply
    a small random HF model and matching CPU primitives here. The public adapter
    below only accepts the pinned, full CUDA model and the original fused ops.
    """

    def __init__(self, model, cache, ops):
        self.core = model.model
        tower = self.core.audio_tower
        self.history = PAST
        self.seen = 0
        self.cache, self.ops = cache, ops
        self.kv, self.positions = cache.kv, cache.positions
        self.features = torch.zeros(
            (1, tower.config.num_mel_bins, 8), dtype=torch.bfloat16, device=cache.device
        )
        self.padding = _Padding(tower.embedder, self.features)
        self.gains = [
            (l.self_attn_layer_norm.weight.detach(), l.final_layer_norm.weight.detach())
            for l in tower.layers
        ]
        self.final = tower.norm.weight.detach()
        if len(self.gains) != cache.layers or any(l.self_attn.scaling != SCALE for l in tower.layers):
            raise ValueError("layer count or attention scaling changed")

    def mutable_tensors(self):
        yield self.kv
        yield self.positions
        yield self.features
        yield from self.padding.buffers.values()
        if self.cache._paged is not None:
            yield from (x for x in vars(self.cache._paged).values() if isinstance(x, torch.Tensor))

    def get_seq_length(self):
        return self.seen  # host mirror for HF; every computational path reads the device vector

    def ordered(self, layer):
        return self.cache.ordered(layer)

    def prefix(self, x):
        out = self.core.get_audio_features(
            input_features=x.to(self.features), use_cache=True, return_dict=True
        )
        self.seen = out.cache.get_seq_length()
        if self.seen != x.shape[-1] // 2 or self.seen > PAST:
            raise ValueError("unexpected encoder prefix")
        self.cache.reset([(layer.keys, layer.values) for layer in out.cache.layers])
        for name, layer in self.padding.layers.items():
            layer.cache.copy_(out.padding_cache.layers[name].cache)
        return out

    def forward(self):
        tower = self.core.audio_tower
        op = self.ops
        x = tower.embedder(self.features, padding_cache=self.padding)
        cos, sin = tower.rotary_emb(x, position_ids=self.positions)
        with self.cache.tick() as step:
            for i, (layer, (g1, g2)) in enumerate(zip(tower.layers, self.gains, strict=True)):
                a = layer.self_attn
                y = op.rms(x, g1)
                q = a.q_proj(y).view(1, Q, H, D).transpose(1, 2)
                k = a.k_proj(y).view(1, Q, H, D).transpose(1, 2)
                v = a.v_proj(y).view(Q, H, D)
                # The existing native primitive preserves every BF16 rounding
                # point in the two products + add. Positions never wrap.
                q, k = op.rope(q, k, cos, sin)
                z = step(i, q.transpose(1, 2)[0], k.transpose(1, 2)[0], v)
                x = x + a.o_proj(z.view(1, Q, H * D))
                y = op.rms(x, g2)
                f = layer.mlp
                x = x + f.down_proj(op.gate(f.gate_proj(y), f.up_proj(y)))
        hidden = op.rms(x, self.final)
        projected = self.core.multi_modal_projector(hidden.reshape(1, 1, -1))
        return SimpleNamespace(last_hidden_state=hidden, pooler_output=projected)


class VoxtralGraph(AudioGraph):
    """One graph for all eight-mel continuations. Prefix remains the original HF path."""

    def __init__(self, model, label):
        self.label = label
        self.backend, self.variant = parse(label)
        super().__init__(model)  # pinned model checks, _Chain, staging, stream ownership

    def state_type(self, model):
        from vox.audio_ops import Ops

        cfg = model.model.audio_tower.config
        if (cfg.hidden_act, cfg.num_attention_heads, cfg.intermediate_size, cfg.rms_norm_eps) != (
            "silu",
            H,
            5120,
            1e-5,
        ):
            raise ValueError("wrong audio tower")
        cache = AttentionCache(device=model.device, backend=self.backend, variant=self.variant)
        return _RingState(model, cache, Ops())

    def _capture(self):
        state = self._state
        side = torch.cuda.Stream(device=self._stream.device)
        with state.cache.capture_stream(side):
            # Warm an actual fill shape and saturated device lengths. No host
            # lengths enter the recorded layer loop. The prefix erases all this.
            for row in (156, 752, 1020):
                torch.arange(row, row + Q, out=state.positions.view(-1))
                state.forward()
            side.synchronize()
            started = perf_counter_ns()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=side):
                self._captured = state.forward()
            self._capture_ms = (perf_counter_ns() - started) / 1e6
            before = state.positions.clone()
            self._graph.replay()
            if not torch.equal(state.positions, before + Q):
                raise RuntimeError("captured setup tick did not advance the shared device clock")

    def _submit(self, mode, x):
        return super()._submit("replay" if mode == "fill" else mode, x)

    def stats(self):
        c, state = self._chain, self._state
        return dict(
            kind=self.label,
            backend=self.backend,
            variant=self.variant,
            region="one 8-mel encoder + projector graph, physical KV, absolute RoPE",
            setup_ms=self._setup_ms,
            capture_ms=self._capture_ms,
            captures=1,
            warmup_forwards=3,
            setup_replays=1,
            setup_device_cursor_check=True,
            eager_prefills=int(bool(c.prefix)),
            prefix_positions=c.prefix,
            eager_fill_ticks=0,
            fill_replays=c.fill,
            replays=c.fill + c.replays,
            encoder_positions=c.seen,
            staged_continuations=c.fill + c.replays,
            blocking_h2d_continuations=self._host_ticks,
            cuda_cast_continuations=self._device_ticks,
            ring_bytes=state.kv.nbytes,
            chronological_scratch_bytes=0,
            failed=c.failed or state.cache.failed,
            native=state.cache.native,
            audio_binary_sha256=state.ops.digest,
            uncaptured=[
                "processor, host BF16 staging and H2D",
                "HF prefix, cache erase and seed",
                "decoder staging, unchanged decoder, readback, callbacks",
            ],
        )
