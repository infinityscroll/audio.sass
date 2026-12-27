#!/usr/bin/env python3
"""Pinned-HF random encoder exercise; no download, checkpoint, speech, decoder or CUDA."""
import argparse
import json
import torch
from audio_sass.cache import AttentionCache
from audio_sass.oracle import errors, same_bits
from audio_sass.voxtral import _RingState
from transformers import VoxtralRealtimeConfig, VoxtralRealtimeForConditionalGeneration
from transformers.models.voxtral_realtime.modeling_voxtral_realtime import apply_rotary_pos_emb
from importlib.metadata import version


class CPUOps:
    # Match the pinned HF rounding boundaries, NOT the CUDA reduction schedule.
    def rope(self, q, k, cos, sin):
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if not self.queries:
            self.queries.append(q)
        return q, k

    @staticmethod
    def rms(x, gain):
        y = x.float()
        return gain * (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5)).bfloat16()

    @staticmethod
    def gate(gate, up):
        return torch.nn.functional.silu(gate) * up


def tiny(model_seed=817):
    if version("transformers") != "5.27.1":
        raise RuntimeError("use the pinned HF implementation")
    cfg = VoxtralRealtimeConfig(
        text_config=dict(
            hidden_size=32,
            head_dim=8,
            num_attention_heads=4,
            intermediate_size=64,
            num_hidden_layers=1,
            num_key_value_heads=2,
            vocab_size=128,
        ),
        audio_config=dict(
            hidden_size=32,
            head_dim=64,
            num_attention_heads=32,
            num_key_value_heads=32,
            intermediate_size=64,
            num_hidden_layers=2,
            sliding_window=750,
            rms_norm_eps=1e-5,
            rope_parameters={"rope_type": "default", "rope_theta": 1e6},
        ),
    )
    cfg._attn_implementation = {"": "eager", "audio_config": "sdpa", "text_config": "eager"}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(model_seed)
        return VoxtralRealtimeForConditionalGeneration(cfg).bfloat16().eval()


def isolate(cache, q, decision):
    # Same Q and same visible K/V, different offsets. Reconstruct independently
    # after the continuation. The full 753 rows still reside in the physical ring.
    seen = 156 + (decision - 1) * 4
    start = max(seen - 749, 0)
    logical = torch.arange(start, seen + 4)
    slots = logical % 768
    age = torch.arange(seen, seen + 4)[:, None] - logical
    mask = (age >= 0) & (age < 750)
    chronological = cache.kv[0].index_select(2, slots)

    def attend(kv, valid):
        bias = torch.zeros(valid.shape, dtype=torch.bfloat16).masked_fill_(~valid, float("-inf"))
        return torch.nn.functional.scaled_dot_product_attention(
            q, kv[0:1], kv[1:2], attn_mask=bias[None, None], scale=0.125
        )

    ref = attend(chronological, mask)
    left = torch.zeros_like(cache.kv[0])
    left[:, :, : len(logical)] = chronological
    left_mask = torch.zeros(4, 768, dtype=torch.bool)
    left_mask[:, : len(logical)] = mask
    padded = attend(left, left_mask)
    physical_mask = torch.zeros_like(left_mask)
    physical_mask[:, slots] = mask
    physical = attend(cache.kv[0], physical_mask)
    return dict(
        decision=decision,
        seen_before=seen,
        first_visible_row=start,
        logical_width=len(logical),
        first_slot=int(slots[0]),
        cyclic_permutation=bool((slots[1:] < slots[:-1]).any()),
        padded_left_vs_exact=errors(padded, ref),
        physical_vs_exact=errors(physical, ref),
        physical_vs_padded_left=errors(physical, padded),
    )


@torch.inference_mode()
def exercise(ticks, backend, model_seed=817):
    if ticks < 0 or (backend != "compact" and model_seed != 817):
        raise ValueError("need nonnegative ticks; alternate seeds are compact-only")
    model = tiny(model_seed)
    compact = backend == "compact"
    if compact:
        if __package__:
            from .compact import CompactCache
        else:
            from compact import CompactCache

        cache = CompactCache(layers=2)
        # The same model runs HF first and the diagnostic second on every tick.
        attention = []
        hooks = [
            layer.self_attn.o_proj.register_forward_pre_hook(lambda m, args: attention.append(args[0]))
            for layer in model.model.audio_tower.layers
        ]
        checks = {}
        mismatch_ticks = {}
    else:
        cache = AttentionCache(device="cpu", layers=2, backend=backend)
    state = _RingState(model, cache, CPUOps())
    local = []
    gen = torch.Generator().manual_seed(2602)
    ref = None
    pointers = [x.data_ptr() for x in state.mutable_tensors()]
    first = {}
    maxima = {}

    def check(name, x, y):
        if compact:
            checks[name] = checks.get(name, 0) + 1
        if not same_bits(x, y):
            if compact:
                mismatch_ticks[name] = mismatch_ticks.get(name, 0) + 1
            e = errors(x, y)
            first.setdefault(name, dict(decision=i, **e))
            maxima[name] = max(maxima.get(name, 0), e["max_abs"])

    for i in range(ticks + 1):
        x = torch.randn(1, 128, 312 if not i else 8, generator=gen)
        ref = model.model.get_audio_features(
            input_features=x.bfloat16(),
            use_cache=True,
            return_dict=True,
            cache=ref.cache if ref else None,
            padding_cache=ref.padding_cache if ref else None,
        )
        if i == 0:
            out = state.prefix(x)
        else:
            state.features.copy_(x)
            state.ops.queries = []
            out = state.forward()
            state.seen += 4
            if i in (1, 148, 149, 150, 151, 153, 154) and backend == "sdpa":
                local.append(isolate(cache, state.ops.queries[0], i))
        if compact:
            if len(attention) != 2 * cache.layers:
                raise AssertionError("missing attention output")
            for layer in range(cache.layers):
                check(f"attention{layer}", attention[cache.layers + layer], attention[layer])
            attention.clear()
            if i:
                cache._paged.check_coverage(156 + 4 * (i - 1))
        if [t.data_ptr() for t in state.mutable_tensors()] != pointers:
            raise AssertionError("persistent buffers moved")
        if state.seen != 156 + 4 * i or state.positions.tolist() != [
            list(range(state.seen, state.seen + 4))
        ]:
            raise AssertionError("absolute clock drift")
        for name, layer in state.padding.layers.items():
            check(name, layer.cache, ref.padding_cache.layers[name].cache)
        check("hidden", out.last_hidden_state, ref.last_hidden_state)
        check("projection", out.pooler_output, ref.pooler_output)
        for layer, expected in enumerate(ref.cache.layers):
            k, v = state.ordered(layer)
            check(f"k{layer}", k, expected.keys)
            check(f"v{layer}", v, expected.values)
    if any(k in first for k in ("conv1", "conv2", "k0", "v0")):
        raise AssertionError("drift before the first attention output")
    report = dict(
        scope="CPU diagnostic: random two-layer HF BF16 encoder, width 32, H32 D64; "
        "random mel features, no checkpoint, graph, decoder, transcript or GPU",
        implementation=f"{backend} vs chronological HF DynamicCache SDPA",
        layer0_attention_same_operands=local,
        relative_error="L2(delta) / L2(reference)",
        transformers=version("transformers"),
        torch=str(torch.__version__),
        continuations=ticks,
        encoder_rows=state.seen,
        first_mismatches=first,
        max_abs=maxima,
        strict_bits="FAIL" if first else "PASS",
        release_qualification=False,
    )
    if compact:
        for hook in hooks:
            hook.remove()
        report["compact"] = dict(
            model_seed=model_seed,
            feature_seed=2602,
            checks=checks,
            mismatch_ticks=mismatch_ticks,
            persistent_addresses_checked=len(pointers),
            query_windows_checked=4 * ticks,
            gather_payload_bytes_per_layer_per_continuation=cache._paged.work.nbytes,
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ticks", type=int, default=352)
    p.add_argument("--strict", action="store_true")
    p.add_argument("--backend", choices=["sdpa", "exact", "compact"], default="sdpa")
    p.add_argument("--model-seed", type=int, default=817, help="alternate model seed (compact only)")
    args = p.parse_args()
    report = exercise(args.ticks, args.backend, args.model_seed)
    print(json.dumps(report, indent=2))
    if args.strict and report["strict_bits"] != "PASS":
        raise SystemExit(1)
