"""No weights, network, recordings, GPU or adjacent checkout needed."""

import argparse
import json
import torch
from .cache import AttentionCache
from .layout import BACKENDS, D, H, LAYERS, Q
from .oracle import chronological, errors, same_bits


@torch.inference_mode()
def run(backend, device, layers):
    g = torch.Generator().manual_seed(713)
    x = torch.randn(layers, 3, Q, H, D, generator=g).bfloat16().to(device)
    cache = AttentionCache(device=device, layers=layers, backend=backend)
    y = cache.run(x)
    q, k, v = x[0]
    ref = chronological(q, k[:0], v[:0], k, v)
    got_k, got_v = cache.ordered(0)
    if not all(same_bits(a, b.transpose(0, 1)[None]) for a, b in ((got_k, k), (got_v, v))):
        raise AssertionError("append mismatch")
    if cache.positions.tolist() != [[4, 5, 6, 7]]:
        raise AssertionError("clock advanced incorrectly")
    torch.testing.assert_close(y[0].float(), ref.float(), rtol=0.02, atol=0.016)
    return dict(
        backend=backend,
        device=device,
        layers=layers,
        tick_rows=Q,
        operator=str(torch.ops.audio_sass.attend.default),
        output_shape=list(y[0].shape),
        layer_0_vs_fp32=errors(y[0], ref),
        kv_and_clock="PASS",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--backend", choices=("exact", *BACKENDS), default="exact")
    p.add_argument("--layers", type=int, default=LAYERS)
    args = p.parse_args()
    print(json.dumps(run(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
