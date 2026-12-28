"""Device smoke for the public graph API; no checkpoint, credentials or optional controls needed."""

import argparse
import json
from pathlib import Path
import torch
from .evidence import dump, identity, required
from .graph import CapturedAttention
from .layout import BACKENDS, PAST, Q
from .oracle import chronological, errors, same_bits
from .tape import PREFIX, synthetic


@torch.inference_mode()
def check(backend, layers=2, ticks=480, variant=None):
    if not 1 <= layers <= 32 or not 1 <= ticks <= 1024:
        raise ValueError("use 1..32 layers and 1..1024 ticks")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    device = torch.device("cuda")
    tape = synthetic(device, layers, ticks)
    caller = CapturedAttention(backend=backend, layers=layers, variant=variant)
    other = CapturedAttention(backend=backend, layers=layers, variant=variant)
    caller.reset(tape.prefix)
    peer = other.step(tape.inputs[0])
    required(caller.positions.tolist() == [list(range(PREFIX, PREFIX + Q))], "peer changed cursor")
    initial = caller.input_buffer.data_ptr(), caller.positions.data_ptr()
    borrowed = None
    checks = []
    first = None
    selected = {
        1,
        2,
        147,
        148,
        149,
        150,
        151,
        153,
        154,
        155,
        216,
        217,
        218,
        345,
        346,
        347,
        473,
        474,
        475,
        ticks,
    }
    for n, row in enumerate(tape.inputs, 1):
        if n == 1:
            out = first = caller.step(row)
        else:
            caller.input_buffer.copy_(row)
            out = caller.replay()
            addresses = tuple(y.data_ptr() for y in out)
            borrowed = borrowed or addresses
            required(addresses == borrowed, "replay outputs moved")
        if n not in selected:
            continue
        seen = PREFIX + n * Q
        required(caller.positions.tolist() == [list(range(seen, seen + Q))], "wrong device clock")
        required(
            initial == (caller.input_buffer.data_ptr(), caller.positions.data_ptr()),
            "moved storage",
        )
        for layer, y in enumerate(out):
            q, k, v = row[layer]
            old = tape.old(n - 1, layer)
            ref = chronological(q, *old, k, v)
            stats = errors(y, ref)
            torch.testing.assert_close(y.float(), ref.float(), atol=0.016, rtol=0.02)
            for a, b, fresh in zip(caller.ordered(layer), old, (k, v), strict=True):
                want = torch.cat((b, fresh))[-PAST:].transpose(0, 1)[None]
                required(same_bits(a, want), "incorrect retained K or V")
            checks.append(dict(tick=n, layer=layer, **stats))
    caller.reset(tape.prefix)
    required(same_bits(first, caller.step(tape.inputs[0])), "owned result changed or reset failed")
    required(other.positions.tolist() == [[4, 5, 6, 7]], "peer advanced")
    other.reset()
    required(same_bits(peer, other.step(tape.inputs[0])), "different empty-cache output")
    with torch.cuda.stream(torch.cuda.Stream()):
        try:
            caller.replay()
        except RuntimeError as exc:
            required("stream" in str(exc), "unexpected owner error")
        else:
            raise AssertionError("foreign stream accepted")
    torch.cuda.synchronize()
    return dict(
        status="PASS",
        scope="synthetic BF16 graph check; not checkpoint or speech parity",
        backend=backend,
        variant=caller.variant,
        identity=identity(device),
        ticks=ticks,
        layers=layers,
        prefix=PREFIX,
        terminal_rows=PREFIX + ticks * Q,
        input_sha256=tape.digest(),
        captures_per_cache=1,
        independent_caches=2,
        checked_layer_ticks=len(checks),
        checked_ticks=sorted({r["tick"] for r in checks}),
        native=caller._cache.native,
        atol=0.016,
        rtol=0.02,
        ordered_kv="bitwise",
        atol_observed=max(c["max_abs"] for c in checks),
        bf16_differences=sum(c["bit_mismatches"] for c in checks),
        elements=sum(c["elements"] for c in checks),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=(*BACKENDS, "compact"), required=True)
    p.add_argument("--variant")
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--ticks", type=int, default=480)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.out and args.out.exists():
        p.error("use a fresh output file")
    r = check(args.backend, args.layers, args.ticks, args.variant)
    if args.out:
        dump(args.out, r)
    print(json.dumps(r, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
