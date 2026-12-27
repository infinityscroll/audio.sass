"""One measured layout, session and graph executable. No replay-time re-planning."""

from time import perf_counter_ns
import torch
from .cache import AttentionCache
from .evidence import required
from .layout import Q, PAST
from .oracle import chronological, same_bits, errors
from .tape import PREFIX


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def memory(device):
    if device.type != "cuda":
        return None
    free, total = torch.cuda.mem_get_info(device)
    return dict(
        device_used=total - free,
        allocated=torch.cuda.memory_allocated(device),
        reserved=torch.cuda.memory_reserved(device),
        peak_allocated=torch.cuda.max_memory_allocated(device),
        peak_reserved=torch.cuda.max_memory_reserved(device),
    )


def millis(start):
    return (perf_counter_ns() - start) / 1e6


class Arm:
    def __init__(self, tape, backend, variant, mode):
        self.device = device = tape.inputs.device
        self.name = f"{backend}:{variant}:{mode}"
        self.mode = mode
        required(
            mode in ("eager", "graph") and (mode == "eager" or device.type == "cuda"),
            "CUDA graph mode requires a CUDA device",
        )
        sync(device)
        before = memory(device)
        started = perf_counter_ns()
        self.cache = cache = AttentionCache(
            device=device, backend=backend, variant=variant, layers=tape.layers
        )
        self.x = tape.inputs[0].clone()
        self.graph = None
        capture_ms = 0.0
        cache.reset(tape.prefix)
        if mode == "graph":
            side = torch.cuda.Stream(device=device)
            with cache.capture_stream(side):
                for _ in range(3):
                    cache.run(self.x)
                side.synchronize()
                begin = perf_counter_ns()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=side):
                    self.captured = cache.run(self.x)
                capture_ms = millis(begin)
                self.graph.replay()
        else:
            for _ in range(4):
                cache.run(self.x)
        sync(device)
        self.check_clock(4)
        self.setup = dict(
            backend=backend,
            variant=variant,
            mode=mode,
            setup_ms=millis(started),
            captures=int(self.graph is not None),
            capture_ms=capture_ms,
            setup_replays=int(self.graph is not None),
            ring_bytes=cache.kv.nbytes,
            capacity=cache.capacity,
            native=cache.native,
            bytes_before=before,
            bytes_after=memory(device),
            one_time_plans=int(backend == "flashinfer"),
            recurring_host_plans=0,
        )
        if device.type == "cuda":
            # Pre-create the events outside timed submissions (CUDA events initialize lazily).
            self.events = [
                (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                for _ in tape.inputs
            ]
            for a, b in self.events:
                a.record()
                b.record()
            sync(device)

    def check_clock(self, ticks):
        n = PREFIX + Q * ticks
        required(self.cache.positions.tolist() == [list(range(n, n + Q))], "device cursor mismatch")

    def submit(self):
        if self.graph is None:
            return self.cache.run(self.x)
        self.graph.replay()
        return self.captured

    def validate(self, tape):
        """Untimed operator tolerance screen. NOT the checkpoint's strict bit-equality gate."""
        cache = self.cache
        pointers = (cache.positions.data_ptr(), cache.kv.data_ptr(), self.x.data_ptr())
        cache.reset(tape.prefix)
        selected = {
            0,
            1,
            147,
            148,
            149,
            150,
            152,
            153,
            154,
            216,
            217,
            218,
            344,
            345,
            346,
            472,
            473,
            474,
            len(tape.inputs) - 1,
        }
        checkpoints = []
        for t, row in enumerate(tape.inputs):
            self.x.copy_(row)
            out = self.submit()
            if t not in selected:
                continue
            self.check_clock(t + 1)
            required(
                pointers == (cache.positions.data_ptr(), cache.kv.data_ptr(), self.x.data_ptr()),
                "persistent storage moved",
            )
            maxima = dict(max_abs=0.0, rms=0.0, relative_l2=0.0)
            mismatches = elements = 0
            for i, result in enumerate(out):
                q, k, v = row[i]
                old = tape.old(t, i)
                ref = chronological(q, *old, k, v)
                stats = errors(result, ref)
                torch.testing.assert_close(result.float(), ref.float(), atol=0.016, rtol=0.02)
                for key in maxima:
                    maxima[key] = max(maxima[key], stats[key] or 0.0)
                mismatches += stats["bit_mismatches"]
                elements += stats["elements"]
                k_now, v_now = cache.ordered(i)
                for actual, previous, delta in ((k_now, old[0], k), (v_now, old[1], v)):
                    expected = torch.cat((previous, delta))[-PAST:].transpose(0, 1)[None]
                    required(same_bits(actual, expected), f"KV mismatch at layer {i}, tick {t + 1}")
            checkpoints.append(
                dict(tick=t + 1, bit_mismatches=mismatches, elements=elements, layer_maxima=maxima)
            )
        cache.reset(tape.prefix)
        self.check_clock(0)
        return dict(
            status="PASS",
            positions="device",
            kv="finite BF16 bit equality at checkpoints",
            numerical="vs explicit FP32 then BF16; atol=.016 rtol=.02; operator screening only",
            checkpoints=checkpoints,
        )

    def time(self, tape):
        sync(self.device)
        start = perf_counter_ns()
        self.cache.reset(tape.prefix)
        sync(self.device)
        reset_ms = millis(start)
        cursor = self.cache.positions.data_ptr()
        latency = []
        begin = perf_counter_ns()
        for t, row in enumerate(tape.inputs):
            # Already post-RoPE, layer-distinct projected inputs. This D2D copy is
            # fixture delivery, not layout conversion. Every backend's own packing,
            # metadata, append, attention, output layout and cursor are inside.
            self.x.copy_(row)
            if self.device.type == "cuda":
                a, b = self.events[t]
                a.record()
                out = self.submit()
                b.record()
            else:
                started = perf_counter_ns()
                out = self.submit()
                latency.append(millis(started))
        sync(self.device)
        block_ms = millis(begin)
        if self.device.type == "cuda":
            latency = [a.elapsed_time(b) for a, b in self.events]
        self.check_clock(len(latency))
        required(
            self.cache.positions.data_ptr() == cursor and all(t > 0 for t in latency),
            "bad timing or clock storage",
        )
        required(all(bool(torch.isfinite(y).all()) for y in out), "nonfinite terminal output")
        return dict(
            arm=self.name,
            reset_ms=reset_ms,
            latency_ms=latency,
            wall_with_fixture_ms=block_ms,
            terminal_rows=PREFIX + Q * len(latency),
            memory_bytes=memory(self.device),
        )
