"""Explicit opt-in only. A missing library, failing graph or bad image is a test failure."""

import os
import unittest
import torch
from audio_sass import AttentionCache
from audio_sass.layout import BACKENDS, VARIANTS
from audio_sass.runner import Arm
from audio_sass.tape import synthetic
from audio_sass.oracle import same_bits


@unittest.skipUnless(os.environ.get("AUDIO_SASS_GPU_TEST") == "1", "authorized Linux NVIDIA run only")
class DeviceTests(unittest.TestCase):
    @torch.inference_mode()
    def test_isolation_replay_reset_and_storage(self):
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda")
        tape = synthetic(device, 2, 220)
        other = synthetic(device, 2, 3, seed=391)
        for name in BACKENDS:
            with self.subTest(name=name):
                variant = VARIANTS[name][0]
                a, b = (Arm(t, name, variant, "graph") for t in (tape, other))
                self.assertNotEqual(a.cache.kv.data_ptr(), b.cache.kv.data_ptr())
                a.validate(tape)
                a.x.copy_(tape.inputs[0])
                b.x.copy_(other.inputs[0])
                before = [x.clone() for x in a.submit()]
                b.submit()
                a.check_clock(1)
                a.cache.reset(tape.prefix)
                b.check_clock(5)
                for first, repeated in zip(before, a.submit()):
                    self.assertTrue(same_bits(first, repeated))
                a.check_clock(1)
                torch.cuda.synchronize()
                second = torch.cuda.Stream()
                with torch.cuda.stream(second), self.assertRaisesRegex(RuntimeError, "stream"):
                    a.cache.run(tape.inputs[0])

    @torch.inference_mode()
    def test_bad_native_alignment_rejected_before_launch(self):
        for name in ("cuda", "sass"):
            cache = AttentionCache(device="cuda", layers=1, backend=name)
            storage = torch.empty(3 * 4 * 32 * 64 + 1, dtype=torch.bfloat16, device="cuda")
            with self.assertRaisesRegex(ValueError, "aligned"):
                cache.run(storage[1:].view(1, 3, 4, 32, 64))


if __name__ == "__main__":
    unittest.main()
