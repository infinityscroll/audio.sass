import unittest
from unittest.mock import patch

import torch
from audio_sass import CapturedAttention
from audio_sass.check import check


class GraphAPI(unittest.TestCase):
    def test_explicit_device_and_no_eager_substitution(self):
        with self.assertRaisesRegex(ValueError, "CUDA device"):
            CapturedAttention(device="cpu", backend="sdpa")
        with self.assertRaisesRegex(RuntimeError, "inference_mode"):
            CapturedAttention(backend="sdpa")
        with torch.inference_mode(), self.assertRaisesRegex(ValueError, "eager only"):
            CapturedAttention(backend="exact")

    def test_reject_invalid_diagnostic_dimensions_before_allocation(self):
        with patch("audio_sass.check.synthetic") as tape:
            for layers, ticks in [(0, 2), (33, 1), (2, 0), (2, 1025)]:
                with self.assertRaisesRegex(ValueError, "1..32"):
                    check("sdpa", layers, ticks)
            tape.assert_not_called()
