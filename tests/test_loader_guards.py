"""CPU-only checks of the native load boundary and simulated parameter ABI."""

from ctypes import POINTER, c_int, cast
import os
import unittest
from unittest.mock import Mock, patch

from audio_sass import driver
from tools.simulate import CTA


class LoaderTests(unittest.TestCase):
    def attempt(self, op, version, expected_error):
        def get_version(out):
            cast(out, POINTER(c_int))[0] = version
            return 0

        drv = Mock()
        drv.cuDriverGetVersion.side_effect = get_version
        # Stop at the first load attempt; never call a real driver.
        drv.cuModuleLoadData.return_value = 200
        with (
            patch.dict(os.environ, AUDIO_SASS_BUILD="."),
            patch.object(driver, "architecture", return_value=120),
            patch.object(driver.torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(driver, "read_image", return_value=({}, "test", b"image")),
            patch.object(driver, "CDLL", return_value=drv),
            self.assertRaisesRegex(RuntimeError, expected_error),
        ):
            driver._Module(op)
        return drv

    def test_old_driver_rejected_before_sass_load(self):
        drv = self.attempt("sass", 12090, r"CUDA 13\+ driver")
        drv.cuDriverGetVersion.assert_called_once()
        drv.cuModuleLoadData.assert_not_called()

    def test_cuda_13_driver_reaches_sass_load(self):
        drv = self.attempt("sass", 13000, "cuModuleLoadData: CUDA driver result 200")
        drv.cuDriverGetVersion.assert_called_once()
        drv.cuModuleLoadData.assert_called_once()

    def test_cuda_images_skip_cubit_version_gate(self):
        for op in ("cuda", "cuda2"):
            with self.subTest(op=op):
                drv = self.attempt(op, 12090, "cuModuleLoadData: CUDA driver result 200")
                drv.cuDriverGetVersion.assert_not_called()
                drv.cuModuleLoadData.assert_called_once()


class ParameterTests(unittest.TestCase):
    def load(self, offset):
        ops = [
            ("PT", "LDC.64", ["R10", f"c[0x0][{offset:#x}]"]),
            ("PT", "EXIT", []),
        ]
        cta = CTA(0, [], ({}, ops))
        cta.run()
        return cta

    def test_invalid_parameter_offsets(self):
        for offset in (0x378, 0x384, 0x3B0):
            with self.subTest(offset=offset), self.assertRaisesRegex(AssertionError, "invalid LDC.64"):
                self.load(offset)

    def test_all_six_pointers(self):
        for index in range(6):
            with self.subTest(index=index):
                cta = self.load(0x380 + 8 * index)
                self.assertTrue((cta.addr("R10") == cta.base[index]).all())
