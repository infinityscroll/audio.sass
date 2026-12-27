"""Offline source-identity checks; no Flash installation or CUDA required."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from audio_sass import controls


class FlashPinTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.fa = root / "flash_attn/flash_attn_interface.py"
        self.dist = SimpleNamespace(version="2.8.4+local", files=[], locate_file=root.joinpath)
        self.enterContext(patch.object(controls, "distribution", return_value=self.dist))
        self.load = self.enterContext(patch.object(controls, "import_module"))
        self.modules = {}
        self.load.side_effect = self.modules.__getitem__
        # Small, deterministic substitutes for the four upstream files.
        pins = {}
        for package, files in controls._SOURCE_SHA256.items():
            pins[package] = {}
            for relative in files:
                path = root / relative
                path.parent.mkdir(exist_ok=True)
                data = f"# {relative}\n".encode()
                path.write_bytes(data)
                pins[package][relative] = sha256(data).hexdigest()
                self.dist.files.append(Path(relative))
        self.enterContext(patch.object(controls, "_SOURCE_SHA256", pins))
        for name, relative in (
            ("flash_attn", "flash_attn/__init__.py"),
            ("flash_attn.flash_attn_interface", "flash_attn/flash_attn_interface.py"),
            ("flashinfer.page", "flashinfer/page.py"),
            ("flashinfer.prefill", "flashinfer/prefill.py"),
        ):
            self.modules[name] = SimpleNamespace(__file__=str(root / relative))

    def test_matching_files_and_imports(self):
        controls._require("flash-attn", "2.8.4")
        self.dist.version = "0.7.8"
        controls._require("flashinfer-python", "0.7.8")
        self.assertCountEqual([c.args[0] for c in self.load.call_args_list], self.modules)

    def test_same_version_wrong_bytes_rejected_before_dispatch(self):
        for name, module in self.modules.items():
            with self.subTest(name=name):
                path = Path(module.__file__)
                original = path.read_bytes()
                path.write_bytes(original.replace(b"\n", b"\r\n"))
                with self.assertRaisesRegex(RuntimeError, "source mismatch"):
                    if name.startswith("flash_attn"):
                        self.dist.version = "2.8.4"
                        controls.FlashAttention("cpu", "auto")
                    else:
                        self.dist.version = "0.7.8"
                        controls.FlashInfer("cpu", "page16")
                path.write_bytes(original)
        self.load.assert_not_called()

    def test_missing_or_unlisted_file(self):
        self.fa.unlink()
        with self.assertRaisesRegex(RuntimeError, "cannot verify"):
            controls._require("flash-attn", "2.8.4")
        self.dist.files = None
        with self.assertRaisesRegex(RuntimeError, "does not list"):
            controls._require("flash-attn", "2.8.4")
        self.load.assert_not_called()

    def test_shadow_import(self):
        self.modules["flash_attn.flash_attn_interface"].__file__ = str(self.fa.parent / "other.py")
        with self.assertRaisesRegex(RuntimeError, "imported from"):
            controls._require("flash-attn", "2.8.4")

    def test_wrong_version(self):
        self.dist.version = "2.8.3.post2"
        with self.assertRaisesRegex(RuntimeError, "need flash-attn"):
            controls._require("flash-attn", "2.8.4")
        self.load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
