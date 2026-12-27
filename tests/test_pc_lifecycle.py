"""CPU-only orchestration tests. No CUPTI, driver, compiler or GPU required."""

import os
import unittest
from unittest.mock import MagicMock, Mock, patch

from audio_sass import machine


class ProbeLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.api = Mock(spec=["watch", "seal", "begin_range", "end_range", "close_probe"])
        for name in ("watch", "seal", "begin_range", "end_range", "close_probe"):
            getattr(self.api, name).return_value = None
        self.torch = MagicMock()
        self.arm = Mock()
        self.arm.cache.positions.tolist.return_value = [[1276, 1277, 1278, 1279]]
        self.construct = Mock(return_value=self.arm)
        self.out = MagicMock()
        self.enterContext(patch.dict(os.environ, AUDIO_SASS_BUILD="."))
        self.enterContext(
            patch.multiple(
                machine,
                torch=self.torch,
                identity=Mock(return_value={}),
                architecture=Mock(return_value=120),
                read_image=Mock(return_value=({}, "target", b"image")),
                text_section=Mock(return_value=bytes(32)),
                _bridge=Mock(return_value=self.api),
                synthetic=Mock(),
                Arm=self.construct,
                _run=Mock(
                    return_value="Function : target\n /*0000*/ LDG.E R1;\n /*0010*/ FFMA R2;"
                ),
                file_hash=Mock(),
            )
        )

    def test_normal_close_after_collection(self):
        def collect(symbol, words, counts):
            self.assertEqual((symbol, words), (b"target", 2))
            counts[:] = [3, 7]

        self.api.end_range.side_effect = collect
        result = machine.prove("sass", self.out)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual([x["samples"] for x in result["samples"]], [3, 7])
        self.assertEqual(self.arm.submit.call_count, 64)
        self.assertEqual(
            [call[0] for call in self.api.method_calls],
            ["watch", "seal", "begin_range", "end_range", "close_probe"],
        )

    def test_constructor_failure_unsubscribes_via_close(self):
        self.construct.side_effect = RuntimeError("graph construction")
        with self.assertRaisesRegex(RuntimeError, "graph construction"):
            machine.prove("sass", self.out)
        self.api.seal.assert_not_called()
        self.api.close_probe.assert_called_once_with()

    def test_native_errors_close_once(self):
        for name in ("watch", "seal", "begin_range", "end_range"):
            with self.subTest(stage=name):
                self.api.reset_mock()
                with patch.object(self.api, name, return_value=name.encode()):
                    with self.assertRaisesRegex(RuntimeError, name):
                        machine.prove("sass", self.out)
                self.api.close_probe.assert_called_once_with()

    def test_sync_failure_before_stop(self):
        self.torch.cuda.synchronize.side_effect = [None, None, RuntimeError("sync")]
        with self.assertRaisesRegex(RuntimeError, "sync"):
            machine.prove("sass", self.out)
        self.api.begin_range.assert_called_once_with()
        self.api.end_range.assert_not_called()
        self.api.close_probe.assert_called_once_with()

    def test_failed_cleanup_preserves_replay_exception(self):
        original = RuntimeError("replay")
        self.arm.submit.side_effect = original
        self.api.close_probe.return_value = b"disable failed"
        with self.assertRaises(RuntimeError) as raised:
            machine.prove("sass", self.out)
        self.assertIs(raised.exception, original)
        self.assertIn("disable failed", original.__notes__[0])
        self.api.end_range.assert_not_called()
        self.api.close_probe.assert_called_once_with()

    def test_cleanup_failure_alone_blocks_proof(self):
        self.api.close_probe.return_value = b"cleanup failed"
        with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
            machine.prove("sass", self.out)
        self.api.close_probe.assert_called_once_with()
        machine._run.assert_not_called()
