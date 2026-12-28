"""CPU regression and negative controls for the separate Ordered4 visit."""

import csv
import io
import json
from base64 import urlsafe_b64encode
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from . import addon, bind_install, burst, counter, paced, trace, verify

ROOT = verify.ROOT


class Records(unittest.TestCase):
    def test_integrity_and_coverage(self):
        verify.integrity(ROOT)
        verify.selection(verify.read(ROOT / "pilot.json"))
        proof = verify.read(ROOT / "prove.json")
        verify.speech(proof["speech"], proof["encoder"]["native"])
        self.assertEqual(verify.PAYLOAD, bind_install.PAYLOAD)

    def test_pilot_rejections_cannot_be_erased(self):
        d = verify.read(ROOT / "pilot.json")
        for row in d["candidates"]["v2"]["boundary"]:
            row["bit_mismatches"] = 0
        with self.assertRaisesRegex(ValueError, "lost rejection"):
            verify.selection(d)

    def test_installed_speech_rejects_missing_drain_or_changed_decision(self):
        s = verify.read(ROOT / "installed/proof.json")["speech"]
        for key, bad in [
            ("drain_decisions", 16),
            ("ids_sha256", "a" * 64),
            ("pre_eof_receipt_ms", [0] * 6),
        ]:
            changed = deepcopy(s)
            changed["candidate"][key] = bad
            with self.assertRaises(ValueError):
                verify.speech(changed, s["encoder"]["native"])
        s["checked_continuations"] = 1
        with self.assertRaisesRegex(ValueError, "incomplete strict"):
            verify.speech(s, s["encoder"]["native"])

    def test_quick_pass_does_not_qualify_all_states(self):
        d = verify.read(ROOT / "quick.json")
        with self.assertRaises(ValueError):
            verify.sequence(d, 480, d["encoder"]["native"])

    def test_forged_packet_or_callback(self):
        with (ROOT / "paced/visits.jsonl").open() as f:
            r = json.loads(next(f))
        result = paced.samples(r)
        self.assertEqual(len(result["ready_to_commit"]), 48)
        self.assertEqual(len(result["scheduled_to_id"]), 191)
        for group, index, slot in [("packets", -3, 0), ("ticks", 12, 3), ("events", 0, 4)]:
            corrupted = deepcopy(r)
            corrupted[group][index][slot] = 0
            with self.assertRaises(ValueError):
                paced.samples(corrupted)
        r["packets"].pop()
        with self.assertRaises(ValueError):
            paced.samples(r)

    def test_truncated_or_relabelled_bursts(self):
        d = ROOT / "burst"
        rows = (d / "raw.jsonl").read_text().splitlines()
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "plan.json").write_bytes((d / "plan.json").read_bytes())
            for bad in (rows[:-1], rows[:3] + rows[4:5] + rows[3:4] + rows[5:]):
                (out / "raw.jsonl").write_text("\n".join(bad))
                with self.assertRaises(ValueError):
                    burst.summarize(out)

    def test_trace_rejects_missing_layer_or_wrong_kernel(self):
        symbols = verify.read(ROOT / "native/trace.json")["symbols"]
        rows = [
            dict(meta, correlationId=c, symbol=k)
            for c in (17, 21)
            for _ in range(32)
            for k, meta in symbols.items()
        ]
        self.assertEqual(trace.match(rows, "v1"), symbols)
        with self.assertRaises(ValueError):
            trace.match(rows[:-1], "v1")
        rows[1]["symbol"] = "value16"
        with self.assertRaises(ValueError):
            trace.match(rows, "v1")

    def test_cupti_negative_extra_device_work(self):
        def event(api, **kwargs):
            d = dict(
                correlation=25, begin=11, end=12, graph=9, context=3, stream=6, device=0, kind=0
            )
            d.update(kwargs)
            return SimpleNamespace(api=api, **d)

        rows = [event(1), event(3, begin=4, end=5, kind=1, graph=0, node=0, x=2048, correlation=8)]
        rows += [
            event(2, node=i + 1, kind=1 + i % 2, x=(384, 128)[i % 2], y=(128, 384)[i % 2])
            for i in range(64)
        ]
        rows += [event(2, node=i + 1) for i in range(64, 801)]
        stats, _ = counter.check(rows)
        self.assertEqual(stats["kernels"], 801)
        with self.assertRaises(ValueError):
            counter.check(rows + [event(2, node=904)])
        rows[-1].correlation = 17
        with self.assertRaises(ValueError):
            counter.check(rows)


class Binding(unittest.TestCase):
    def test_wheel_record_and_payload_are_independent_checks(self):
        # Make a test wheel from the real six sources; rewrite RECORD too in
        # one negative. No pip, package imports or CUDA required.
        def write(p, payload, wrong_hash=False):
            stream = io.StringIO()
            w = csv.writer(stream)
            record = bind_install.INFO + "/RECORD"
            with ZipFile(p, "w") as z:
                for name, b in payload.items():
                    key = bind_install.NAME + "/" + name
                    z.writestr(key, b)
                    raw = sha256(b).digest()
                    h = "sha256=" + urlsafe_b64encode(raw).rstrip(b"=").decode()
                    w.writerow([key, "bad" if wrong_hash else h, str(len(b))])
                w.writerow([record, "", ""])
                z.writestr(record, stream.getvalue())

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.whl"
            src = addon.sources()
            write(p, src)
            self.assertEqual(len(bind_install.check_archive(p)), 6)
            write(p, src, True)
            with self.assertRaisesRegex(ValueError, "member hash"):
                bind_install.check_archive(p)
            src["client.py"] += b"\n"
            write(p, src)
            with self.assertRaisesRegex(ValueError, "source package"):
                bind_install.check_archive(p)

    def test_half_bound_live_session_is_closed(self):
        from .client import OrderedLive

        stream = object()
        owner = SimpleNamespace(layout=object(), proc=object(), frontend="cached")
        closed = []
        session = SimpleNamespace(
            backend=SimpleNamespace(audio_graph=None, native=None),
            close=lambda: closed.append(True),
        )
        owner.create_streaming_session = lambda *a, **k: session
        engine = OrderedLive(owner, SimpleNamespace(_stream=stream))
        with (
            patch("torch.cuda.current_stream", return_value=stream),
            self.assertRaisesRegex(RuntimeError, "missing decoder"),
        ):
            engine.create_streaming_session()
        self.assertEqual(closed, [True])
        with (
            patch("torch.cuda.current_stream", return_value=object()),
            self.assertRaisesRegex(RuntimeError, "CUDA stream"),
        ):
            engine.create_streaming_session()
        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
