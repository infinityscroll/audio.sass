"""Semantic negative checks independent of the outer checksum list."""

from copy import deepcopy
import unittest
from audio_sass.evidence import load
from experiments.tile4.verify import ROOT, ARMS, graph_checks, speech_checks
from experiments.tile4.native_trace import analyze


class TileReceipts(unittest.TestCase):
    def test_wrong_grid_and_missing_child(self):
        trace = load(ROOT / "proof/trace.json")
        image = load(ROOT / "build.json")
        graph_checks(trace, image)
        bad = deepcopy(trace)
        bad["graphs"][ARMS[0]]["nodes"].pop()
        with self.assertRaisesRegex(ValueError, "node count"):
            graph_checks(bad, image)
        bad = deepcopy(trace)
        bad["graphs"][ARMS[2]]["nodes"][0]["grid"][0] -= 1
        with self.assertRaisesRegex(ValueError, "wrong shape"):
            graph_checks(bad, image)

    def test_other_binary_not_accepted(self):
        trace = load(ROOT / "proof/trace.json")
        image = load(ROOT / "build.json")
        image["functions"]["part8"]["text_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "not the timed kernel"):
            graph_checks(trace, image)
        with self.assertRaisesRegex(ValueError, "native CUDA ELF"):
            analyze(b"not an ELF", "", ["part8"])

    def test_pre_eof_and_negative_retained(self):
        p = ROOT / "proof/voice"
        r = load(p / "tile4.json")
        ref = load(p / "eager.json")
        failure = load(p / "first-bit-check.json")
        speech_checks(r, ref, failure)
        with self.assertRaisesRegex(ValueError, "lost BF16 negative"):
            speech_checks(r, ref, dict(failure, status="PASS"))
        changed = deepcopy(r)
        next(e for e in changed["events"] if e["kind"] == "commit")["received_ns"] = r["final_ns"]
        with self.assertRaisesRegex(ValueError, "bad application receipt"):
            speech_checks(changed, ref, failure)
        with self.assertRaisesRegex(ValueError, "changed clip"):
            speech_checks(dict(r, ids=r["ids"][:-1]), ref, failure)
