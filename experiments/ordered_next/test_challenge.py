"""Reader unit tests, NOT new GPU data. All mutations stay in memory."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from experiments.ordered_next import challenge as c

ROOT = Path(__file__).resolve().parents[2] / "results/ordered4"


def mock_next():
    old = c.read(ROOT / "prove.json")
    old.update(
        driver_sha256=c.schedule()["candidate_driver"],
        variant="next",
        audio="experimental:ordered4:next",
    )
    for block in (old, old["speech"]):
        encoder = block["encoder"]
        encoder.update(kind=old["audio"], variant="next")
        native = encoder["native"]
        native.update(
            selected="next", source_sha256=c.build.NEXT_SOURCE, image_sha256=c.build.NEXT_IMAGE
        )
        native["functions"]["value8"].update(
            words=936,
            text_sha256="d63464a727231930846b37c54c4798c20c0aae99f918075be7b41d69f57cb5e6",
        )
    return old


def mock_boundary(arm="v1"):
    base = c.read(ROOT / "pilot.json")
    return dict(
        base["candidates"][arm],
        chain_tape=base["chain_tape"],
        native=mock_next()["encoder"]["native"],
    )


class Gate(unittest.TestCase):
    def test_layout_and_identity(self):
        s = c.schedule()
        self.assertEqual(len(s["order"]), 12)
        for label in c.LABELS:
            self.assertEqual(
                sorted(order.index(label) for order in s["order"]), sorted([*range(6)] * 2)
            )
        self.assertNotIn("next", c.driver.VARIANTS)
        self.assertEqual(
            s["candidate_driver"],
            "789a47822dc0cab0cbc50c6d5263b920cf38b40ecdaded11b4504854f944d519",
        )
        with self.assertRaises(ValueError):
            c.check_proof(c.read(ROOT / "prove.json"))  # cannot relabel the old arm

    def test_numerical_gate(self):
        with self.assertRaises(ValueError):
            c.check_pilot(c.read(ROOT / "pilot.json")["candidates"]["v1"])
        gate = mock_boundary()
        c.check_pilot(gate)
        with self.assertRaises(ValueError):
            c.check_pilot(mock_boundary("v2"))
        gate["chain"]["totals"][1] = 1
        with self.assertRaises(ValueError):
            c.check_pilot(gate)

    def test_receipt_controls(self):
        proof = mock_next()
        c.check_proof(proof)
        for branch, key, replacement in [
            ("", "through_row", 2072),
            ("encoder", "captures", 2),
            ("encoder", "audio_binary_sha256", None),
            ("", "cyclic_pcm_f32le_sha256", "0" * 64),
            ("speech.candidate", "pre_eof_receipt_ms", [1] * 6),
            ("speech", "same_as_eager", False),
            ("speech.encoder", "fill_replays", 47),
            ("speech.candidate", "pre_eof_commits", 5),
            ("identity", "torch", "2.15.0+cpu"),
            ("encoder.native", "image_sha256", c.build.BASE_IMAGE),
            ("encoder.native", "selected", "v1"),
            ("encoder.native.functions.value8", "words", 448),
        ]:
            d = copy.deepcopy(proof)
            obj = d
            for field in branch.split(".") if branch else []:
                obj = obj[field]
            obj[key] = replacement
            with (
                self.subTest(branch=branch, key=key),
                self.assertRaises((ValueError, AssertionError)),
            ):
                c.check_proof(d)

    def test_blind_archive_gate(self):
        proof = mock_next()
        pilot = mock_boundary()
        plan = c.read(ROOT / "paired/plan.json")
        s = plan["setup"]
        del s[c.bench.TILE]
        s[c.NEXT] = copy.deepcopy(s[c.V1])
        s[c.NEXT]["native"] = proof["encoder"]["native"]
        plan.update(c.schedule(), exact={k: copy.deepcopy(plan["exact"]) for k in (c.V1, c.NEXT)})
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            c.dump(d / "boundary.json", pilot)
            c.dump(d / "proof.json", proof)
            c.dump(d / "plan.json", plan)
            pin = plan["fa_sha256"]
            c.validate(d, pin)
            with self.assertRaises(ValueError):
                c.validate(d, "f" * 64)
            with self.assertRaises(FileNotFoundError):
                c.summarize(d, pin)
            plan["exact"][c.NEXT]["per_tick"][147][1] = 1
            (d / "plan.json").write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                c.validate(d, pin)


if __name__ == "__main__":
    unittest.main()
