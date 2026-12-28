"""CPU-only checks on the archived development evidence. Never rewrite receipts."""

from copy import deepcopy
import unittest
from unittest.mock import patch

from audio_sass.evidence import load
from tools import verify_gpu as reader


ROOT = reader.ROOT


def substitute(name, **changes):
    """Exercise the semantic checks independently of the outer manifest hashes."""

    def read(path):
        value = load(path)
        if path == ROOT / name:
            value.update(changes)
        return value

    return patch.object(reader, "load", side_effect=read)


class GPUReaderTests(unittest.TestCase):
    def test_shipped_development_evidence(self):
        counts, pcs = reader.audit()
        self.assertEqual(
            counts,
            {"pilot": 160, "development": 115200, "confirmation": 28800, "latency/timing": 57600},
        )
        self.assertEqual(
            pcs, {"cuda": 366, "cuda2": 478, "sass": 378, "latency": 378, "interleaved": 378}
        )

    def test_index_and_payload_are_both_checked(self):
        hashes = load(ROOT / "manifest.json")["sha256"]
        hashes["thermals.csv"] = "0" * 64
        with substitute("manifest.json", sha256=hashes), self.assertRaisesRegex(
            ValueError, "index"
        ):
            reader.verify_index(ROOT)
        with patch.object(reader, "file_hash", return_value="0" * 64):
            with self.assertRaisesRegex(ValueError, "receipt changed"):
                reader.verify_index(ROOT)

    def test_no_confirmation_reselection_or_exploratory_image_substitution(self):
        lock = load(ROOT / "frozen.json")
        original = load(ROOT / "confirmation/plan.json")
        latency = load(ROOT / "native/latency/graph.json")
        setup = deepcopy(original["setup"])
        setup[lock["settings"]["sass"]]["native"] = latency["native"]
        for change in (
            dict(parent_sha256=None),
            dict(identity=latency["identity"]),
            dict(setup=setup),
            dict(requested=original["requested"][:-1]),
            dict(blocks=11),
        ):
            with self.subTest(key=next(iter(change))), self.assertRaises(ValueError):
                reader.check_plan(
                    dict(original, **change),
                    "confirmation",
                    lock["identity"],
                    reader.FROZEN,
                    480,
                    12,
                    list(lock["settings"].values()),
                    lock["builds"],
                )

    def test_pc_samples_use_both_halves_of_the_right_symbol(self):
        record = load(ROOT / "native/cuda2/machine.json")
        native = load(ROOT / "native/cuda2/initcheck.json")["native"]
        text = "".join(load(ROOT / "native/cuda/cuobjdump.json")["lines"])
        reader.check_pcs(record, text, native)
        for change in (
            dict(opcode="EXIT"),
            dict(word_le="00" * 16),
            dict(pc=1),
            dict(pc=16),
            dict(samples=0),
        ):
            with self.subTest(key=next(iter(change))), self.assertRaises(ValueError):
                bad = deepcopy(record)
                bad["samples"][0].update(change)
                reader.check_pcs(bad, text, native)
        # The second printed 64-bit half contains controls, not another instruction.
        for half in ("0x0000df00ff017b82", "0x000fe20000000800"):
            with self.subTest(half=half), self.assertRaisesRegex(ValueError, "text section"):
                reader.check_pcs(record, text.replace(half, "0xffffffffffffffff", 1), native)

    def test_unexercised_initcheck_and_erased_negative_rejected(self):
        folder = ROOT / "native/sass"
        actual = load(folder / "initcheck.json")
        with substitute("native/sass/initcheck.json", cases=actual["cases"][:-1]):
            with self.assertRaisesRegex(ValueError, "exercise"):
                reader.sanitizer(folder, "sass", "initcheck", actual["identity"], actual["native"])
        pilot = load(ROOT / "pilot/plan.json")
        builds = {k: v["native"] for k, v in pilot["setup"].items()}
        with substitute("initial/filtered-initcheck.json", status="PASS"):
            with self.assertRaisesRegex(ValueError, "negative"):
                reader.native_checks(ROOT, pilot["identity"], builds)

    def test_same_text_is_not_token_parity_or_pre_eof_delivery(self):
        exact = load(ROOT / "speech/exact.json")
        for name in ("speech/sass.json", "compact-speech.json"):
            run = load(ROOT / name)
            run["ids"][0] = run["ticks"][0]["token"] = 999
            with self.assertRaisesRegex(ValueError, "IDs"):
                reader.check_delivery(run, exact)
            run = load(ROOT / name)
            commit = next(e for e in run["events"] if e["kind"] == "commit" and e["text"].strip())
            commit["received_ns"] = run["origin_ns"] + 62500 * run["samples"]
            with self.assertRaisesRegex(ValueError, "pre-EOF"):
                reader.check_delivery(run, exact)

    def test_compact_cannot_erase_a_strict_failure(self):
        lock = load(ROOT / "frozen.json")
        vox = load(ROOT / "speech/plan.json")["vox"]
        for arm in lock["settings"]:
            with substitute(f"strict/{arm}.json", status="PASS"), self.assertRaisesRegex(
                ValueError, arm
            ):
                reader.parity(ROOT, lock, vox)
        with substitute("compact-proof.json", checked_continuations=479):
            with self.assertRaisesRegex(ValueError, "compact"):
                reader.parity(ROOT, lock, vox)


if __name__ == "__main__":
    unittest.main()
