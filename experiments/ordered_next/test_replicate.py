"""CPU fixtures only; no model, CUDA tools, binaries or device measurements."""

from copy import deepcopy
from importlib import util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.ordered_next import replicate as r

RESULTS = Path(__file__).resolve().parents[2] / "results"
INSTALLED = RESULTS / "ordered4/installed"
ARCHIVE = RESULTS / "ordered_next"


class Replication(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.proof = r.file_hash(INSTALLED / "proof.json")
        self.local = dict(**r.ORIGINAL, proof=self.proof, demo=r.file_hash(INSTALLED / "demo.json"))

    def test_complete_text_table(self):
        # Stand in only for extraction and ELF parsing; test whole-table matching.
        def extract(args, *, cwd, check):
            (Path(cwd) / "audio_ops.sm_120.cubin").write_bytes(b"fixture")

        table = {"rope": b"abc", "rms": b"def"}
        expected = r.digest([(k, r.sha256(v).hexdigest()) for k, v in sorted(table.items())])
        with (
            patch.object(r.subprocess, "run", extract),
            patch.object(r, "sections", return_value=table) as parsed,
            patch.dict(r.TEXT, audio=expected),
        ):
            r.check_text(self.root / "not-loaded.so", "audio")
            for changed in (dict(table, rope=b"xyz"), dict(table, extra=b""), {"rms": b"def"}):
                parsed.return_value = changed
                with self.assertRaisesRegex(ValueError, "text drift"):
                    r.check_text(self.root / "not-loaded.so", "audio")

    def test_v1_admission(self):
        p = r.c.read(INSTALLED / "proof.json")
        d = r.c.read(INSTALLED / "demo.json")
        build = r.c.read(ARCHIVE / "build-v1.json")
        r.check_installed(p, d, r.ORIGINAL, build, self.proof)
        for field, value in [
            ("proof.checked_continuations", 479), ("proof.speech.through_row", 344),
            ("proof.speech.encoder.audio_binary_sha256", "a" * 64),
            ("proof.vox.binary_sha256", "b" * 64), ("proof.checkpoint_sha256", "0" * 64),
            ("proof.speech.candidate.pre_eof_receipt_ms", [1] * 6),
            ("demo.proof_sha256", "0" * 64), ("demo.concurrent_rejected", False),
            ("demo.same_on_reopen", False), ("demo.same_on_reuse", False),
            ("build.image_sha256", r.c.build.NEXT_IMAGE),
        ]:
            data = deepcopy(dict(proof=p, demo=d, build=build))
            branch, *keys, leaf = field.split(".")
            target = data[branch]
            for key in keys:
                target = target[key]
            target[leaf] = value
            with self.subTest(field=field), self.assertRaises((ValueError, AssertionError)):
                r.check_installed(data["proof"], data["demo"], r.ORIGINAL, data["build"], self.proof)

    def stage(self, local):
        out = self.root / "private"
        # Only stub the workspace preflight; the frozen runner and binding checks are real.
        with patch.object(r, "admission", return_value=local):
            pkg = r.prepare(self.root, out)
            with self.assertRaises(FileExistsError):
                r.prepare(self.root, out)
        spec = util.spec_from_file_location(r.__package__ + ".replica_test", pkg / "challenge.py")
        module = util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return pkg, module

    def test_cross_rejection_even_with_original_libraries(self):
        pkg, replica = self.stage(self.local)
        pin = r.c.read(ARCHIVE / "plan.json")["fa_sha256"]
        with self.assertRaisesRegex(ValueError, "wrong plan"):
            replica.validate(ARCHIVE, pin)
        # Change only the two scheduled provenance fields in a temporary test plan.
        plan = r.c.read(ARCHIVE / "plan.json")
        plan.update(replica.schedule())
        for name in ("boundary.json", "proof.json"):
            (self.root / name).write_bytes((ARCHIVE / name).read_bytes())
        r.dump(self.root / "plan.json", plan)
        replica.validate(self.root, pin)
        with self.assertRaisesRegex(ValueError, "wrong plan"):
            r.c.validate(self.root, pin)
        (pkg / "challenge.py").write_bytes(Path(r.c.__file__).read_bytes())
        with self.assertRaisesRegex(ValueError, "changed replica source"):
            r.check_bundle(pkg)

    def test_rebuilt_binary_pins_and_tampering(self):
        local = dict(self.local, decoder="1" * 64, audio="2" * 64)
        pkg, replica = self.stage(local)
        fixture = r.c.read(ARCHIVE / "proof.json")
        with self.assertRaises(ValueError):
            replica.check_proof(fixture)
        fixture["vox"]["binary_sha256"] = local["decoder"]
        for row in (fixture, fixture["speech"]):
            row["encoder"]["audio_binary_sha256"] = local["audio"]
        replica.check_proof(fixture)
        with self.assertRaises(ValueError):
            r.c.check_proof(fixture)
        fixture["through_row"] -= 4
        with self.assertRaises(ValueError):
            replica.check_proof(fixture)
        path = pkg / "binding.json"
        path.write_bytes(path.read_bytes().replace(b"1" * 64, b"3" * 64))
        with self.assertRaisesRegex(ValueError, "manifest"):
            r.check_bundle(pkg)
        with self.assertRaisesRegex(ValueError, "invalid binding"):
            r.render(dict(local, decoder='"unexpected input"'))


if __name__ == "__main__":
    unittest.main()
