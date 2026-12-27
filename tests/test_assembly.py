"""Offline tests. No native tools, compilation or CUDA required."""

from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest

from audio_sass.assembly import CANONICAL_TABLE, compare_instructions, verify_roundtrip
from audio_sass.build import digest, legality


SOURCE = """.entry sample
    LDC.64 R10, c[0x0][0x3a8] ;
pair_loop:
    [B012345:R-:W-:-:S01] UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
    @P4 BRA pair_loop ;
    EXIT ;
.endentry
"""
DECODED = """.entry sample
L_0: [B------:R-:W0:Y:S04] LDC.64 R10, c[0x0][0x3a8] ;
L_10: [B012345:R-:W-:-:S01] UIADD3 URZ, UPT, UPT, URZ, URZ, URZ ;
L_20: [B------:R-:W-:-:S05] @P4 BRA L_10 ;
L_30: [B------:R-:W-:-:S05] EXIT ;
L_40:
.endentry
"""


class AssemblyAudit(unittest.TestCase):
    def test_different_operands_pc_drain_or_branch_fail(self):
        self.assertEqual(compare_instructions(SOURCE, DECODED), 4)
        for old, new in (
            ("R10", "R18"),
            ("L_20:", "L_10:"),
            ("B012345", "B01234-"),
            ("BRA L_10", "BRA L_0"),
            ("@P4", "@!P4"),
            ("0x3a8", "0x380"),
        ):
            with self.subTest(old=old), self.assertRaises(ValueError):
                compare_instructions(SOURCE, DECODED.replace(old, new))

    def test_rebuild_and_matching_scope(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        source = root / "sample.sass"
        source.write_text(SOURCE)
        (root / "frozen").mkdir()
        (root / "rebuilt").mkdir()
        image = b"synthetic image"
        section = b"x" * 64
        (root / "frozen/entry.sass").write_text(DECODED)
        second = root / "rebuilt/test.cubin"
        second.write_bytes(image)
        row = dict(
            bytes=64,
            section=".text.sample",
            source_name="sample",
            source_sha256=digest(DECODED.encode()),
            decode_errors=0,
            encode_errors=0,
            stream_errors=0,
            parse_errors=0,
            forbidden=0,
            mismatches=0,
            partial_tail_bytes=0,
            passed=True,
            stream_verified=True,
            instructions=4,
            matched=4,
        )
        report = dict(sm=120, table_sm=120, passed=True, kernels=[row], instructions=4, matched=4)
        result = dict(
            sha256=digest(image),
            table_sha256=CANONICAL_TABLE,
            rebuilt_elf_byte_identical=True,
            report=report,
        )

        def audit():
            (root / "roundtrip.json").write_text(json.dumps([result]))
            return verify_roundtrip(root, source, image, section, "sample")

        self.assertEqual(audit()["instructions"], 4)
        for item, key, value in (
            (result, "table_sha256", "wrong"),
            (report, "sm", 100),
            (row, "stream_verified", False),
            (row, "matched", 3),
            (row, "forbidden", 1),
        ):
            original = item[key]
            item[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit()
            item[key] = original
        second.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            audit()

    def test_legacy_distance_failures_are_not_waived(self):
        result = Path(__file__).resolve().parents[1] / "results/dev4/assembly"
        for name in ("ring", "interleaved"):
            before = json.loads((result / f"{name}-rejected.jsonl").read_bytes())
            self.assertEqual(
                [x["kind"] for x in before["dep"]["findings"]], ["ldc", "ldc", "barrier-arm"]
            )
            with self.assertRaisesRegex(ValueError, "dep findings"):
                legality(before)
            after = json.loads((result / f"{name}-accepted.jsonl").read_bytes())
            legality(after)
            self.assertEqual(after["instructions"], before["instructions"])
