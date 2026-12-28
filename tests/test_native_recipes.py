"""Offline source identity checks and mocked Compute Sanitizer; no CUDA calls."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from audio_sass.build import SYMBOLS
from audio_sass.evidence import code_hash, dump, file_hash, load
from audio_sass.sanitize import CASES, TOOLS
from tools import prepare_schedule, run_sanitizer


class NativeRecipes(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_diagnostic_sources_match_release_and_leave_install_unchanged(self):
        before = code_hash()
        for variant in ("latency", "interleaved"):
            with self.subTest(variant=variant):
                out = self.root / variant
                digest = prepare_schedule.prepare(variant, out)
                self.assertEqual(digest, prepare_schedule.recorded(variant))
                self.assertNotEqual(digest, before)
                self.assertEqual(code_hash(), before)
                self.assertEqual(list(out.iterdir()), [out / "audio_sass"])
                with self.assertRaises(FileExistsError):
                    prepare_schedule.prepare(variant, out)

    def test_mismatch_blocks_commands(self):
        with patch.object(subprocess, "check_output", return_value="wrong"), self.assertRaisesRegex(
            ValueError, "source mismatch"
        ):
            prepare_schedule.prepare("latency", self.root / "trial")

    def exercise(self, cmd, *, check, stdout, stderr, timeout):
        self.assertEqual((check, stderr, timeout), (True, subprocess.STDOUT, 900))
        tool = cmd[cmd.index("--tool") + 1]
        op = cmd[cmd.index("--op") + 1]
        target = Path(cmd[-1])
        self.assertEqual(target.name, tool + ".json")
        self.assertEqual(Path(stdout.name), target.with_suffix(".log"))
        prefix = ["compute-sanitizer", "--error-exitcode", "99", "--tool", tool]
        if tool != "initcheck":
            prefix.extend(["--kernel-name", "kns=" + SYMBOLS[op]])
        self.assertEqual(
            cmd,
            prefix
            + [
                sys.executable,
                "-B",
                "-m",
                "audio_sass.sanitize",
                "--exercise",
                "--op",
                op,
                "--out",
                str(target),
            ],
        )
        summary = (
            "RACECHECK SUMMARY: 0 hazards displayed"
            if tool == "racecheck"
            else "ERROR SUMMARY: 0 errors"
        )
        print(summary, file=stdout)
        dump(target, dict(status="PASS", op=op, cases=list(CASES)))

    def test_only_initcheck_unfiltered_and_receipts_bound(self):
        for op in ("sass", "cuda", "cuda2"):
            out = self.root / op
            with self.subTest(op=op), patch.object(subprocess, "run", side_effect=self.exercise):
                run_sanitizer.launch(op, out)
                expected = {
                    tool: dict(
                        log_sha256=file_hash(out / f"{tool}.log"),
                        exercise_sha256=file_hash(out / f"{tool}.json"),
                    )
                    for tool in TOOLS
                }
                self.assertEqual(
                    load(out / "sanitizers.json"), dict(status="PASS", op=op, tools=expected)
                )

    def test_bad_log_or_incomplete_exercise_cannot_pass(self):
        for failure in ("log", "cases"):
            out = self.root / failure

            def fail(cmd, **kwargs):
                self.exercise(cmd, **kwargs)
                if failure == "log":
                    print("No kernels were profiled", file=kwargs["stdout"])
                else:
                    Path(cmd[-1]).write_text('{"status":"PASS","op":"sass","cases":[]}')

            with self.subTest(failure=failure), patch.object(subprocess, "run", side_effect=fail):
                with self.assertRaises(ValueError):
                    run_sanitizer.launch("sass", out)
                self.assertFalse((out / "sanitizers.json").exists())
