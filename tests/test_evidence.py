from copy import deepcopy
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from audio_sass.benchmark import summarize
from audio_sass.build import legality, text_section
from audio_sass.evidence import dump, file_hash
from audio_sass.freeze import frozen
from audio_sass.layout import BACKENDS, CONTROLS, VARIANTS
from audio_sass.live import corpus, _capture_counts
from audio_sass.machine import sampled_words
from audio_sass.sanitize import check_log
from audio_sass.statistics import paired, describe, balance, _bootstrap_quantiles
from tools.simulate import simulate


class TimingTests(unittest.TestCase):
    def test_block_bootstrap_matches_literal_samples(self):
        rng = np.random.default_rng(47)
        groups = [rng.normal(size=n) for n in (4, 9, 17, 31, 41)]
        weights = rng.multinomial(5, [0.2] * 5, size=105)
        for p in (50, 95, 99):
            literal = [
                np.quantile(
                    np.concatenate([np.tile(a, n) for a, n in zip(groups, w)]),
                    p / 100,
                    method="inverted_cdf",
                )
                for w in weights
            ]
            self.assertTrue(np.array_equal(_bootstrap_quantiles(groups, weights, p), literal))
        self.assertEqual(describe([2, 1])["p50"], 1.0)
        self.assertIsNone(describe([]))

    def test_fastest_control_reselected_and_pilot_no_interval(self):
        # Opposite outliers: either resampled block may change the fastest arm.
        data = {"x": [[1], [8]], "y": [[9], [2]], "z": [[1.5], [1.5]]}
        change = paired(data, ["x", "y"], "z", draws=500)
        self.assertEqual(change["fastest"], "x")
        self.assertEqual(change["paired_95"]["reduction"], [-0.5, 0.25])
        pilot = paired({k: v[:1] for k, v in data.items()}, ["x", "y"], "z")
        self.assertIsNone(pilot["paired_95"]["reduction"])
        data["z"].pop()
        with self.assertRaises(ValueError):
            paired(data, ["x", "y"], "z")

    def test_duplicate_or_truncated_blocks_fail(self):
        label = "sdpa:bias:eager"
        setup = dict(
            backend="sdpa",
            variant="bias",
            mode="eager",
            captures=0,
            setup_replays=0,
            capacity=768,
            setup_ms=1,
            gate=dict(status="PASS", checkpoints=[dict(tick=160)]),
        )
        plan = dict(
            requested=[label],
            setup={label: setup},
            failures={},
            ticks=160,
            layers=32,
            blocks=2,
            order=balance([label], 2),
            phase="pilot",
            identity=dict(role="cpu-only"),
        )
        rows = [
            dict(block=i, order=0, arm=label, latency_ms=[1] * 160, terminal_rows=796, reset_ms=0.1)
            for i in range(2)
        ]
        result = summarize(plan, rows)
        self.assertFalse(result["release_qualified"])
        self.assertEqual(result["timings_ms"][label]["full"]["n"], 22)
        self.assertFalse(result["full_window_comparisons"])
        for bad in (rows[:1], rows[::-1], [rows[0]] * 2):
            with self.assertRaises(ValueError):
                summarize(plan, bad)
        rows[0]["latency_ms"][2] = float("nan")
        with self.assertRaises(ValueError):
            summarize(plan, rows)

    def test_locked_recipe_and_unauthorized_corpus_rejected(self):
        labels = {b: f"{b}:{VARIANTS[b][0]}:graph" for b in BACKENDS}
        spec = dict(
            schema=1,
            status="FROZEN_FOR_CONFIRMATION_NOT_RELEASE",
            settings=labels,
            builds={name: None for name in labels.values()},
            controls=list(CONTROLS),
            source="vox-debug",
            decoder="full",
            frontend="processor",
            factor=3,
            delay_ms=480,
            identity={"role": "development"},
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lock.json"
            dump(path, spec)
            with patch.dict(os.environ, AUDIO_SASS_FREEZE_SHA256=file_hash(path)):
                frozen(path, spec["identity"])
                with self.assertRaises(ValueError):
                    frozen(path, {"role": "primary"})
                path.write_text("{}")
                with self.assertRaises(ValueError):
                    frozen(path, spec["identity"])
            manifest = Path(tmp) / "replay.json"
            dump(manifest, dict(schema=1, stage="short", role="development", authorization="no"))
            with self.assertRaisesRegex(ValueError, "unauthorized"):
                corpus(manifest, "short", spec["identity"])

    def test_replay_count_and_clock_fail_closed(self):
        stats = dict(
            kind="physical",
            captures=1,
            setup_replays=1,
            setup_device_cursor_check=True,
            failed=False,
            eager_prefills=1,
            prefix_positions=156,
            replays=200,
            blocking_h2d_continuations=200,
            fill_replays=149,
            eager_fill_ticks=0,
            encoder_positions=956,
        )
        _capture_counts("sdpa", "physical", stats, 200)
        for k in ("encoder_positions", "captures", "replays", "fill_replays"):
            with self.assertRaises(ValueError):
                _capture_counts("sdpa", "physical", dict(stats, **{k: stats[k] + 1}), 200)


class MachineTests(unittest.TestCase):
    def test_source_functional_model_only(self):
        result = simulate((0, 749, 1022))
        self.assertEqual(result["status"], "PASS")

    def test_elf_and_pc_words(self):
        code = bytes(range(32))
        names = b"\x00.text.unit\x00"
        data = bytearray(256) + names + code
        data[:6] = b"\x7fELF\x02\x01"
        struct.pack_into("<H", data, 18, 190)
        struct.pack_into("<Q", data, 40, 64)
        struct.pack_into("<HHH", data, 58, 64, 3, 1)
        struct.pack_into("<IIQQQQ", data, 128, 0, 3, 0, 0, 256, len(names))
        struct.pack_into("<IIQQQQ", data, 192, 1, 1, 6, 0, 256 + len(names), 32)
        self.assertEqual(text_section(data, "unit"), code)
        with self.assertRaises(ValueError):
            text_section(data, "other")
        with self.assertRaises(ValueError):
            text_section(data[:-1], "unit")
        listing = "Function : unit\n /*0000*/ @P2 LDG.E.128 R8, [R12];\n /*0010*/ FFMA R4;"
        rows = sampled_words("unit", code, listing, [2, 3])
        self.assertEqual(rows[1]["word_le"], code[16:].hex())
        for counts in ([0, 0], [1, 0], [0, 1], [1, 2, 3]):
            with self.assertRaises(ValueError):
                sampled_words("unit", code, listing, counts)
        with self.assertRaises(ValueError):
            sampled_words("unit", code, listing.replace("unit", "alien"), [4, 7])

    def test_no_waiving_static_or_sanitizer_errors(self):
        safe = {k: dict(findings=[]) for k in ("dep", "scoreboard", "flow", "store_paths")}
        safe.update(
            schema="cubit-legality-1", kernel="audio_sass_sm120", sync_classes=True, instructions=3
        )
        safe["scoreboard"]["unresolved_edges"] = 0
        safe["dep"]["blind"] = []
        legality(safe)
        for k in ("dep", "scoreboard", "flow", "store_paths"):
            bad = deepcopy(safe)
            bad[k]["findings"] = [{"hazard": True}]
            with self.assertRaises(ValueError):
                legality(bad)
        check_log("memcheck", "ERROR SUMMARY: 0 errors")
        for text in ("ERROR SUMMARY: 2 errors", "No kernels were profiled. ERROR SUMMARY: 0 errors"):
            with self.assertRaises(ValueError):
                check_log("memcheck", text)


if __name__ == "__main__":
    unittest.main()
