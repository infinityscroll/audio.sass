"""CPU-only synthetic trials; no speech assets, extension, build or CUDA needed."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from audio_sass.evidence import dump, file_hash, load
from audio_sass.tape import synthetic
from experiments.ordered4 import paired as p


class Preflight(unittest.TestCase):
    def test_two_balanced_cycles_and_coverage(self):
        variant = "demo:variant $(data)"
        plan = p._design(variant)
        self.assertEqual(plan["labels"][-1], f"ordered4:{variant}:graph")
        order = plan["order"]
        for column in zip(*order):
            self.assertEqual(Counter(column), {label: 2 for label in plan["labels"]})
        pairs = Counter((a, b) for row in order for a, b in zip(row, row[1:]))
        self.assertEqual(len(pairs), 30)
        self.assertEqual(set(pairs.values()), {2})
        checks = p._receipt([[0] * 4] * 480)
        self.assertEqual(checks["output_bytes"], 251658240)
        self.assertEqual(checks["retained_kv_bytes"], 82800803840)

    def test_ring_bytes_across_different_wraps(self):
        for seen in (160, 752, 768, 1025, 2076):
            start = max(0, seen - p.PAST)
            idx = torch.arange(start, seen)
            values = (idx % 127).bfloat16()
            rings = []
            for cap in (768, 1024):
                r = torch.full((2, cap, 4), cap, dtype=torch.bfloat16)
                r[:, idx % cap, :] = values[:, None]
                rings.append(r)
            self.assertEqual(int(p._retained_errors(*rings, seen)), 0)
            # An expired slot is irrelevant; the oldest retained byte is not.
            rings[0][0, (start - 1) % 768, 0] = -1
            self.assertEqual(int(p._retained_errors(*rings, seen)), 0)
            rings[1].view(torch.uint8)[0, start % 1024, 0] ^= 1
            self.assertEqual(int(p._retained_errors(*rings, seen)), 1)
        z = torch.zeros(7, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(z, -z))
        self.assertEqual(int(p._byte_errors(z, -z)), 7)

    @torch.inference_mode()
    def test_exact_checks_every_output_kv_and_clock(self):
        tape = synthetic(torch.device("cpu"), 1, 3)

        class Replay(p.Arm):
            def __init__(self, disturb=False):
                self.cache = p.CompactCache(layers=1)
                self.x = torch.empty_like(tape.inputs[0])
                self.disturb, self.tick = disturb, 0

            def submit(self):
                (out,) = self.cache.run(self.x)
                self.tick += 1
                if self.disturb and self.tick == 2:
                    out[0, 0, 0] = float("nan")
                    self.cache.kv.view(torch.uint8)[0, 1, 2, 3, 4] ^= 1
                    self.cache.positions[0, 1] += 1
                return (out,)

        clean = p._exact(tape, Replay(), Replay())
        self.assertEqual(clean["per_tick"], [[0] * 4] * 3)
        bad = p._exact(tape, Replay(), Replay(True))
        self.assertEqual(bad["first_bad_tick"], 2)
        self.assertGreater(bad["per_tick"][1][0], 0)
        self.assertEqual(bad["per_tick"][1][1:], [1, 1, 1])


class Receipts(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Borrow only the public control setup schema and numerical screens.
        old = load(p.HERE.parents[1] / "results/tile4/paired/plan.json")
        self.host = old["identity"]
        self.lib = next(k for k in self.host["external_sha256"] if k.endswith(".so"))
        variant = next(iter(p.driver.VARIANTS))
        plan = self.plan = p._design(variant)
        self.candidate = plan["labels"][-1]
        setup = {k: old["setup"][k] for k in [*p.tile4.CONTROLS, p.TILE]}
        setup[p.TILE]["mode"] = "graph"
        self.pin = "c" * 64
        self.host["external_sha256"][self.lib] = self.pin
        plan.update(
            identity=self.host,
            fa_sha256=self.pin,
            flash_attn=p._control(self.host, self.pin),
            ordered_image_sha256="1" * 64,
            setup=setup,
            exact=p._receipt([[0] * 4] * p.TICKS),
        )
        candidate_build = dict(
            image_sha256=plan["ordered_image_sha256"],
            source_sha256=plan["ordered_source_sha256"],
            selected=variant,
            kernels=[list(k) for k in p.driver.VARIANTS[variant]],
            flags=p.driver.FLAGS,
            functions={k: dict(text_sha256="a" * 64, words=8) for k in p.driver.SYMBOLS},
        )
        for label, cap in ((p.COMPACT, 768), (self.candidate, 1024)):
            setup[label] = dict(
                mode="graph",
                captures=1,
                setup_replays=1,
                setup_ms=1.0,
                capacity=cap,
                ring_bytes=cap * 262144,
                native=None if label == p.COMPACT else candidate_build,
                work_bytes=4 * p.H * p.WIDTH * p.D if label == p.COMPACT else 393216,
                gate=deepcopy(setup[p.TILE]["gate"]),
            )
        self.rows = []
        for block, order in enumerate(plan["order"]):
            # The first two FA controls invert halfway. Fixed split resampling
            # would give a different interval from draw-by-draw reselection.
            fill = ([1, 3] if block < 6 else [3, 1]) + [4, 1.5, 4, 2]
            full = [3, 4, 1, 1.5, 4, 2]
            for slot, name in enumerate(order):
                i = plan["labels"].index(name)
                self.rows.append(
                    dict(
                        block=block,
                        order=slot,
                        arm=name,
                        terminal_rows=2076,
                        latency_ms=[fill[i]] * 149 + [full[i]] * 331,
                        reset_ms=0.4,
                        wall_with_fixture_ms=2000.0,
                        memory_bytes=dict(
                            allocated=1,
                            reserved=2,
                            peak_allocated=3,
                            peak_reserved=4,
                            device_used=5,
                        ),
                    )
                )

    def raw(self, rows):
        (self.root / "ticks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_control_checks_actual_import(self):
        file = self.root / self.lib
        file.write_bytes(b"test input, never imported")
        pin = self.host["external_sha256"][self.lib] = file_hash(file)
        dist = SimpleNamespace(files=[file], locate_file=lambda name: name)
        module = SimpleNamespace(__file__=str(file))
        with (
            patch.dict(sys.modules, {"flash_attn_2_cuda": module}),
            patch.object(p.controls, "_require"),
            patch.object(p, "distribution", return_value=dist),
        ):
            self.assertEqual(p._loaded_control(self.host, pin)["loaded_sha256"], pin)
            file.write_bytes(b"changed on disk")
            with self.assertRaisesRegex(ValueError, "loaded FlashAttention"):
                p._loaded_control(self.host, pin)
            module.__file__ = str(file.with_name("shadow"))
            with self.assertRaisesRegex(ValueError, "shadowed"):
                p._loaded_control(self.host, pin)

    def test_schedule_design_and_gates(self):
        p._check_plan(self.plan, self.pin)
        with self.assertRaisesRegex(ValueError, "external pin"):
            p._check_plan(self.plan, p.FA)
        for path, replacement in (
            (("tape_sha256",), "0" * 64),
            (("order", 1), self.plan["order"][0]),
            (("layers",), 1),
            (("driver_sha256",), "3" * 64),
            (("flash_attn", "loaded_sha256"), p.FA),
            (("identity", "external_sha256", self.lib), p.FA),
            (("setup", p.TILE, "native", "functions", "part8", "text_sha256"), "0" * 64),
            (("setup", self.candidate, "native"), None),
            (("setup", self.candidate, "native", "selected"), "different"),
            (("setup", self.candidate, "native", "kernels", 0, 1), 1),
            (("setup", self.candidate, "native", "image_sha256"), "b" * 64),
            (("setup", self.candidate, "native", "source_sha256"), "0" * 64),
            (("setup", self.candidate, "captures"), True),
            (("setup", p.tile4.CONTROLS[0], "mode"), "eager"),
            (("setup", p.COMPACT, "gate", "checkpoints", 3, "tick"), 151),
            (("setup", p.COMPACT, "gate", "checkpoints", 1, "elements"), 0),
            (("setup", p.TILE, "gate", "status"), "FAIL"),
            (("exact", "per_tick", 228, 0), 1),
            (("exact", "per_tick", 479, 1), 1),
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                obj = changed = deepcopy(self.plan)
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = replacement
                p._check_plan(changed)

    def test_incomplete_or_bad_samples(self):
        first, *rest = self.rows
        for rows in (rest, self.rows[:-1], self.rows + [first], [first, first] + rest[1:]):
            self.raw(rows)
            with self.assertRaises(ValueError):
                p._samples(self.root, self.plan)
        for change in (
            dict(terminal_rows=2075),
            dict(latency_ms=[1.0] * 479),
            dict(reset_ms=-1),
            *(dict(latency_ms=[x] + [1] * 479) for x in (float("inf"), float("nan"), 0, True)),
        ):
            self.raw([dict(first, **change)] + rest)
            with self.assertRaises(ValueError):
                p._samples(self.root, self.plan)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            p._parse('{"block":0,"block":1}')
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            p._parse("[1e999]")

    def test_offline_reconstruction_and_reselection(self):
        dump(self.root / "plan.json", self.plan)
        self.raw(self.rows)
        summary = p.summarize(self.root)
        dump(self.root / "summary.json", summary)
        manifest = self.root / "manifest.json"
        dump(manifest, p._manifest(self.root))
        metrics = p.audit(self.root, self.pin)["metrics"]
        for phase, n in (("fill", 1788), ("full", 3972), ("all", 5760)):
            m = metrics[phase]
            self.assertEqual(len(m["timings"]), 6)
            self.assertEqual(m["timings"][self.candidate]["n"], n)
            for pct in ("p50", "p95", "p99"):
                effect = m["against_fa"][pct]
                self.assertEqual((effect["units"], effect["draws"]), (12, 10000))
                self.assertEqual(m["against_compact"][pct]["reduction"], 0.5)
                self.assertLess(m["against_tile4"][pct]["reduction"], 0)
        self.assertEqual(metrics["fill"]["against_fa"]["p50"]["paired_95"]["reduction"], [-1, -1])
        self.assertEqual(metrics["full"]["against_fa"]["p50"]["fastest"], p.tile4.CONTROLS[-1])
        (self.root / "summary.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed receipt"):
            p.audit(self.root)
        manifest.write_text(json.dumps(p._manifest(self.root)))
        with (
            patch.object(p, "summarize", return_value=summary),
            self.assertRaisesRegex(ValueError, "reconstruction"),
        ):
            p.audit(self.root)
        (self.root / "failed.json").touch()
        with self.assertRaisesRegex(ValueError, "receipt set"):
            p.audit(self.root)


if __name__ == "__main__":
    unittest.main()
