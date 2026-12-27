"""Synthetic evidence only: no Voxtral installation, device, or audio required."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from audio_sass import benchmark, freeze, live, qualification as q, report
from audio_sass.evidence import dump, file_hash, load
from audio_sass.layout import BACKENDS, VARIANTS


META = dict(device="board", revision="rev", model_revision="model", binary_sha256="decoder")
SETTINGS = {arm: f"{arm}:{VARIANTS[arm][0]}:graph" for arm in BACKENDS}
BUILDS = {
    label: {"symbol": q.SYMBOLS[arm]} if arm in ("cuda", "sass") else None
    for arm, label in SETTINGS.items()
}
LOCK = dict(settings=SETTINGS, builds=BUILDS)
LABELS = {arm: q.label_for(LOCK, arm) for arm in live.ARMS}
PROOF = dict(builds=BUILDS, labels=LABELS, audio_binary_sha256="ops")


def stats(arm, steps=0):
    captures = 150 if arm in ("exact", "fused") else 1
    result = dict(
        kind=LABELS[arm], captures=captures, setup_replays=captures,
        setup_device_cursor_check=True, failed=False, eager_prefills=int(bool(steps)),
        prefix_positions=156 if steps else 0, replays=steps, blocking_h2d_continuations=steps,
        fill_replays=min(steps, 149), eager_fill_ticks=0, encoder_positions=156 + 4 * steps if steps else 0,
    )
    if arm != "exact":
        result["audio_binary_sha256"] = "ops"
    if arm in BACKENDS:
        result.update(backend=arm, variant=VARIANTS[arm][0], native=BUILDS[SETTINGS[arm]])
    return result


class ProofBindings(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def test_freeze_requires_every_declared_layout_and_mode(self):
        # Reconstruct both summaries from synthetic ticks with all five backends.
        labels = [f"{b}:{v}:{m}" for b in BACKENDS for v in VARIANTS[b] for m in ("graph", "eager")]
        for requested in (labels, list(SETTINGS.values())):
            setup = {}
            for label in requested:
                b, v, m = label.split(":")
                captures = int(m == "graph")
                setup[label] = dict(
                    backend=b, variant=v, mode=m, captures=captures, setup_replays=captures,
                    setup_ms=1, capacity=768, gate=dict(status="PASS", checkpoints=[dict(tick=480)]),
                    native=dict(image_sha256="a" * 64) if b in ("cuda", "sass") else None,
                )
            order = benchmark.balance(requested, 12)
            self.write("plan.json", dict(
                phase="development", layers=32, ticks=480, blocks=12, source="vox-debug",
                identity={"role": "primary"}, parent_sha256="pilot", fixture_sha256="fixture",
                setup=setup, requested=requested, failures={}, order=order,
            ))
            with (self.root / "ticks.jsonl").open("w") as out:
                for block, group in enumerate(order):
                    for slot, arm in enumerate(group):
                        ms = 1 if arm in SETTINGS.values() else 2
                        row = dict(block=block, order=slot, arm=arm, terminal_rows=2076,
                                   latency_ms=[ms] * 480, reset_ms=1)
                        print(json.dumps(row), file=out)
            summary = benchmark.audit(self.root)
            self.assertEqual(summary["selected"], SETTINGS)
            self.write("summary.json", summary)
            if requested == labels:
                self.assertEqual(freeze.select(self.root)["settings"], SETTINGS)
            else:
                with self.assertRaisesRegex(ValueError, "full pinned development"):
                    freeze.select(self.root)

    def test_paced_audit_rejects_cuda_in_sass_slot(self):
        units = [dict(unit=f"u00{i}", samples=32000, pcm_f32le_sha256=str(i)) for i in range(2)]
        schedule = live._schedule(units)
        setup = {a: dict(label=LABELS[a], audio=stats(a, 200)) for a in live.ARMS}
        plan = dict(stage="short", units=units, schedule=schedule, setup=setup, proof=PROOF, model_init_ms=1)
        rows = []
        for visit in schedule:
            for slot, arm in enumerate(visit["order"]):
                rows.append(dict(
                    unit=visit["unit"], pcm_sha256=visit["unit"][-1], arm=arm, order=slot,
                    repeat=visit["repeat"], samples=32000, decisions=35, decoder_position=73,
                    memory=[dict(tick=0, allocated=1, reserved=2)], audio=stats(arm, 34),
                ))

        def audit():
            self.write("plan.json", plan)
            (self.root / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            # No latency, transcript, or word scores needed to test the binding.
            with patch.object(live, "report", return_value={}):
                return live.audit(self.root)

        self.assertEqual(audit()["status"], "MEASURED")
        sass = [r for r in rows if r["arm"] == "sass"]
        sass[0]["audio"]["native"] = BUILDS[SETTINGS["cuda"]]
        with self.assertRaisesRegex(ValueError, "native image"):
            audit()
        setup["sass"] = setup["cuda"]
        for row in sass:
            row["audio"] = stats("cuda", 34)
        with self.assertRaisesRegex(ValueError, "paced arm"):
            audit()

    def reference(self, arm):
        enc = stats(arm, 352)
        row = dict(**META, status="PASS", variant=arm, encoder=enc,
                   checkpoint_sha256="checkpoint", checked_continuations=352)
        self.write("audio-graph.json", row)
        self.write("audio-graph-profiled.json", row)
        self.write("audio-graph-trace.json", dict(status="PASS", warnings=[]))
        return row

    def check_reference(self, arm):
        q.reference_check(self.root, arm, META, "ops", "checkpoint")

    def test_profiled_reference_must_be_same_variant(self):
        row = self.reference("exact")
        self.check_reference("exact")
        self.write("audio-graph-profiled.json", dict(row, variant="fused", encoder=stats("fused", 352)))
        with self.assertRaisesRegex(ValueError, "profiled variant"):
            self.check_reference("exact")
        self.write("audio-graph-profiled.json", row)
        self.write("audio-graph-trace.json", dict(status="PASS", warnings=["warning"]))
        with self.assertRaisesRegex(ValueError, "trace warnings"):
            self.check_reference("exact")

    def test_fused_primitive_sanitizer_must_pass_on_same_build(self):
        self.reference("fused")
        pins = load(Path(q.__file__).with_name("voxtral.lock.json"))
        for sub, n in (
            ("pilot", 32), (".", 4096), ("audio-ops-synccheck", 8),
            ("audio-ops-memcheck", 8), ("audio-ops-racecheck", 8),
        ):
            self.write(f"{sub}/audio-ops.json", dict(
                status="PASS", revision="rev", build=dict(binary_sha256="ops", device="board"),
                verifier_sha256=pins["bench/check_audio_ops.py"], checked=n, trials=n, graph_replays=n,
            ))
            if n == 8:
                text = "ERROR SUMMARY: 0 errors"
                if "race" in sub:
                    text = "RACECHECK SUMMARY: 0 hazards displayed"
                (self.root / sub / "tool.log").write_text(text)
        self.check_reference("fused")
        path = "audio-ops-synccheck/audio-ops.json"
        good = load(self.root / path)
        for bad in (
            dict(good, status="FAIL"), dict(good, verifier_sha256="other"),
            dict(good, build=dict(good["build"], binary_sha256="other")),
        ):
            self.write(path, bad)
            with self.assertRaisesRegex(ValueError, "fused primitive"):
                self.check_reference("fused")

    def test_both_pre_feed_encoders_and_isolation_driver(self):
        pins = load(Path(q.__file__).with_name("voxtral.lock.json"))
        row = dict(
            **META, status="PASS", audio="fused", decoder="full", frontend="processor", delay_ms=480,
            driver_sha256=pins["bench/live_isolation.py"], encoders=[stats("fused"), stats("fused")],
            repeats=[dict(left=l, right=r) for l, r in [(0, 1), (1, 0), (2, 3), (4, 0), (0, 1)]],
        )

        def check(receipt):
            self.write("isolation.json", receipt)
            q.session_evidence(self.root, "fused", LOCK, META, "ops", "checkpoint")

        check(row)
        for bad in (dict(row, driver_sha256="other"), dict(row, binary_sha256="other"),
                    dict(row, encoders=[stats("fused")])):
            with self.assertRaises(ValueError):
                check(bad)
        for index in range(2):
            bad = deepcopy(row)
            bad["encoders"][index]["audio_binary_sha256"] = "other"
            with self.assertRaisesRegex(ValueError, "changed audio ops"):
                check(bad)
        for arm in live.ARMS:
            q.encoder_binding(arm, LABELS[arm], stats(arm), BUILDS, "ops")
        with self.assertRaisesRegex(ValueError, "native image"):
            q.encoder_binding("sass", LABELS["sass"], dict(stats("sass"), native=None), BUILDS, "ops")

    def test_all_three_probes_even_if_unselected(self):
        pilot = {
            f"{prefix}:{mode}": dict(native=dict(symbol=q.SYMBOLS[op]))
            for op, prefix in q.NATIVE_VARIANTS.items() for mode in ("graph", "eager")
        }
        dev = deepcopy(pilot)
        with patch.object(q, "machine_check") as machine:
            q.check_native_probes(self.root, META, pilot, dev)
            self.assertEqual([c.args[1] for c in machine.call_args_list], ["cuda", "cuda2", "sass"])
            dev["cuda:unroll2:eager"]["native"]["symbol"] = q.SYMBOLS["cuda"]
            with self.assertRaisesRegex(ValueError, "native build changed"):
                q.check_native_probes(self.root, META, pilot, dev)

    def test_report_rechecks_raw_nonwinner_proof(self):
        for name in q.proof_files():
            self.write(name, "fixture")
        dump(self.root / "frozen.json", LOCK)
        gate = dict(
            **PROOF, role="primary", identity=dict(role="primary"), status="PASS",
            recipe_sha256=file_hash(self.root / "frozen.json"), proof_sha256=q.proof_hashes(self.root),
        )
        dump(self.root / "eligibility.json", gate)
        key = "native/cuda2/machine/observed.cubin"
        self.assertIn(key, gate["proof_sha256"])
        with (
            patch.object(report, "frozen", return_value=LOCK),
            patch.object(report, "select", return_value=LOCK),
            patch.object(report.benchmark, "verify", side_effect=RuntimeError("reached confirmation")),
        ):
            with self.assertRaisesRegex(RuntimeError, "reached confirmation"):
                report.reconstruct(self.root)
            self.write(key, "different")
            with self.assertRaisesRegex(ValueError, "raw gate evidence"):
                report.reconstruct(self.root)
            (self.root / key).unlink()
            with self.assertRaisesRegex(ValueError, "missing or empty"):
                report.reconstruct(self.root)
