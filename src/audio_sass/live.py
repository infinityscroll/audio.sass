"""Opt-in, gated, paced study on newly authorized independent local sessions only."""

import argparse
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import re
import time
import torch
from .evidence import dump, file_hash, load, required
from .live_metrics import ARMS, measurements, report
from .qualification import encoder_binding, label_for, preflight
from .statistics import balance

REPEATS = 4


def corpus(path, stage, proof):
    # Only invoked AFTER completing device/decoder/trace/parity gates. Nothing
    # searches for a corpus or discovers files by convention outside this list.
    m = load(path)
    required(
        m["schema"] == 1
        and m["stage"] == stage
        and m["role"] == proof["role"]
        and m["authorization"] == "new-independent-nonpersonal-nonprotected"
        and m["freeze_sha256"] == proof["recipe_sha256"],
        "unauthorized or unfrozen manifest",
    )
    units = m["units"]
    required(len(units) >= (2 if stage == "short" else 1), "too few sessions")
    names, fingerprints = set(), set()
    for row in units:
        key = row["unit"]
        n = row["samples"]
        required(
            re.fullmatch(r"u[0-9]{3,5}", key)
            and key not in names
            and row["pcm_f32le_sha256"] not in fingerprints
            and type(n) is int
            and (32000 <= n <= 60 * 16000 if stage == "short" else n == 900 * 16000),
            "duplicate, incorrect duration or non-opaque unit",
        )
        names.add(key)
        fingerprints.add(row["pcm_f32le_sha256"])
        for ext, field in ((".wav", "file_sha256"), (".words.json", "reference_sha256")):
            f = path.parent / (key + ext)
            required(
                not f.is_symlink() and f.is_file() and file_hash(f) == row[field],
                "missing or changed authorized file",
            )
    return units


def _schedule(units):
    orders = balance(ARMS, len(units) * REPEATS)
    return [
        dict(unit=u["unit"], repeat=r, order=orders[r * len(units) + j])
        for r in range(REPEATS)
        for j, u in enumerate(units)
    ]


def _client(engine):
    from bench.live_replay import Client

    class MeasuredClient(Client):
        def tick(self, row):
            row["callback_ns"] = time.monotonic_ns()  # first line at the application tick sink
            super().tick(row)
            if self.data["clock"] == "paced" and row["index"] % 750 == 0:
                self.data["memory"].append(
                    dict(
                        tick=row["index"],
                        allocated=torch.cuda.memory_allocated(),
                        reserved=torch.cuda.memory_reserved(),
                    )
                )

    return MeasuredClient(engine, "burst")


def _capture_counts(arm, label, stats, steps):
    count = 150 if arm in ("exact", "fused") else 1
    required(
        stats["kind"] == label
        and stats["captures"] == stats["setup_replays"] == count
        and stats["setup_device_cursor_check"]
        and not stats["failed"]
        and stats["eager_prefills"] == 1
        and stats["prefix_positions"] == 156
        and stats["replays"] == stats["blocking_h2d_continuations"] == steps
        and stats["fill_replays"] == min(149, steps)
        and stats["eager_fill_ticks"] == 0
        and stats["encoder_positions"] == 156 + 4 * steps,
        "clock, graph or backend changed",
    )


def check_binding(arm, setup, stats, proof):
    label = proof["labels"][arm]
    required(setup["label"] == stats["kind"] == label, "paced arm differs from freeze")
    encoder_binding(arm, label, stats, proof["builds"], proof["audio_binary_sha256"])


def audit(root):
    required(not (root / "failed.json").exists(), "failed or terminated run")
    plan = load(root / "plan.json")
    rows = [json.loads(line) for line in (root / "trials.jsonl").read_text().splitlines()]
    for arm in ARMS:
        setup = plan["setup"][arm]
        check_binding(arm, setup, setup["audio"], plan["proof"])
    schedule = _schedule(plan["units"])
    required(
        schedule == plan["schedule"] and len(rows) == len(schedule) * len(ARMS), "unpaired execution"
    )
    metadata = {u["unit"]: u for u in plan["units"]}
    for j, group in enumerate(schedule):
        unit = metadata[group["unit"]]
        for slot, arm in enumerate(group["order"]):
            r = rows[j * len(ARMS) + slot]
            required(
                (r["unit"], r["arm"], r["repeat"], r["order"])
                == (group["unit"], arm, group["repeat"], slot)
                and r["pcm_sha256"] == unit["pcm_f32le_sha256"]
                and r["samples"] == unit["samples"]
                and r["decoder_position"] == 39 + r["decisions"] - 1
                and [m["tick"] for m in r["memory"]] == list(range(0, r["decisions"], 750))
                and all(0 < m["allocated"] <= m["reserved"] < 30 * 2**30 for m in r["memory"]),
                "input identity, memory or order mismatch",
            )
            check_binding(arm, plan["setup"][arm], r["audio"], plan["proof"])
            if plan["stage"] == "soak":
                required(
                    r["samples"] == 14400000
                    and r["live_ticks"] == 11242
                    and r["decoder_position"] >= 8192,
                    "not a completed 15-minute session",
                )
            _capture_counts(arm, plan["setup"][arm]["label"], r["audio"], r["decisions"] - 1)
    summary = report(rows, REPEATS)
    summary.update(
        stage=plan["stage"],
        status="MEASURED",
        proof=plan["proof"],
        setup=plan["setup"],
        model_init_ms=plan["model_init_ms"],
        plan_sha256=file_hash(root / "plan.json"),
        trials_sha256=file_hash(root / "trials.jsonl"),
        release_qualified=False,
    )
    return summary


def verify(root):
    reconstructed = audit(root)
    required(reconstructed == load(root / "summary.json"), "changed live evidence")
    return reconstructed


@torch.inference_mode()
def run(args):
    # Unseen input files are not read until all prerequisites have passed.
    proof, lock = preflight(args.root, args.frozen)
    required(proof == load(args.root / "eligibility.json"), "changed or missing eligibility receipt")
    if args.stage == "soak":
        required(args.short is not None, "qualify short sessions before a 15-minute run")
        short = verify(args.short)
        required(short["stage"] == "short" and short["proof"] == proof, "unmatched short run")
    from vox.online import LiveTranscriber
    from vox.assets import cases
    from bench.compare import telemetry
    from bench.live_replay import tape
    from bench.resident import memory

    start = time.monotonic_ns()
    engine = LiveTranscriber(
        delay_ms=480, decoder="full", audio="exact", factor=3, frontend="processor"
    )
    init_ms = (time.monotonic_ns() - start) / 1e6
    warm = tape(200, engine.layout)
    clients, setup = {}, {}
    with ExitStack() as cleanup:
        anchor = None
        for arm in ARMS:
            before = memory()
            owner = copy.copy(engine)  # only read-only model, decoder pack and admission lock shared
            owner.audio = label_for(lock, arm)
            c = clients[arm] = _client(owner)
            cleanup.callback(c.close)
            ms = c.data["session_setup_ms"]
            r = c.burst(warm)
            _capture_counts(arm, owner.audio, r["audio"], len(r["ids"]) - 1)
            if anchor is None:
                anchor = r["ids"]
            required(r["ids"] == anchor, "warm-up differs from exact encoder")
            used = memory()
            setup[arm] = dict(
                label=owner.audio,
                session_setup_ms=ms,
                audio=r["audio"],
                device_used_bytes=used,
                extra_device_bytes=used - before,
            )
            check_binding(arm, setup[arm], r["audio"], proof)
        # A real short, public debug-paced end-to-end probe precedes any new input.
        _, debug = next(cases("debug"))
        for arm in ARMS:
            c = clients[arm]
            c.reuse("paced")
            c.data["memory"] = []
            r = c.paced(debug, packet_size=320)
            check_binding(arm, setup[arm], r["audio"], proof)
            _capture_counts(arm, setup[arm]["label"], r["audio"], len(r["ids"]) - 1)
            if arm == "exact":
                anchor = r["ids"]
            required(r["ids"] == anchor, "paced debug output differs from exact encoder")
        units = corpus(args.manifest, args.stage, proof)
        schedule = _schedule(units)
        by_id = {u["unit"]: u for u in units}
        dump(
            args.out / "plan.json",
            dict(
                proof=proof,
                stage=args.stage,
                schedule=schedule,
                units=units,
                manifest_sha256=file_hash(args.manifest),
                setup=setup,
                model_init_ms=init_ms,
                repeats=REPEATS,
            ),
        )
        with (args.out / "trials.jsonl").open("x") as log:
            for visit in schedule:
                key = visit["unit"]
                wav = args.manifest.parent / (key + ".wav")
                words = args.manifest.parent / (key + ".words.json")
                required(file_hash(words) == by_id[key]["reference_sha256"], "changed annotation")
                reference = load(words)
                for slot, arm in enumerate(visit["order"]):
                    c = clients[arm]
                    c.reuse("paced")
                    c.data["memory"] = []
                    stamp = telemetry()
                    required(stamp is not None, "missing GPU telemetry")
                    torch.cuda.reset_peak_memory_stats()
                    r = c.paced(wav, packet_size=320)
                    torch.cuda.synchronize()
                    steps = len(r["ids"]) - 1
                    native = c.session.backend.native
                    required(
                        native.position == int(native.ctrl[1].item()) == 39 + steps, "text cursor drift"
                    )
                    check_binding(arm, setup[arm], r["audio"], proof)
                    _capture_counts(arm, setup[arm]["label"], r["audio"], steps)
                    required(r["pcm_f32le_sha256"] == by_id[key]["pcm_f32le_sha256"], "PCM mismatch")
                    row = dict(
                        arm=arm,
                        unit=key,
                        repeat=visit["repeat"],
                        order=slot,
                        audio=r["audio"],
                        reset_ms=r["session_setup_ms"],
                        telemetry=stamp,
                        memory=r["memory"],
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        device_used_bytes=memory(),
                        decoder_position=native.position,
                        **measurements(r, reference),
                    )
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
                    print(key, visit["repeat"], arm, row["live_ticks"], flush=True)
    result = audit(args.out)
    dump(args.out / "summary.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--stage", choices=("short", "soak"))
    p.add_argument("--manifest", type=Path)
    p.add_argument("--short", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--authorized-new-sessions", action="store_true")
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    if a.audit:
        result = verify(a.out)
    else:
        if not (a.authorized_new_sessions and a.root and a.frozen and a.stage and a.manifest):
            p.error("requires --authorized-new-sessions, --root, --frozen, --stage and --manifest")
        a.out.mkdir(parents=True, exist_ok=False)
        try:
            result = run(a)
        except BaseException as exc:
            drops = re.search(r"dropped=(\d+)", str(exc))
            dump(
                a.out / "failed.json",
                dict(
                    status="FAIL",
                    error=f"{type(exc).__name__}: {exc}",
                    dropped_samples=int(drops[1]) if drops else None,
                ),
            )
            raise
    print(result["stage"], result["status"], result["units"], "independent sessions")


if __name__ == "__main__":
    main()
