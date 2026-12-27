"""Freeze development choices before confirmation; this cannot qualify an ASR release."""

import argparse
import os
from pathlib import Path
from .benchmark import verify, _config
from .evidence import dump, file_hash, load, required, identity
from .layout import BACKENDS, CONTROLS, VARIANTS
import torch


def full_sweep(plan):
    declared = {
        f"{backend}:{variant}:{mode}"
        for backend in BACKENDS
        for variant in VARIANTS[backend]
        for mode in ("graph", "eager")
    }
    return set(plan["requested"]) == declared


def select(root):
    summary = verify(root)
    plan = load(root / "plan.json")
    required(
        summary["phase"] == "development"
        and summary["selection_slice"] == "full"
        and full_sweep(plan)
        and (plan["layers"], plan["ticks"], plan["blocks"]) == (32, 480, 12)
        and plan["source"] == "vox-debug"
        and plan["parent_sha256"]
        and plan["identity"]["role"] in ("primary", "development"),
        "need full pinned development data",
    )
    settings = summary["selected"]
    required(set(settings) == set(BACKENDS), "incomplete comparison; no five-way recipe")
    builds = {name: plan["setup"][name]["native"] for name in settings.values()}

    def median(b):
        return summary["timings_ms"][settings[b]]["full"]["p50"]

    return dict(
        schema=1,
        identity=plan["identity"],
        source=plan["source"],
        settings=settings,
        native_candidate=min(("cuda", "sass"), key=median),
        fastest_development_backend=min(BACKENDS, key=median),
        builds=builds,
        fixture_sha256=plan["fixture_sha256"],
        development_sha256=file_hash(root / "summary.json"),
        rejected_trials=summary["failures"],
        controls=list(CONTROLS),
        decoder="full",
        frontend="processor",
        delay_ms=480,
        factor=3,
        decision_rule="lowest full-window p50 by backend in development only",
        status="FROZEN_FOR_CONFIRMATION_NOT_RELEASE",
    )


def frozen(path, host):
    required(
        file_hash(path) == os.getenv("AUDIO_SASS_FREEZE_SHA256"),
        "set the previously recorded AUDIO_SASS_FREEZE_SHA256; recipe changed or missing",
    )
    lock = load(path)
    required(
        lock["status"] == "FROZEN_FOR_CONFIRMATION_NOT_RELEASE"
        and lock["schema"] == 1
        and lock["source"] == "vox-debug"
        and lock["identity"] == host
        and lock["controls"] == list(CONTROLS)
        and set(lock["settings"]) == set(BACKENDS)
        and (lock["decoder"], lock["frontend"], lock["delay_ms"], lock["factor"])
        == ("full", "processor", 480, 3),
        "wrong machine, code, controls or decoder settings",
    )
    for b, name in lock["settings"].items():
        required(_config(name)[0] == b and name in lock["builds"], "wrong frozen label")
    return lock


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    lock = select(a.development)
    required(lock["identity"] == identity(torch.device("cuda")), "hardware/package changed")
    dump(a.out, lock)
    print("AUDIO_SASS_FREEZE_SHA256=" + file_hash(a.out))
    print("Record this digest outside the timing directory before confirmation or any unseen data.")


if __name__ == "__main__":
    main()
