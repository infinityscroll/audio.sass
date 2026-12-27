"""Reconstruct target effects without promoting a pilot, PRO result or missing comparison."""

import argparse
from pathlib import Path
from . import benchmark, live
from .evidence import dump, file_hash, load, required
from .freeze import select, frozen
from .qualification import label_for, proof_hashes
from .live_metrics import ARMS


def target(effect, goal):
    interval = effect["paired_95"]["reduction"]
    return dict(
        goal=goal,
        estimate=effect["reduction"],
        paired_95=interval,
        point_reaches_goal=effect["reduction"] >= goal,
        lower_bound_reaches_goal=bool(interval and interval[0] >= goal),
        baseline=effect["fastest"],
        candidate=effect["candidate"],
        speedup=effect["speedup"],
    )


def reconstruct(root):
    gate = load(root / "eligibility.json")
    recipe = root / "frozen.json"
    lock = frozen(recipe, gate["identity"])
    required(
        gate["status"] == "PASS"
        and gate["role"] == gate["identity"]["role"]
        and lock == select(root / "development")
        and gate["labels"] == {arm: label_for(lock, arm) for arm in ARMS}
        and gate["builds"] == lock["builds"]
        and gate["recipe_sha256"] == file_hash(recipe),
        "not a locked, preflighted comparison",
    )
    required(gate["proof_sha256"] == proof_hashes(root), "changed or incomplete raw gate evidence")
    micro = benchmark.verify(root / "confirmation")
    required(
        micro["phase"] == "confirmation"
        and micro["status"] == "COMPLETE"
        and gate["confirmation_sha256"] == file_hash(root / "confirmation/summary.json")
        and lock["settings"] == micro["selected"],
        "wrong micro results",
    )
    native = lock["native_candidate"]
    main = micro["full_window_comparisons"][native]
    effects = dict(
        median_full=target(main, 0.20),
        median_all=target(micro["all_tick_comparisons"][native], 0.20),
        moonshot=target(main, 0.50),
        sass_increment=target(micro["full_window_comparisons"]["sass_vs_cuda"], 0.0),
    )
    for stage in ("short", "soak"):
        r = live.verify(root / stage)
        required(r["proof"] == gate and r["stage"] == stage, "unmatched paced study")
        effects[stage] = dict(
            ready_to_callback_p95=target(r["effects"][native], 0.10),
            acoustic_p95_control=r["effects"][native]["word_baseline"],
            acoustic_and_wer=r["effects"][native]["word_and_wer"],
            arms=r["arms"],
            units=r["units"],
            repeats=r["repeats"],
        )
    return dict(
        eligibility_sha256=file_hash(root / "eligibility.json"),
        live_summary_sha256={stage: file_hash(root / stage / "summary.json") for stage in ("short", "soak")},
        role=gate["role"],
        eligible_hardware=gate["role"] == "primary",
        fastest_development_backend=lock["fastest_development_backend"],
        frozen_native_candidate=native,
        effects=effects,
        note="PRO results are development only. Lower-bound conclusions require replication. "
        "No automatic backend promotion or publication.",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    result = reconstruct(args.root)
    dump(args.root / "target-report.json", result)
    print(result["role"], result["frozen_native_candidate"], result["effects"]["median_full"])


if __name__ == "__main__":
    main()
