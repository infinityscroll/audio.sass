"""Offline paced-replay measurements. The text of a recording need not be logged."""

from hashlib import sha256
import json
import numpy as np
from .evidence import required
from .layout import BACKENDS, CONTROLS
from .statistics import describe, paired

ARMS = ("exact", "fused", *BACKENDS)


def _digest(x):
    return sha256(json.dumps(x, separators=(",", ":")).encode()).hexdigest()


def measurements(run, reference):
    from bench.word_score import score
    from vox.live import Layout

    layout = Layout(480)
    n = run["samples"]
    required(
        run["clock"] == "paced"
        and run["delay_ms"] == 480
        and run["complete"]
        and not run["unconsumed"]
        and run["stop_reason"] in ("eos", "audio-cap"),
        "incomplete or unpaced session",
    )
    ticks, origin = run["ticks"], run["origin_ns"]
    required(len(run["ids"]) == len(ticks) and len(ticks) <= layout.decisions(n), "wrong tick count")
    for i, t in enumerate(ticks):
        end = layout.bounds(i)[1]
        required(
            t["index"] == i
            and t["required"] == end
            and t["position"] == 38 + i
            and t["samples"] == min(end, n)
            and t["draining"] == (end > n)
            and t["token"] == run["ids"][i]
            and t["begin_ns"] <= t["id_ns"] <= t["delivered_ns"] <= t["callback_ns"],
            "cursor, window or callback order changed",
        )
        if not t["draining"]:
            required(
                origin + end * 62500
                == t["due_ns"]
                <= t["packet_due_ns"]
                <= t["ready_ns"]
                <= t["dequeued_ns"]
                <= t["begin_ns"],
                "inconsistent PCM timestamps",
            )
    steady = [t for t in ticks if t["index"] and not t["draining"]]
    required(len(steady) == max(0, (n - 1480) // 1280 - 6) > 0, "missing live continuations")
    by_id = {t["index"]: t for t in steady}
    visible = [
        (e["received_ns"] - by_id[e["index"]]["ready_ns"]) / 1e6
        for e in run["events"]
        if e["kind"] in ("partial", "commit")
        and e["text"].strip()
        and not e["draining"]
        and e["index"] in by_id
    ]
    acoustic = score(reference, run["events"], origin, run["final_text"], n)
    required(
        acoustic["complete"] and not acoustic["early_receipts"] and acoustic["timed_matches"] > 0,
        "missing committed endpoints, early receipts, or no acoustic alignment",
    )
    ready = [(t["callback_ns"] - t["ready_ns"]) / 1e6 for t in steady]
    scheduled = [(t["callback_ns"] - t["due_ns"]) / 1e6 for t in steady]
    return dict(
        pcm_sha256=run["pcm_f32le_sha256"],
        samples=n,
        ids_sha256=_digest(run["ids"]),
        final_text_sha256=_digest(run["final_text"]),
        stop=run["stop_reason"],
        decisions=len(ticks),
        live_ticks=len(steady),
        drain_ticks=sum(t["draining"] for t in ticks),
        ready_to_callback_ms=ready,
        scheduled_to_callback_ms=scheduled,
        ready_to_visible_text_ms=visible,
        service_ms=[(t["callback_ns"] - t["begin_ns"]) / 1e6 for t in steady],
        misses_ready_80ms=sum(x > 80 for x in ready),
        misses_scheduled_80ms=sum(x > 80 for x in scheduled),
        # Client.paced raises on gaps, dropped packets or a count mismatch.
        # Never synthesize a zero for a raised/abandoned trial.
        dropped_samples=0,
        peak_pending_samples=run["peak_pending_samples"],
        prefix_service_ms=(ticks[0]["callback_ns"] - ticks[0]["begin_ns"]) / 1e6,
        drain_ms=(run["final_ns"] - run["eof_ns"]) / 1e6,
        finalization_ms=(run["final_ns"] - origin - n * 62500) / 1e6,
        score=acoustic,
    )


def _groups(rows, repeats):
    index = {}
    for r in rows:
        key = (r["unit"], r["repeat"], r["arm"])
        required(
            key not in index and r["arm"] in ARMS and 0 <= r["repeat"] < repeats,
            "duplicate or unknown paced trial",
        )
        index[key] = r
    units = sorted({r["unit"] for r in rows})
    required(bool(units) and len(index) == len(units) * len(ARMS) * repeats, "missing paced trial")
    group = {a: {u: [index[u, j, a] for j in range(repeats)] for u in units} for a in ARMS}
    for u in units:
        base = group["exact"][u][0]
        for a in ARMS:
            for r in group[a][u]:
                required(
                    all(
                        r[k] == base[k]
                        for k in (
                            "pcm_sha256",
                            "samples",
                            "live_ticks",
                            "stop",
                            "ids_sha256",
                            "final_text_sha256",
                            "decisions",
                        )
                    ),
                    "recording, decoded IDs or output differs from exact",
                )
                s = r["score"]
                required(
                    s["complete"]
                    and s["reference_key"] == base["score"]["reference_key"]
                    and not s["early_receipts"]
                    and s["edits"] == base["score"]["edits"]
                    and not r["dropped_samples"]
                    and len(r["ready_to_callback_ms"]) == r["live_ticks"]
                    and s["reference_coverage"] >= 0.80,
                    "WER, receipt, coverage or drop gate failed",
                )
    return units, group


def report(rows, repeats, *, draws=10000):
    from bench.word_score import paired as paired_words

    units, grouped = _groups(rows, repeats)
    ready = {}
    scores = {}
    by_arm = {}
    for arm, recordings in grouped.items():
        trials = [r for visits in recordings.values() for r in visits]
        by_arm[arm] = detail = {}
        scores[arm] = {u: [r["score"] for r in visits] for u, visits in recordings.items()}
        for metric in (
            "ready_to_callback_ms",
            "scheduled_to_callback_ms",
            "service_ms",
            "ready_to_visible_text_ms",
        ):
            samples = [
                np.median([r[metric] for r in visits], axis=0).tolist()
                for visits in recordings.values()
            ]
            detail[metric] = describe([x for group in samples for x in group])
            if metric == "ready_to_callback_ms":
                ready[arm] = samples
        for metric in (
            "samples",
            "decisions",
            "live_ticks",
            "drain_ticks",
            "misses_ready_80ms",
            "misses_scheduled_80ms",
            "dropped_samples",
        ):
            detail[metric + "_all_passes"] = sum(r[metric] for r in trials)
        for metric in ("prefix_service_ms", "drain_ms", "finalization_ms", "reset_ms"):
            detail[metric] = describe([r[metric] for r in trials])
        detail["max_allocated_bytes"] = max(r["peak_allocated_bytes"] for r in trials)
        detail["max_reserved_bytes"] = max(r["peak_reserved_bytes"] for r in trials)
        first = [visits[0]["score"] for visits in recordings.values()]
        for key in (
            "reference_words",
            "word_errors",
            "substitutions",
            "insertions",
            "deletions",
            "timed_matches",
            "missing_endpoints",
        ):
            detail[key] = sum(s[key] for s in first)
        detail["wer"] = detail["word_errors"] / detail["reference_words"]
        detail["reference_coverage"] = detail["timed_matches"] / detail["reference_words"]
        latencies = []
        for visits in scores[arm].values():
            for matched in zip(*(s["pairs"] for s in visits), strict=True):
                required(len({p["reference_index"] for p in matched}) == 1, "word alignment drift")
                latencies.append(float(np.median([p["latency_ms"] for p in matched])))
        detail["committed_word_ms"] = describe(latencies)
    best_word = min(CONTROLS, key=lambda a: by_arm[a]["committed_word_ms"]["p95"])
    effects = {}
    for candidate in ("cuda", "sass"):
        effect = paired(ready, CONTROLS, candidate, 95, draws=draws)
        effect["word_baseline"] = best_word
        effect["word_and_wer"] = (
            paired_words(scores[best_word], scores[candidate], repeats=repeats, draws=draws)
            if len(units) > 1
            else None
        )
        effects[candidate] = effect
    effects["sass_vs_cuda"] = paired(ready, ["cuda"], "sass", 95, draws=draws)
    return dict(
        units=len(units),
        repeats=repeats,
        arms=by_arm,
        effects=effects,
        scope="Per-tick or matched-word median across visits, then pooled nearest ranks. "
        "Paired recording bootstrap; no interval for a lone recording. "
        "Word interval conditional on fastest observed word control.",
    )
