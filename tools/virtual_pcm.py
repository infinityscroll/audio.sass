#!/usr/bin/env python3
"""Run the pinned real packet/session/word scorer on zero PCM and a virtual clock.

A backend emitting scripted tokens is NOT an ASR system. No time, speed, WER or
speech accuracy inferred from this code is evidence about any model or device.
"""
import argparse
from array import array
from dataclasses import asdict
import hashlib
import json
from vox.live import Session, STREAM_PAD, WORD
from audio_sass.live_metrics import ARMS, measurements, report


def run(seconds):
    n = 16000 * seconds
    packet = array("f", [0.0]) * 320
    now = 0
    expected = 0
    digest = hashlib.sha256()
    events, ticks = [], []
    annotations = [{"word": "pulse", "end_sample": i * 1280} for i in range(8, n // 1280 - 1, 100)]

    def clock():
        nonlocal now
        now += 1000
        return now

    class Script:
        @staticmethod
        def step(window, i):
            nonlocal now, expected
            if len(window) != (9000 if not i else 1680) or i != expected:
                raise AssertionError("wrong PCM window")
            now += 3_000_000
            expected += 1
            if (i - 8) // 100 >= len(annotations):
                return STREAM_PAD
            return {8: 7, 9: WORD}.get(i % 100, STREAM_PAD)

        @staticmethod
        def piece(token):
            if token != 7:
                raise AssertionError("unexpected token")
            return b" pulse"

        def close(self):
            pass

    def event(e):
        events.append(dict(received_ns=clock(), **asdict(e)))

    def tick(row):
        row["callback_ns"] = clock()
        if not row["draining"]:
            row.update(
                ready_ns=ready,
                dequeued_ns=ready + 1000,
                due_ns=row["required"] * 62500,
                packet_due_ns=ready,
            )
        ticks.append(row)

    with Session(Script(), delay_ms=480, on_text=event, on_tick=tick, clock=clock) as s:
        for stop in range(320, n + 1, 320):
            ready = stop * 62500
            now = ready + 1000
            digest.update(packet)
            s.accept_audio(packet, 16000)
            s.decode()
        eof = clock()
        final = s.finish()
        raw = dict(
            clock="paced",
            origin_ns=0,
            delay_ms=480,
            ids=s.ids,
            events=events,
            samples=n,
            final_text=final.text,
            stop_reason=final.stop_reason,
            complete=final.final,
            unconsumed=final.unconsumed_samples,
            ticks=ticks,
            eof_ns=eof,
            final_ns=clock(),
            peak_pending_samples=s.high_water,
            pcm_f32le_sha256=digest.hexdigest(),
        )
        measured = measurements(raw, annotations)
        if measured["score"]["word_errors"] or measured["score"]["timed_matches"] != len(annotations):
            raise AssertionError("scripted event/scorer mismatch")
        return measured


def check(quick=False):
    short = [run(2), run(3)]
    rows = [
        dict(
            unit=i, repeat=0, arm=arm, reset_ms=0.0, peak_allocated_bytes=0, peak_reserved_bytes=0, **r
        )
        for i, r in enumerate(short)
        for arm in ARMS
    ]
    control = report(rows, 1, draws=100)
    if control["effects"]["cuda"]["reduction"] != 0:
        raise AssertionError("identical scripted arms must not yield an improvement")
    data = short if quick else [*short, run(900)]
    if not quick and (data[-1]["live_ticks"], data[-1]["drain_ticks"]) != (11242, 17):
        raise AssertionError("15 minute PCM clock mismatch")
    return dict(
        status="PASS",
        scope="Virtual time; zero PCM, scripted tokens. Exercises pinned packet, "
        "session, completion and callback/scorer contracts only. Not speech, pacing or ASR.",
        sessions=[
            {k: r[k] for k in ("samples", "decisions", "live_ticks", "drain_ticks")} for r in data
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    print(json.dumps(check(p.parse_args().quick), indent=2))
