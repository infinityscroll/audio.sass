"""Exercise only installed code, not imports from the repository."""

import argparse
from contextlib import closing
from pathlib import Path
import sys
from time import perf_counter


def run(args):
    started = perf_counter()
    import torch
    import audio_sass
    import audio_sass_ordered4 as client
    from audio_sass_ordered4 import driver, replay
    from audio_sass.evidence import required, file_hash, dump, load, pinned_vox
    from vox import assets
    from vox.runtime import pcm
    from bench.live_replay import Client

    for package in (client, audio_sass, driver, replay):
        required(Path(package.__file__).is_relative_to(Path(sys.prefix)), "not a venv installation")
    pinned_vox()
    proof = load(args.proof)
    required(
        proof["status"] == "PASS"
        and proof["checked_continuations"] == 480
        and proof["driver_sha256"] == file_hash(driver.__file__)
        and proof["replay_sha256"] == file_hash(replay.__file__),
        "wrong installed probe",
    )
    engine = client.load(args.build)
    state = engine.diagnostics()
    required(state["native"] == proof["encoder"]["native"], "different kernels")
    loaded = perf_counter()
    samples = pcm(next(assets.cases("debug"))[1])
    with closing(Client(engine, "burst")) as c:
        a = c.burst(samples)
        torch.cuda.synchronize()
        first = perf_counter()
        required(
            a["audio"]["kind"] == engine.audio and a["audio"]["replays"] == 48, "eager fallback"
        )
        try:
            other = engine.create_streaming_session()
        except RuntimeError as exc:
            required(
                str(exc) == "stream capacity in use; close the previous session",
                "not admission rejection",
            )
        else:
            other.close()
            raise AssertionError("concurrent workspace reuse")
        c.reuse("burst")
        replay._compare(a, c.burst(samples))
    with closing(Client(engine, "burst")) as c:
        b = c.burst(samples)
        replay._compare(a, b)
    required(
        "experiments" not in sys.modules and engine.diagnostics()["replays"] == 48,
        "unexpected import or missing clock",
    )
    import hashlib, json

    ids = hashlib.sha256(json.dumps(b["ids"], separators=(",", ":")).encode()).hexdigest()
    text = hashlib.sha256(b["final_text"].encode()).hexdigest()
    required(
        ids == proof["speech"]["eager"]["ids_sha256"]
        and text == proof["speech"]["eager"]["final_text_sha256"],
        "changed decode",
    )
    dump(
        args.out,
        dict(
            status="PASS",
            scope="Fresh process, installed wheels, imports through first public debug burst; not a cold machine or download time.",
            seconds_imports_to_first=first - started,
            seconds_to_resident=loaded - started,
            sha256=file_hash(args.wheel),
            demo_sha256=file_hash(__file__),
            image_sha256=state["native"]["image_sha256"],
            driver_sha256=file_hash(driver.__file__),
            installed=[audio_sass.__version__, client.__version__],
            kind=engine.audio,
            frontend=engine.frontend,
            same_on_reuse=True,
            same_on_reopen=True,
            concurrent_rejected=True,
            decisions=len(b["ids"]),
            ids_sha256=ids,
            text_sha256=text,
            proof_sha256=file_hash(args.proof),
            device_peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )
    print("PASS", engine.audio, len(b["ids"]), "decisions, same after reset and reopen")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "proof", "wheel", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
