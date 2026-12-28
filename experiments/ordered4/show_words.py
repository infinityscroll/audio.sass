"""Replay one public clip at 16 kHz, printing each update at the client boundary.

Run with the export's scripts/dist-python.sh, not an interactive interpreter:
Client.paced starts the original independent sender with multiprocessing spawn.
"""

from contextlib import closing
from pathlib import Path
import argparse


def demo(work):
    import audio_sass_ordered4 as installed
    from audio_sass.evidence import load, file_hash, required
    from bench.live_replay import Client
    from vox.assets import cases
    from vox.doctor import diagnose

    proof = load(work / "receipts/installed/proof.json")
    receipt = load(work / "receipts/demo.json")
    program = diagnose(role="development")
    required(
        proof["status"] == "PASS"
        and proof["variant"] == "v1"
        and proof["checked_continuations"] == 480
        and proof["speech"]["same_as_eager"]
        and proof["vox"]["binary_sha256"] == program["binary_sha256"]
        and receipt["status"] == "PASS"
        and receipt["proof_sha256"] == file_hash(work / "receipts/installed/proof.json"),
        "run the installed model checks first",
    )
    engine = installed.load(work / "native")
    required(engine.diagnostics()["native"] == proof["encoder"]["native"], "different image")
    _, path = next(cases("debug"))
    with closing(Client(engine, "paced", show=True)) as client:
        result = client.paced(path, packet_size=320)
    print("Final:", result["final_text"])
    print(engine.audio, "decisions:", len(result["ids"]), "stop:", result["stop_reason"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace", type=Path)
    demo(p.parse_args().workspace.resolve(strict=True))
