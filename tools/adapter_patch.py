#!/usr/bin/env python3
"""Check/generate the isolated opt-in patch without touching the neighboring worktree."""
import argparse
import hashlib
import json
from difflib import unified_diff
from pathlib import Path
import subprocess
import tempfile

REV = "d6dbb708a17232048d2476b2d3917b0732c4cb13"
PATCH = Path(__file__).resolve().parents[1] / "integration/voxtral.patch"
CHANGES = {
    "vox/online.py": [
        (
            '        if decoder not in DECODERS or audio not in ("eager", "graph", "exact", "fused"):\n',
            """        if isinstance(audio, str) and audio.startswith("audio-sass:"):
            from audio_sass.voxtral import parse

            parse(audio)  # opt-in only; do not silently select a different backend
        elif audio not in ("eager", "graph", "exact", "fused"):
            raise ValueError("unrecognized audio or decoder backend")
        if decoder not in DECODERS:
""",
        )
    ],
    "vox/fill_graph.py": [
        (
            '    raise ValueError(f"unknown audio graph {kind}")\n',
            """    if isinstance(kind, str) and kind.startswith("audio-sass:"):
        from audio_sass.voxtral import VoxtralGraph

        return VoxtralGraph(model, kind)
    raise ValueError(f"unknown audio graph {kind}")
""",
        )
    ],
    "bench/live_isolation.py": [
        (
            "        tensors.extend((a.kv, a.work, a.slots, a.positions, a.features, *a.padding.buffers.values()))\n",
            """        if hasattr(a, "mutable_tensors"):
            tensors.extend(a.mutable_tensors())
        else:
            tensors.extend((a.kv, a.work, a.slots, a.positions, a.features, *a.padding.buffers.values()))
""",
        ),
        (
            "        first, second = map(spans, s)\n",
            '        first, second = map(spans, s)\n'
            '        doc["encoders"] = [stream.backend.audio_stats() for stream in s]\n',
        ),
    ],
    "bench/live_replay.py": [
        (
            '    ap.add_argument("--audio", choices=["eager", "graph", "exact", "fused"], default="eager")\n',
            """    ap.add_argument(
        "--audio", default="eager", help="eager, graph, exact, fused or opt-in audio-sass:BACKEND[:VARIANT]"
    )
""",
        )
    ],
}


def verify(repo, write=False):
    parts = []
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for filename, changes in CHANGES.items():
            before = subprocess.check_output(
                ["git", "-C", repo, "show", f"{REV}:{filename}"], text=True
            )
            path = root / filename
            path.parent.mkdir(exist_ok=True)
            path.write_text(before)
            after = before
            for old, new in changes:
                if after.count(old) != 1:
                    raise ValueError(f"anchor drift: {filename}")
                after = after.replace(old, new)
            compile(after, filename, "exec")
            parts.extend(
                unified_diff(
                    before.splitlines(True), after.splitlines(True), "a/" + filename, "b/" + filename
                )
            )
        # Omit the one-space marker on blank context lines (git's
        # diff.suppressBlankEmpty convention), not on changed lines.
        text = "".join("\n" if line == " \n" else line for line in parts)
        if write:
            PATCH.parent.mkdir(exist_ok=True)
            PATCH.write_text(text)
        if PATCH.read_text() != text:
            raise ValueError("unexpected patch")
        subprocess.run(["git", "apply", "--no-index", "--check", PATCH], cwd=root, check=True)
        subprocess.run(["git", "apply", "--no-index", PATCH], cwd=root, check=True)
        # Pin the code we will actually import and the unchanged decoder sources.
        names = subprocess.check_output(
            ["git", "-C", repo, "ls-tree", "-r", "--name-only", REV, "vox", "cuda"], text=True
        ).splitlines()
        names.extend(
            "bench/" + s + ".py"
            for s in (
                "live_matrix",
                "resident",
                "live_replay",
                "live_isolation",
                "check_audio_graph",
                "check_audio_ops",
                "metrics",
                "word_score",
                "evidence",
                "control_inventory",
                "compare",
            )
        )
        names.extend(
            [
                "scripts/build.sh",
                "scripts/audio-ops.sh",
                "manifests/linux.lock",
                "manifests/audio.json",
                "manifests/study.json",
                "manifests/live-study.json",
            ]
        )
        pins = {}
        for name in sorted(names):
            data = (
                (root / name).read_bytes()
                if name in CHANGES
                else subprocess.check_output(["git", "-C", repo, "show", f"{REV}:{name}"])
            )
            pins[name] = hashlib.sha256(data).hexdigest()
        lock = PATCH.parents[1] / "src/audio_sass/voxtral.lock.json"
        serialized = json.dumps(pins, indent=2, sort_keys=True) + "\n"
        if write:
            lock.write_text(serialized)
        if lock.read_text() != serialized:
            raise ValueError("pinned source digest drift")
        print("PASS: isolated git apply --check against", REV, sorted(CHANGES), len(pins), "pins")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--write", action="store_true")
    opts = parser.parse_args()
    verify(opts.repo, opts.write)
