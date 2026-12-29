"""CPU preparation for a separate Ordered Next replication. See replicate.md."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from audio_sass import evidence
from audio_sass.evidence import dump, file_hash, required
from experiments.ordered4 import addon, verify
from experiments.tile4.native_trace import sections
from . import challenge as c

FROZEN = "5933b2270c39de5e7e006e3d4c6f0eb01cdd43b3193d882054df7b72847e9cc7"
ORIGINAL = {
    "decoder": "c9336b32acd87ef2bd9b3f1ef6ea4a8b8aaeab304f8bf49c64d969c7308e1f08",
    "audio": "ee0eeb7c9f987695b0dad7ffa57bbd6cf3f769cb84f14143cead149393e75d93",
}
# Digest over ALL sorted (symbol name, SHA-256 of SM120 text) pairs, not a subset.
TEXT = {
    "decoder": "1452346f9f1c80dc6bed47b73a62f88f17c1aa95d54adf9324c15e7abd0be317",
    "audio": "27592f9a4c5e89938778d9ef5a2bda797dc7b7c852fefb16ffe2c7acf9613d74",
}
INIT = b"""from pathlib import Path
from experiments.ordered_next import build, replicate
replicate.check_bundle(Path(__file__).parent)
"""


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_text(lib, key):
    # Use the actual installed file; never trust a neighboring SASS listing or load the .so.
    with TemporaryDirectory() as tmp:
        subprocess.run(["cuobjdump", "--extract-elf", "all", lib], cwd=tmp, check=True)
        images = list(Path(tmp).glob("*.cubin"))
        required(len(images) == 1, "expected a single native image")
        code = sections(images[0].read_bytes())  # rejects other SMs and duplicate symbols
    table = [(name, sha256(data).hexdigest()) for name, data in sorted(code.items())]
    required(digest(table) == TEXT[key], f"{key} SM120 text drift")


def selected(vox, name, prefix, module):
    link = vox / ".build" / name
    path = link.resolve(strict=True)
    required(
        link.is_symlink()
        and link.readlink() == path
        and path.parent == link.parent
        and path.name.startswith(prefix),
        "not a selected Voxtral build",
    )
    lib = path / (module + ".cpython-312-x86_64-linux-gnu.so")
    required(lib.is_file() and not lib.is_symlink(), "missing or linked extension")
    return lib


def dependencies(vox):
    required((vox / ".revision").read_text().strip() == c.REVISION, "wrong Voxtral revision")
    lock = c.read(Path(evidence.__file__).with_name("voxtral.lock.json"))
    for name, pin in lock.items():
        required(file_hash(vox / name) == pin, "changed Voxtral source: " + name)
    decoder = selected(vox, "current", "cubin.", "_vox")
    audio = selected(vox, "audio-ops", "audioops.", "_vox_audio_ops")
    pins = dict(decoder=file_hash(decoder), audio=file_hash(audio))
    required(
        decoder.with_name("digest").read_text().strip() == f"{pins['decoder']}  {decoder}",
        "stale decoder receipt",
    )
    build = c.read(audio.with_name("build.json"))
    required(
        build["binary_sha256"] == pins["audio"]
        and build["torch"] == "2.15.0+cu132"
        and build["cuda"] == "13.2"
        and build["cxx11_abi"] == 1
        and build["source_sha256"] == lock["cuda/audio_ops.cu"],
        "stale audio receipt",
    )
    check_text(decoder, "decoder")
    check_text(audio, "audio")
    return pins


def admission(workspace):
    pins = dependencies(workspace / "vox")
    native = workspace / "native"
    build = c.driver.describe((native / "ordered.cubin").read_bytes())
    required(build == c.read(native / "build.json"), "stale Ordered4 build")
    proof = workspace / "receipts/installed/proof.json"
    demo = workspace / "receipts/demo.json"
    proof_hash = file_hash(proof)
    check_installed(c.read(proof), c.read(demo), pins, build, proof_hash)
    return dict(**pins, proof=proof_hash, demo=file_hash(demo))


def check_installed(p, d, pins, build, proof_hash):
    c.check_host(p["identity"])
    program = dict(build, selected="v1", kernels=[list(k) for k in c.driver.VARIANTS["v1"]])
    c.native(program, False)
    verify.sequence(p, 480, program)
    speech = verify.speech(p["speech"], program)  # also validates all 48 drain-inclusive steps
    required(
        p["status"] == "PASS" and p["phase"] == "complete" and p["variant"] == "v1"
        and p["quick"] is p["profile"] is p["release_qualified"] is False
        and p["audio"] == d["kind"] == "experimental:ordered4:v1"
        and p["vox"]["revision"] == c.REVISION and p["vox"]["device"] == c.PRO
        and p["checkpoint_sha256"] == c.MODEL
        and p["vox"]["model_revision"] == "8160ae27f7475eb76809dc4ac296817a05fc60e8"
        and p["cyclic_pcm_f32le_sha256"]
        == "f380978613256a9c4ad1d115e185d6936274f4babf03ba8a36538eb6a8afd6a6"
        and p["replay_sha256"] == c.PINS["replay.py"]
        and p["gate"]
        == "HF SDPA finite BF16 bits: conv tails, hidden, adapter, every retained key and value at all 32 layers"
        and p["vox"]["binary_sha256"] == pins["decoder"]
        and p["encoder"]["audio_binary_sha256"]
        == p["speech"]["encoder"]["audio_binary_sha256"] == pins["audio"],
        "wrong installed v1 proof or dependency",
    )
    for label in ("candidate", "eager"):
        times = p["speech"][label]["pre_eof_receipt_ms"]
        due = (1460, 1860, 2020, 2260, 2740, 2980)
        required(all(t >= start for t, start in zip(times, due, strict=True)), "early commit")
    required(
        d["status"] == "PASS"
        and d["proof_sha256"] == proof_hash
        and c.bench._sha(d["sha256"])
        and d["installed"] == ["1.0.0.dev6", addon.VERSION]
        and d["frontend"] == "cached"
        and d["same_on_reuse"] is d["same_on_reopen"] is d["concurrent_rejected"] is True
        and d["demo_sha256"] == file_hash(c.driver.HERE / "install_check.py")
        and d["driver_sha256"] == p["driver_sha256"] == sha256(addon.sources()["driver.py"]).hexdigest()
        and d["image_sha256"] == c.build.BASE_IMAGE and d["decisions"] == 49
        and d["ids_sha256"] == speech["ids_sha256"] == c.IDS
        and d["text_sha256"] == speech["final_text_sha256"] == c.TEXT
        and speech["pcm_f32le_sha256"] == c.PCM,
        "wrong demo or failed admission",
    )


def render(local):
    required(
        set(local) == {*ORIGINAL, "proof", "demo"} and all(map(c.bench._sha, local.values())),
        "invalid binding",
    )
    required(
        c.code_hash() == "ddcb70c5cdca828746f363f903079a15f4ec3cf5c9fd97a64c42a695fedbc66d",
        "changed operator or Voxtral source lock",
    )
    source = Path(c.__file__).read_bytes()
    required(sha256(source).hexdigest() == FROZEN, "not the reviewed runner")
    for key, old in ORIGINAL.items():
        required(source.count(old.encode()) == 1, "ambiguous dependency")
        source = source.replace(old.encode(), local[key].encode())
    # Both plan and summary differ even when both .so files happen to be identical.
    scope = b"scope=bench.SCOPE,"
    required(source.count(scope) == 2, "unexpected scope")
    label = f'scope="Local replication {digest(local)} (not historical). " + bench.SCOPE,'
    return source.replace(scope, label.encode())


def manifest(local, runner):
    return dict(
        archive_runner=FROZEN,
        archive_binaries=ORIGINAL,
        sm120_text=TEXT,
        local_sha256=local,
        replica_runner=sha256(runner).hexdigest(),
        preparer=file_hash(__file__),
    )


def check_bundle(package):
    require_real = package.resolve() == package and not (package / "binding.json").is_symlink()
    required(require_real, "linked package or manifest")
    record = c.read(package / "binding.json")
    local = record["local_sha256"]
    runner = render(local)
    required(record == manifest(local, runner), "changed manifest")
    for name, raw in (("__init__.py", INIT), ("challenge.py", runner)):
        path = package / name
        required(not path.is_symlink() and path.read_bytes() == raw, "changed replica source")


def prepare(workspace, out):
    required(workspace.is_absolute() and out.is_absolute() and out.resolve() == out, "use absolute physical paths")
    local = admission(workspace.resolve(strict=True))
    runner = render(local)
    out.mkdir(mode=0o700, exist_ok=False)
    package = out / "ordered_next_replica"
    package.mkdir()
    (package / "__init__.py").write_bytes(INIT)
    (package / "challenge.py").write_bytes(runner)
    dump(package / "binding.json", manifest(local, runner))
    check_bundle(package)
    return package


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print("Prepared only; no device run:", prepare(args.workspace, args.out) / "binding.json")
