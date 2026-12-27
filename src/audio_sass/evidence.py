"""Minimal provenance and file helpers. Never collect hostnames, paths or GPU IDs."""

from hashlib import sha256, file_digest
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import torch

PRIMARY = "NVIDIA GeForce RTX 5090"
PRO = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
REVISION = "d6dbb708a17232048d2476b2d3917b0732c4cb13"


def required(condition, reason):
    if not condition:
        raise ValueError(reason)


def dump(path, value):
    raw = json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n"
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(raw)


def load(path):
    def reject(s):
        raise ValueError(f"invalid numeric literal {s}")

    return json.loads(Path(path).read_text(), parse_constant=reject)


def file_hash(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def pinned_vox():
    from vox.assets import ROOT, revision

    required(revision() == REVISION, "wrong Voxtral revision")
    for name, value in load(Path(__file__).with_name("voxtral.lock.json")).items():
        required(file_hash(ROOT / name) == value, "changed pinned source: " + name)


def code_hash():
    base = Path(__file__).resolve().parent
    records = [
        (p.relative_to(base).as_posix(), file_hash(p))
        for p in sorted(base.rglob("*"))
        if p.suffix in (".py", ".cu", ".cpp", ".sass", ".json")
    ]
    return sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()


def identity(device):
    cpu = device.type == "cpu"
    if not cpu:
        required(
            platform.system() == "Linux"
            and torch.cuda.is_available()
            and not torch.version.hip
            and torch.cuda.device_count() == 1,
            "benchmarks require one visible Linux NVIDIA GPU",
        )
        name = torch.cuda.get_device_name()
        cc = list(torch.cuda.get_device_capability())
        if (name in (PRIMARY, PRO)) and cc != [12, 0]:
            raise RuntimeError("unexpected SM capability")
        role = "primary" if name == PRIMARY else "development" if name == PRO else "other-gpu"
    else:
        name, role, cc = f"{platform.system()} {platform.machine()} CPU", "cpu-only", None
    packages, controls = {}, {}
    for package in ("transformers", "flash-attn", "flashinfer-python", "numpy"):
        try:
            dist = metadata.distribution(package)
            packages[package] = dist.version
            if package in ("flash-attn", "flashinfer-python"):
                for path in dist.files or ():
                    if str(path) in (
                        "flash_attn/flash_attn_interface.py",
                        "flashinfer/prefill.py",
                        "flashinfer/page.py",
                    ) or path.name.startswith("flash_attn_2_cuda."):
                        controls[path.name] = file_hash(dist.locate_file(path))
        except metadata.PackageNotFoundError:
            packages[package] = None
    driver = (
        None
        if cpu
        else subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True, timeout=10
        ).strip()
    )
    return dict(
        role=role,
        device=name,
        capability=cc,
        torch=str(torch.__version__),
        driver=driver,
        python=platform.python_version(),
        cuda=torch.version.cuda,
        packages=packages,
        external_sha256=controls,
        code_sha256=code_hash(),
    )
