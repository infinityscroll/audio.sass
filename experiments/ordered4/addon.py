"""Build the optional source-only companion wheel without changing dev6 or its receipts."""

import argparse
import ast
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from textwrap import indent, dedent
import zipfile

HERE = Path(__file__).resolve().parent
NAME = "audio_sass_ordered4"
VERSION = "0.1.0.dev1"


def launcher():
    # Vendor only the two measured Python ABI helpers, not an experiments.*
    # top-level package or a dependency on an adjacent Git checkout.
    text = (HERE.parent / "tile4/bench.py").read_text()
    body = ast.parse(text).body
    (checked,) = (f for f in body if isinstance(f, ast.FunctionDef) and f.name == "checked")
    (cls,) = (c for c in body if isinstance(c, ast.ClassDef) and c.name == "Module")
    (launch,) = (f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "launch")
    code = (
        "import ctypes as C\n\n\n" + ast.get_source_segment(text, checked) + "\n\n\nclass Module:\n"
    )
    code += indent(
        dedent("".join(text.splitlines(True)[launch.lineno - 1 : launch.end_lineno])), "    "
    )
    ast.parse(code)
    return code


def sources():
    driver = (HERE / "driver.py").read_text()
    if driver.count("from experiments.tile4.bench import") != 1:
        raise ValueError("check source imports")
    return {
        "__init__.py": f'from .client import OrderedLive, load\n\n__version__ = "{VERSION}"\n'.encode(),
        "_launch.py": launcher().encode(),
        "driver.py": driver.replace(
            "from experiments.tile4.bench import", "from ._launch import"
        ).encode(),
        **{f: (HERE / f).read_bytes() for f in ("ordered.cu", "replay.py", "client.py")},
    }


def build(dest):
    dest = dest.resolve()
    dest.mkdir(exist_ok=False, parents=True)
    src = sources()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pkg = root / NAME
        pkg.mkdir()
        for k, v in src.items():
            (pkg / k).write_bytes(v)
        shutil.copyfile(HERE.parents[1] / "LICENSE", root / "LICENSE")
        (root / "pyproject.toml").write_text(f"""[build-system]
requires = ["setuptools>=77", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "audio-sass-ordered4"
version = "{VERSION}"
description = "Experimental SM120 Voxtral encoder attention; requires separate pinned Voxtral checkout"
requires-python = "==3.12.*"
license = "MIT"
license-files = ["LICENSE"]
dependencies = ["audio-sass==1.0.0.dev6", "torch==2.15.0", "numpy==2.2.6"]

[tool.setuptools.package-data]
audio_sass_ordered4 = ["ordered.cu"]
""")
        subprocess.run(
            ["uv", "build", "--wheel", "--offline", "--no-build-isolation", "--out-dir", str(dest)],
            check=True,
            cwd=root,
            env=dict(os.environ, SOURCE_DATE_EPOCH="1704067200"),
        )
    (wheel,) = dest.glob("*.whl")
    with zipfile.ZipFile(wheel) as z:
        if len(z.namelist()) != len(set(z.namelist())) or z.testzip() is not None:
            raise ValueError("invalid archive")
        if {f[len(NAME) + 1 :]: z.read(f) for f in z.namelist() if f.startswith(NAME + "/")} != src:
            raise ValueError("wheel payload differs")
        if any(
            not f.startswith((NAME + "/", f"{NAME}-{VERSION}.dist-info/")) for f in z.namelist()
        ):
            raise ValueError("extra wheel member")
    print(sha256(wheel.read_bytes()).hexdigest(), wheel.name)
    return wheel


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    build(p.parse_args().out)
