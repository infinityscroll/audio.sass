"""Check installed wheel sources and RECORD before loading native modules.

An extra local preflight, not a claim that a filename alone authenticates a
build. Does not import the wheel's code and works outside the checkout.
"""

import argparse
from base64 import urlsafe_b64encode
import csv
from hashlib import sha256
from importlib import metadata, util
from io import StringIO
import json
from pathlib import Path
import sys
import zipfile

NAME = "audio_sass_ordered4"
VERSION = "0.1.0.dev1"
INFO = f"{NAME}-{VERSION}.dist-info"
PAYLOAD = "a4a4d49331d0f939de3b882cf6dfe71726ac7269346755d1570ede971f2a7229"


def check_archive(path):
    with zipfile.ZipFile(path) as z:
        record = INFO + "/RECORD"
        members = set(z.namelist())
        if len(members) != len(z.namelist()) or record not in members:
            raise ValueError("duplicate member or no RECORD")
        rows = list(csv.reader(StringIO(z.read(record).decode())))
        if len(rows) != len(members) or {row[0] for row in rows} != members:
            raise ValueError("incomplete wheel manifest")
        payload = {}
        for filename, digest, size in rows:
            if filename == record:
                if digest or size:
                    raise ValueError("invalid self record")
                continue
            raw = z.read(filename)
            expected = urlsafe_b64encode(sha256(raw).digest()).rstrip(b"=").decode()
            if digest != "sha256=" + expected or size != str(len(raw)):
                raise ValueError("wrong member hash or size")
            if filename.startswith(NAME + "/"):
                payload[filename[len(NAME) + 1 :]] = sha256(raw).hexdigest()
            elif filename not in {
                INFO + "/" + f for f in ("licenses/LICENSE", "METADATA", "WHEEL", "top_level.txt")
            }:
                raise ValueError("unexpected wheel member")
    if sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() != PAYLOAD:
        raise ValueError("different source package")
    return payload


def check_install(wheel):
    payload = check_archive(wheel)
    dist = metadata.distribution(NAME)
    base = Path(dist.locate_file(NAME)).resolve(strict=True)
    spec = util.find_spec(NAME)
    if (
        sys.prefix == sys.base_prefix
        or not base.is_relative_to(Path(sys.prefix).resolve())
        or dist.version != VERSION
        or not spec
        or Path(spec.origin).resolve() != base / "__init__.py"
    ):
        raise ValueError("need the installed companion inside the selected venv")
    found = {}
    for p in base.rglob("*"):
        if p.is_symlink():
            raise ValueError("symlink in installed package")
        if p.is_file() and p.parent.name != "__pycache__":
            found[p.relative_to(base).as_posix()] = sha256(p.read_bytes()).hexdigest()
    if found != payload:
        raise ValueError("installed sources differ from wheel")
    return dict(
        package=NAME,
        version=VERSION,
        wheel_sha256=sha256(wheel.read_bytes()).hexdigest(),
        sources=found,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wheel", type=Path)
    print(json.dumps(check_install(p.parse_args().wheel), indent=2, sort_keys=True))
