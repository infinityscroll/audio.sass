"""Fail closed on the exact standalone ring program, independent of device execution."""

import hashlib
import json
from pathlib import Path
import re

# SHA of canonical decompressed tables/sm120.json.gz in the pinned Cubit tree.
CANONICAL_TABLE = "99d1786494cd0c225a684682c8af91068625bd3b22a8c7a2579f423f4ecc2597"


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def compare_instructions(source, decoded):
    """Compare operands and resolve this kernel's named loop against emitted PCs.

    The input is handwritten; only the assembler-inserted control prefix and
    the spelling of the branch target may differ. Preserve explicit controls.
    """
    words, labels = [], {}
    for text in source.splitlines():
        line = text.split("//", 1)[0].strip()
        if not line or line.startswith("."):
            continue
        if line.endswith(":"):
            name = line[:-1]
            if name in labels:
                raise ValueError("duplicate source label")
            labels[name] = len(words) * 16
        elif line.endswith(";"):
            words.append(line)
        else:
            raise ValueError("unknown handwritten instruction")
    if set(labels) != {"pair_loop"} or not words:
        raise ValueError("wrong ring loop")
    index = 0
    for text in decoded.splitlines():
        line = text.split("//", 1)[0].strip()
        if not line or line.startswith("."):
            continue
        if line == f"L_{len(words) * 16:x}:" and index == len(words):
            continue  # Cubit adds a final label with no instruction.
        match = re.fullmatch(r"L_([0-9a-f]+): (\[B[^\]]+\]) (.+;)", line)
        if not match or int(match[1], 16) != index * 16 or index >= len(words):
            raise ValueError("missing or nonsequential scheduled PC")
        expected = words[index].replace("BRA pair_loop ;", f"BRA L_{labels['pair_loop']:x} ;")
        observed = f"{match[2]} {match[3]}" if expected.startswith("[") else match[3]
        if expected != observed:
            raise ValueError(f"decoded instruction differs from handwritten source at {index}")
        index += 1
    if index != len(words):
        raise ValueError("missing scheduled instructions")
    return index


def verify_roundtrip(directory, source, image, section, symbol):
    """Check the Cubit self-round-trip, NOT NVIDIA decoding, loading or execution."""
    folder = Path(directory)
    raw = (folder / "roundtrip.json").read_bytes()
    (result,) = json.loads(raw)
    r = result["report"]
    (kernel,) = r["kernels"]
    (frozen,) = (folder / "frozen").glob("*.sass")
    (rebuilt,) = (folder / "rebuilt").glob("*.cubin")
    scheduled = frozen.read_bytes()
    count = compare_instructions(source.read_text(), scheduled.decode())
    if not (
        result["sha256"] == _hash(image)
        and result["table_sha256"] == CANONICAL_TABLE
        and result["rebuilt_elf_byte_identical"] is True
        and rebuilt.read_bytes() == image
        and r["passed"] is True
        and r["sm"] == r["table_sm"] == 120
        and kernel["passed"] is kernel["stream_verified"] is True
        and kernel["section"] == ".text." + symbol
        and kernel["source_name"] == symbol
        and kernel["source_sha256"] == _hash(scheduled)
        and kernel["bytes"] == len(section) == count * 16
        and kernel["instructions"]
        == kernel["matched"]
        == r["instructions"]
        == r["matched"]
        == count
        and all(
            kernel[key] == 0
            for key in (
                "mismatches",
                "stream_errors",
                "parse_errors",
                "decode_errors",
                "encode_errors",
                "forbidden",
                "partial_tail_bytes",
            )
        )
    ):
        raise ValueError("unverified scheduled text or non-identical ELF rebuild")
    return dict(roundtrip_sha256=_hash(raw), scheduled_sha256=_hash(scheduled), instructions=count)
