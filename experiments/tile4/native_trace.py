"""Map an unmodified Nsight SQLite export to symbols, then check NVIDIA disassembly.

Needs only Python 3.11+ and the CUDA toolkit, not torch or a running GPU. Do not
feed arbitrary object files. This reader is deliberately specific to this test.
"""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import re
import sqlite3
import struct
import subprocess

FA = "2e626fc7e74ca02d09a406f6a335dc376049eae713b02d67398559a14e1191a9"
ARMS = ("flash_attn:auto:graph", "tile4:warp4:graph", "tile4:warp8:graph")


def check(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sections(raw):
    """Locate uncompressed CUDA code sections; never disassemble host .text as SASS."""
    result = {}
    for match in re.finditer(b"\x7fELF\x02\x01", raw):
        x = memoryview(raw)[match.start() :]
        if struct.unpack_from("<H", x, 18)[0] != 190:  # EM_CUDA
            continue
        sh, flags = struct.unpack_from("<QI", x, 40)
        size, n, idx = struct.unpack_from("<HHH", x, 58)
        check(size == 64 and idx < n and (flags >> 8) & 255 == 120, "not the expected SM120 image")

        def section(i):
            return struct.unpack_from("<IIQQQQ", x, sh + i * size)

        _, _, _, _, off, l = section(idx)
        names = bytes(x[off : off + l])
        for i in range(n):
            no, _, sf, _, p, l = section(i)
            name = names[no : names.index(b"\0", no)].decode()
            if name.startswith(".text.") and sf & 4:
                name = name[6:]
                check(
                    name not in result and l and l % 16 == 0 and p + l <= len(x), "ambiguous text"
                )
                result[name] = bytes(x[p : p + l])
    check(result, "expected native CUDA ELF")
    return result


def analyze(raw, listing, symbols):
    bodies = re.split(r"(?m)^\s*Function\s*:\s*(\S+)\s*$", listing)
    sections_by_name = sections(raw)
    result = {}
    for name in symbols:
        matches = [body for k, body in zip(bodies[1::2], bodies[2::2]) if k == name]
        check(len(matches) == 1 and name in sections_by_name, "observed kernel absent or ambiguous")
        data = bytearray()
        counts = Counter()
        for offset, asm, lo, hi in re.findall(
            r"/\*([0-9a-fA-F]+)\*/\s*([^\n]+?)\s*/\* 0x([0-9a-fA-F]{16}) \*/\s*/\* 0x([0-9a-fA-F]{16}) \*/",
            matches[0],
        ):
            check(int(offset, 16) == len(data), "nonconsecutive PC")
            data.extend(struct.pack("<QQ", int(lo, 16), int(hi, 16)))
            tokens = asm.split()
            counts[tokens[int(tokens[0].startswith("@"))]] += 1
        check(
            bytes(data) == sections_by_name[name], "NVIDIA listing does not match ELF instructions"
        )
        result[name] = dict(
            words=len(data) // 16, text_sha256=sha256(data).hexdigest(), static_opcodes=dict(counts)
        )
    return result


def trace(db):
    """Use CPU ranges only to locate launches. GPU child records may end later."""
    db.row_factory = sqlite3.Row
    marks = list(
        db.execute(
            "select start,end,globalTid,text from NVTX_EVENTS where text is not null order by start"
        )
    )
    check(tuple(r["text"] for r in marks) == ARMS, "unexpected ranges")
    launches = list(
        db.execute(
            "select a.* from CUPTI_ACTIVITY_KIND_RUNTIME a join StringIds s on s.id=a.nameId "
            "where s.value like 'cudaGraphLaunch%' order by a.start"
        )
    )
    check(len(launches) == 6, "wrong replay count")
    kernels = list(
        db.execute(
            "select k.*,s.value short,m.value mangled from CUPTI_ACTIVITY_KIND_KERNEL k "
            "join StringIds s on s.id=k.shortName join StringIds m on m.id=k.mangledName order by k.start"
        )
    )
    check(
        len(kernels) == 34
        and len({(r["globalPid"], r["contextId"], r["deviceId"]) for r in kernels}) == 1,
        "unexpected scope",
    )
    records = {}
    all_ids = set()
    consumed = 0
    for k, mark in enumerate(marks):
        graphs = set()
        streams = set()
        expected = None
        for launch in launches[2 * k : 2 * k + 2]:
            check(
                launch["globalTid"] == mark["globalTid"]
                and mark["start"] <= launch["start"] < launch["end"] <= mark["end"]
                and launch["returnValue"] == 0,
                "wrong host attribution",
            )
            corr = launch["correlationId"]
            check(corr not in all_ids, "correlation reused")
            all_ids.add(corr)
            children = [
                c
                for c in kernels
                if c["correlationId"] == corr
                and c["globalPid"] == (launch["globalTid"] & ~0xFFFFFF)
            ]
            children.sort(key=lambda c: c["graphNodeId"])
            check(
                len(children) == (11 if not k else 3)
                and len({c["graphNodeId"] for c in children}) == len(children),
                "bad graph",
            )
            consumed += len(children)
            graphs.update(c["graphId"] for c in children)
            streams.update(c["streamId"] for c in children)
            nodes = []
            for c in children:
                name = c["short"]
                kernel = dict(
                    name=name,
                    grid=[c["gridX"], c["gridY"], c["gridZ"]],
                    block=[c["blockX"], c["blockY"], c["blockZ"]],
                    registers=c["registersPerThread"],
                    static_shared=c["staticSharedMemory"],
                    dynamic_shared=c["dynamicSharedMemory"],
                )
                if "elementwise" not in name:
                    kernel["symbol"] = c["mangled"]
                nodes.append(kernel)
            signature = ([c["graphNodeId"] for c in children], nodes)
            check(expected is None or expected == signature, "graph children changed")
            expected = signature
        check(len(graphs) == len(streams) == 1 and 0 not in graphs, "missing graph identity")
        records[mark["text"]] = dict(replays=2, nodes=expected[1])
    check(consumed == len(kernels), "unassigned GPU activity")
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("database", "report", "flash", "tile", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    check(file_digest(a.flash) == FA, "not the original control wheel")
    with sqlite3.connect(a.database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        arms = trace(db)
    result = dict(
        scope="Separate untimed one-layer CUDA Graph replays with synthetic operands at absolute positions 756 and 760. Static instruction counts, not cycle weights or dynamic counts.",
        nsys_sha256=file_digest(a.report),
        sqlite_sha256=file_digest(a.database),
        graphs=arms,
        flash_sha256=file_digest(a.flash),
        tile_sha256=file_digest(a.tile),
        code={},
    )
    for binary, labels in ((a.flash, ARMS[:1]), (a.tile, ARMS[1:])):
        listing = subprocess.check_output(["cuobjdump", "--dump-sass", str(binary)], text=True)
        symbols = [n["symbol"] for key in labels for n in arms[key]["nodes"] if "symbol" in n]
        result["code"].update(analyze(binary.read_bytes(), listing, symbols))
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
