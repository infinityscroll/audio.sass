"""Offline audit of this particular visit. Reads no models, audio or GPU libraries.

The immutable manifest is separate from the semantic checks. Do not change the
pin when reproducing: audit your fresh run with paired.audit and the two
client readers. A checked receipt is not a rerun of CUDA or a hardware trace.
"""

from hashlib import sha256
import json
from pathlib import Path

from audio_sass.evidence import PRO, REVISION, file_hash, required
from . import addon, burst, driver, paced, paired, pilot, replay

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "results" / "ordered4"
INDEX = "f0a6201552c0f2585ceefd3e1915b9b732408d90b6b48bdfad7dab797946f6ed"
IMAGE = "cf0a33aabd8154d2d12e7c672cc33bb9da7089da840a9459d45991efa0a8d2a7"
FLASH = "f18f4b00edf66ebe49dd1899ed6fe508ba17ef5c1c3a2bd57e77dd760e7c20cc"
WHEEL = "db1a1c6b4e45ca6e1dea983a3a68bdfd8a4d1e96b5d274749d5f31e059629b81"
PAYLOAD = "a4a4d49331d0f939de3b882cf6dfe71726ac7269346755d1570ede971f2a7229"
MODEL = "e745e4902df6a4c48f29f2f8dc1f6d0fb4cc73c7156bc45923451a5bcdfcd1d6"


def read(path):
    return paired._parse(path.read_text(encoding="utf-8"))


def integrity(root):
    index = root / "manifest.json"
    required(file_hash(index) == INDEX, "different archive")
    expected = read(index)["sha256"]
    paths = list(root.rglob("*"))
    required(not any(p.is_symlink() for p in paths), "link in receipts")
    actual = {
        p.relative_to(root).as_posix(): file_hash(p) for p in paths if p.is_file() and p != index
    }
    required(len(actual) == 31 and actual == expected, "missing or changed receipt")


def selection(doc):
    required(
        doc["source_sha256"] == file_hash(pilot.__file__)
        and set(doc["candidates"]) == set(driver.VARIANTS),
        "pilot source or arms",
    )
    expected = [(n, a) for a in (1, 4) for n in pilot.ROWS]
    for name, entry in doc["candidates"].items():
        rows = entry["boundary"]
        required(
            [(x["n"], x["amplitude"]) for x in rows] == expected
            and all(
                x["elements"] == 8192
                and type(x["bit_mismatches"]) is int
                and 0 <= x["bit_mismatches"] <= 8192
                for x in rows
            ),
            "boundary coverage",
        )
        misses = sum(x["bit_mismatches"] for x in rows)
        if name != "v1":
            required(misses == 96 and "chain" not in entry, "lost rejection")
            continue
        chain = entry["chain"]
        required(
            misses == chain["mismatch_ticks"] == 0
            and not chain["first_mismatches"]
            and chain["totals"] == [0, 0, 0]
            and chain["layers"] == 2
            and chain["ticks"] == 480
            and chain["output_elements"] == 7864320,
            "pilot errors",
        )
    name, medians = pilot.winner(["v1"], doc["latency_ms"])
    required(
        doc["blocks"] == [["v1"]] * 6 and name == doc["winner"] and medians == doc["full_p50_ms"],
        "wrong pilot selection",
    )


def sequence(doc, ticks, native):
    required(
        "first_mismatch" not in doc
        and doc["checked_continuations"] == ticks
        and doc["through_row"] == 156 + 4 * ticks
        and doc["stable_disjoint_buffers"] is True
        and doc["stable_graph_executable"] is True,
        "incomplete strict replay",
    )
    graph = doc["encoder"]
    replay._coverage(graph, "v1", ticks)
    required(
        graph["native"] == native
        and graph["capacity"] == 1024
        and graph["ring_bytes"] == 268435456
        and graph["work_bytes"] == 393216
        and graph["release_qualified"] is False,
        "wrong ordered cache or binary",
    )


def speech(doc, native):
    sequence(doc, 48, native)
    required(
        doc["same_as_eager"]
        and doc["graph_reused"]
        and doc["decoder"] == "full"
        and doc["clip"] == replay.CLIPS[0]
        and doc["packet_samples"] == 320,
        "changed speech arm",
    )
    eager, candidate = doc["eager"], doc["candidate"]

    def without_times(d):
        return {k: v for k, v in d.items() if k != "pre_eof_receipt_ms"}

    required(paired._same(without_times(eager), without_times(candidate)), "speech disagrees")
    for r in (eager, candidate):
        times = r["pre_eof_receipt_ms"]
        required(
            r["clock"] == "paced"
            and r["stop_reason"] == "audio-cap"
            and r["samples"] == 49600
            and r["packets"] == 155
            and r["decisions"] == 49
            and r["drain_decisions"] == 17
            and r["pre_eof_decisions"] == [11, 16, 18, 21, 27, 30]
            and len(times) == r["pre_eof_commits"] == 6
            and times == sorted(times)
            and 0 < times[0] <= times[-1] < 3100,
            "incomplete speech",
        )
    return without_times(candidate)


def code_checks(root, native, identity, installed):
    n = root / "native"
    ref = read(n / "reference.json")
    trace = read(n / "trace.json")
    words = read(n / "words.json")
    required(
        ref["source_sha256"] == file_hash(HERE / "reference.py")
        and ref["identity"] == identity
        and ref["widths"] == [r["columns"] for r in ref["dispatch"]] == [160, 164, 752, 753],
        "wrong dispatch",
    )
    (sym,) = ref["static"]
    required(
        all(x["symbol"] == sym for x in ref["dispatch"])
        and ref["static"][sym]["static_opcodes"]["HMMA.1688.F32.BF16"] == 64,
        "reference ABI",
    )
    flash = read(n / "flash-build.json")
    required(
        flash["extension_sha256"] == FLASH
        and not flash["historical_extension_match"]
        and len(flash["compared_kernels"]) == 2
        and all(
            k["text_sha256"] == k["reference_text_sha256"] and k["match"]
            for k in flash["compared_kernels"].values()
        ),
        "wrong FA rebuild",
    )
    required(
        trace["reader_sha256"] == file_hash(HERE / "trace.py")
        and trace["profile_sha256"] == file_hash(root / "profile.json")
        and trace["image_sha256"] == IMAGE
        and trace["program"] == "v1"
        and trace["graph_launches"] == 2
        and trace["kernel_nodes_per_replay"] == 801
        and trace["h2d_bytes_before_each_replay"] == 2048
        and not trace["d2d_bytes_per_replay"]
        and not trace["memset_bytes_per_replay"]
        and trace["attention_nodes_per_graph"] == 64
        and trace["warnings"],
        "trace coverage or missing warnings",
    )
    required(
        {k: dict(text_sha256=s["text_sha256"], words=s["words"]) for k, s in words.items()}
        == native["functions"],
        "wrong disassembly",
    )
    for name, x, y in driver.VARIANTS["v1"]:
        s = trace["symbols"][name]
        required(
            s["gridX"] == x
            and s["blockX"] == y
            and trace["native"][name] == words[name]
            and words[name]["static_opcodes"]["HMMA.1688.F32.BF16"] > 0,
            "wrong loaded kernels",
        )
    cu = read(n / "counter.json")
    required(
        cu["image_sha256"] == IMAGE
        and cu["proof_sha256"] == installed
        and cu["source_sha256"] == file_hash(HERE / "counter.py")
        and cu["bridge_source_sha256"] == file_hash(HERE / "counter.cpp")
        and cu["status"] == "PASS"
        and cu["first_prefix"] == 1564
        and cu["through_row"] == 1576
        and cu["extra_direct_kernel_rejected"]
        and cu["same_node_sequence"]
        and len(cu["rows"]) == 2,
        "independent collector",
    )
    for r in cu["rows"]:
        required(
            r["graph_launches"] == r["copies"] == 1
            and r["kernels"] == 801
            and r["score8"] == r["value8"] == 32
            and r["uncorrelated"] == r["dropped"] == 0
            and r["h2d"] == 2048
            and r["active_union_ns"] > 0,
            "incomplete CUPTI event set",
        )
    for tool in ("memcheck", "initcheck", "synccheck", "racecheck"):
        lines = (n / (tool + ".txt")).read_text().splitlines()
        result = (
            "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
            if tool == "racecheck"
            else "ERROR SUMMARY: 0 errors"
        )
        required(
            lines
            == [
                "========= COMPUTE-SANITIZER",
                "PASS: 22 cases; exact uniform means, complete KV incl untouched slots",
                "========= " + result,
            ],
            "invalid standalone tool output",
        )


def proofs(root, native, identity):
    payload = {name: sha256(b).hexdigest() for name, b in addon.sources().items()}
    required(
        sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() == PAYLOAD,
        "installed source payload drift",
    )
    base = read(root / "prove.json")
    proof = file_hash(root / "installed/proof.json")
    required(
        identity["device"] == base["vox"]["device"] == PRO
        and identity["role"] == "development"
        and base["vox"]["revision"] == REVISION
        and identity["torch"] == "2.15.0+cu132",
        "hardware or model revision",
    )
    same = None
    for name in ("quick", "prove", "profile", "installed/proof"):
        d = read(root / (name + ".json"))
        short = name == "quick"
        installed = name == "installed/proof"
        required(
            d["status"] == ("QUICK_PASS" if short else "PASS")
            and d["quick"] is short
            and d["phase"] == "complete"
            and d["profile"] is (name == "profile")
            and not d["release_qualified"]
            and d["variant"] == "v1"
            and d["checkpoint_sha256"] == MODEL
            and d["identity"] == identity
            and d["vox"] == base["vox"]
            and d["clips"] == base["clips"]
            and d["cyclic_pcm_f32le_sha256"] == base["cyclic_pcm_f32le_sha256"]
            and d["gate"] == base["gate"],
            "model gate or provenance",
        )
        required(
            d["replay_sha256"] == file_hash(replay.__file__)
            and d["driver_sha256"]
            == (payload["driver.py"] if installed else file_hash(driver.__file__)),
            "wrong model probe",
        )
        sequence(d, 1 if short else 480, native)
        if not short:
            got = speech(d["speech"], native)
            required(same is None or same == got, "speech changed across processes")
            same = got
    demo = read(root / "installed/demo.json")
    required(
        demo["status"] == "PASS"
        and demo["installed"] == ["1.0.0.dev6", addon.VERSION]
        and demo["sha256"] == WHEEL
        and demo["same_on_reuse"]
        and demo["same_on_reopen"]
        and demo["concurrent_rejected"]
        and demo["image_sha256"] == IMAGE
        and demo["driver_sha256"] == payload["driver.py"]
        and demo["demo_sha256"] == file_hash(HERE / "install_check.py")
        and demo["proof_sha256"] == proof
        and demo["decisions"] == same["decisions"]
        and demo["ids_sha256"] == same["ids_sha256"]
        and demo["text_sha256"] == same["final_text_sha256"],
        "installed client",
    )
    code_checks(root, native, identity, proof)


def applications(root, native, identity):
    plan = read(root / "burst/plan.json")
    p = read(root / "paced/plan.json")
    required(
        plan["identity"] == p["identity"] == identity
        and plan["proof_sha256"] == file_hash(root / "prove.json")
        and plan["audio_setup"]["ordered4"]["native"] == native
        and plan["audio_setup"]["fused"]["captures"] == 150
        and p["installed_sha256"] == file_hash(root / "installed/demo.json")
        and p["packet"] == 320
        and p["samples"] == 254720
        and p["clip_sha256"] == read(root / "prove.json")["clips"][1]["sha256"],
        "unmatched clients",
    )
    results = {}
    for name, module in [("burst", burst), ("paced", paced)]:
        report = module.summarize(root / name)
        required(
            paired._same(report, read(root / name / "summary.json")),
            name + " metric reconstruction",
        )
        results[name] = report
    return results


def verify(root=ROOT):
    integrity(root)
    plan = read(root / "paired/plan.json")
    identity = plan["identity"]
    build = read(root / "native/build.json")
    required(
        plan["variant"] == "v1"
        and plan["ordered_image_sha256"] == build["image_sha256"] == IMAGE
        and build["source_sha256"] == file_hash(driver.SOURCE),
        "image",
    )
    native = dict(build, selected="v1", kernels=[list(row) for row in driver.VARIANTS["v1"]])
    required(plan["setup"]["ordered4:v1:graph"]["native"] == native, "wrong measured image")
    chosen = read(root / "pilot.json")
    required(chosen["build"] == build and chosen["identity"] == identity, "wrong pilot build")
    selection(chosen)
    proofs(root, native, identity)
    operator = paired.audit(root / "paired", FLASH)
    clients = applications(root, native, identity)
    return dict(
        device=identity["device"],
        status="PASS",
        observations=operator["observations"],
        operator_p50_ms={a: v["p50"] for a, v in operator["metrics"]["full"]["timings"].items()},
        burst_mean_ms={k: v["mean"] for k, v in clients["burst"]["service"].items()},
        paced_p95_ms={
            k: clients["paced"]["metrics"]["ready_to_commit"][k]["p95"] for k in paced.ARMS
        },
        release_qualified=False,
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
