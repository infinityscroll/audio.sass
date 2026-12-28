"""Check the recorded timing visit and the separate device-proof visit without CUDA."""

from pathlib import Path
from audio_sass.evidence import PRO, code_hash, file_hash, load, required
from audio_sass.sanitize import check_log, TOOLS
from .bench import ALL, TILES, OLD_TAPE, summarize
from .native_trace import FA, ARMS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "results/tile4"
INDEX = "086784b903b41ea219397d70d60b3da82c00b3bb4986e0a282cebc239fd16da8"


def graph_checks(proof, build):
    required(
        proof["flash_sha256"] == FA and proof["tile_sha256"] == build["image_sha256"],
        "foreign image",
    )
    for i, label in enumerate(ARMS):
        r = proof["graphs"][label]
        required(r["replays"] == 2 and len(r["nodes"]) == (11 if not i else 3), "node count")
        ops = [n for n in r["nodes"] if "symbol" in n]
        expected = [
            ("flash_fwd_splitkv_kernel", [1, 4, 32], 128),
            ("flash_fwd_splitkv_combine_kernel", [16, 1, 1], 128),
        ]
        if i:
            w = 4 if i == 1 else 8
            expected = [(f"part{w}", [32 * 48 // w, 1, 1], 32 * w), (f"finish{w}", [128, 1, 1], 64)]
        required(
            [(n["name"], n["grid"], n["block"][0]) for n in ops] == expected,
            "wrong shape or symbol",
        )
        for j, n in enumerate(ops):
            desc = proof["code"][n["symbol"]]
            if i:
                meta = build["functions"][n["name"]]
                required(
                    meta["text_sha256"] == desc["text_sha256"] and meta["words"] == desc["words"],
                    "not the timed kernel",
                )
            counts = desc["static_opcodes"]
            required(sum(counts.values()) == desc["words"], "instruction count")
            if not j:
                required(
                    counts["HMMA.16816.F32.BF16"] > 0
                    and any(s.startswith("LDGSTS.") for s in counts),
                    "missing Tensor Core or async copy",
                )


def speech_checks(r, baseline, first):
    required(
        r["same_as_eager"]
        and r["graph_reused"]
        and r["complete"]
        and not r["unconsumed"]
        and len(r["ids"]) == 49
        and len(r["packets"]) == 155
        and r["samples"] == 49600
        and r["audio"]["captures"] == 1
        and r["audio"]["replays"] == 48
        and r["warm_graph"]["replays"] == 217
        and r["audio"]["kind"] == "experimental:tile4:warp8"
        and all(
            r[k] == baseline[k]
            for k in ("samples", "ids", "final_text", "stop_reason", "pcm_f32le_sha256")
        ),
        "changed clip, output or capture",
    )
    for i, p in enumerate(r["packets"], 1):
        required(
            p["end_sample"] == i * 320
            and p["due_ns"] == r["origin_ns"] + 62500 * i * 320
            and p["due_ns"] <= p["ready_ns"] <= p["dequeued_ns"],
            "invalid input delivery",
        )
    commits = [x for x in r["events"] if x["kind"] == "commit"]
    required(
        "".join(x["text"] for x in commits).strip() == r["final_text"]
        and sum(
            bool(x["text"].strip()) and x["received_ns"] < r["origin_ns"] + 62500 * r["samples"]
            for x in commits
        )
        == r["pre_eof_commits"]
        == 6,
        "bad application receipt",
    )
    # Never convert the matching text into a positive model-state gate.
    x = first["first_mismatch"]
    required(
        first["status"] == "FAIL"
        and x["field"] == "hidden"
        and x["seen"] == 160
        and x["bit_mismatches"] == 4213
        and x["elements"] == 5120,
        "lost BF16 negative",
    )


def verify(root=ROOT):
    index = root / "manifest.json"
    required(file_hash(index) == INDEX, "different record index")
    files = load(index)["sha256"]
    required(
        {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p != index}
        == files.keys(),
        "wrong file set",
    )
    for key, h in files.items():
        required(
            not (root / key).is_symlink() and file_hash(root / key) == h, "changed receipt: " + key
        )
    read = lambda k: load(root / k)
    plan = read("paired/plan.json")
    build = read("build.json")
    smoke = read("smoke.json")
    required(
        file_hash(HERE / "tile4.cu") == build["source_sha256"]
        and file_hash(HERE / "bench.py") == plan["runner_sha256"],
        "changed kernel or timing harness",
    )
    required(
        plan["tape_sha256"] == OLD_TAPE
        and plan["source"] == "vox-debug"
        and (plan["layers"], plan["ticks"], plan["blocks"]) == (32, 480, 12)
        and plan["identity"]["device"] == PRO
        and plan["identity"]["code_sha256"] == code_hash()
        and plan["identity"]["external_sha256"]["flash_attn_2_cuda.cpython-312-x86_64-linux-gnu.so"]
        == FA,
        "wrong fixture, code or control",
    )
    required(
        smoke["identity"] == plan["identity"]
        and smoke["build"] == build
        and smoke["status"] == "PASS"
        and plan["prior"] == file_hash(root / "smoke.json")
        and len(smoke["checks"]) == 22,
        "missing device preflight",
    )
    for label in ALL:
        a = plan["setup"][label]
        required(
            a["gate"]["status"] == "PASS"
            and a["gate"]["checkpoints"][-1]["tick"] == 480
            and a["captures"] == a["setup_replays"] == 1
            and all(x["elements"] == 32 * 4 * 32 * 64 for x in a["gate"]["checkpoints"]),
            "missing graph or shape check",
        )
        if label in TILES:
            required(a["native"] == build, "different timed image")
    report = summarize(root / "paired")
    required(read("paired/summary.json") == report, "paired reconstruction failed")
    activity = read("proof/activity.json")
    required(
        activity["build"] == build
        and activity["before"] == 756
        and activity["after"] == 764
        and activity["order"] == list(ARMS),
        "wrong trace",
    )
    graph_checks(read("proof/trace.json"), build)
    for tool in TOOLS:
        log = (root / f"proof/{tool}.txt").read_text()
        check_log(tool, log)
        required("PASS: 22 cases;" in log, "missing independent driver oracle")
    rejected = read("initial-failures.json")["filtered_attempts"]
    required(
        len(rejected) == 3
        and all(not t["kernel_checked"] and t["exit"] for t in rejected.values()),
        "lost initial CLI errors",
    )
    speech_checks(
        read("proof/voice/tile4.json"),
        read("proof/voice/eager.json"),
        read("proof/voice/first-bit-check.json"),
    )
    return report


if __name__ == "__main__":
    data = verify()
    for phase, m in data["metrics"].items():
        for label, q in m["against_fa"].items():
            print(
                phase,
                label,
                "vs",
                q["fastest"],
                f'{100*q["reduction"]:.2f}% reduction',
                q["paired_95"]["reduction"],
            )
    print(
        "40,320 timed operations; separate graph proof and four sanitizer passes. One debug transcript matched; strict hidden-state FAIL retained."
    )
