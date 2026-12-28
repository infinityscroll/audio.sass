# Reproduce the native diagnostics

Use the [Linux setup](linux.md) with the release wheel, pinned Cubit and a fresh output root. Run from the project directory. These are separate checks, not timing gates.

```bash
bash scripts/linux.sh build
bash scripts/linux.sh native
# Focused rerun in a new directory (other ops: cuda and cuda2)
"$PY" -B tools/run_sanitizer.py --op sass --out "$WORK/sass-sanitizers"
```

`native` uses `tools/run_sanitizer.py` rather than the wheel's filtered launcher. Initcheck must observe the PyTorch kernels that write the inputs, not just the kernel that reads them. Memcheck, synccheck and racecheck still target the exact native symbol. The wheel supplies the same ten-case exercise and log checks. Only four passing tools produce `sanitizers.json`; keep the individual logs and exercise JSON files with it.

## Alternate SASS schedules (not frozen candidates)

```bash
"$PY" -B tools/prepare_schedule.py latency --out "$WORK/latency"
"$PY" -B tools/prepare_schedule.py interleaved --out "$WORK/interleaved"
```

Preparation runs on CPU. It copies only the imported `audio_sass` package to a new external directory. `latency` adds `CUBIT_SCHED2=1`, `CUBIT_SCHED2_LAT=sm120` and `CUBIT_SCHED2_STRICT=1`; `interleaved` substitutes `experiments/pipeline/probe.sass` instead. The installed and alternate package hashes must match `identity.code_sha256` in `results/pro6000/native/{sass,latency,interleaved}/machine.json` respectively. This verifies source identity, not binary identity or hardware behavior.

Review the printed Bash commands before running them on the isolated SM120 host. Each subshell reuses the original CUDA build, builds SASS separately, then runs a one-layer smoke test, a 32-layer 480-tick graph check and a separate CUPTI proof. Only `latency` has an optional 12-block graph sweep using the original Voxtral debug inputs. Only after the original confirmation and audit, with the Linux reference environment active, set `RUN_LATENCY_SWEEP=1` before running the printed `latency` subshell to include it. It is exploratory, not another confirmation.
