# Fixed-width chronological attention (CPU diagnostic only)

**Device update:** The [separate PRO check](pro6000.md) compared all 480 continuations on the real checkpoint. This page describes the earlier CPU diagnostic. A [separate fill counterexample](../results/dev5/cpu-width-negative.json) still prevents a universal bit-equality claim.

`tools/hf_cpu.py --backend compact` tests whether changing the column offset of
valid keys can explain BF16 drift. It is **not** a sixth contender, a release
gate, a runtime fallback, or evidence about graph replay or performance.
`sdpa` is the physical-ring diagnostic, including its strict failure on the pinned CPU
trace. The package default is `exact`. `exact` still uses variable-width chronological attention.

## Run offline

From the project root with the same torch and transformers (5.27.1) environment
as `tools/hf_cpu.py`, set `VOX_REF` to the already patched, pinned reference
root containing `vox/` (as prepared by `scripts/cpu.sh`). No checkpoint or
speech is used. The unit tests alone don't require transformers or `vox`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0
PYTHONPATH=src python -B -m unittest discover -s tests -p test_compact.py -v
export PYTHONPATH="src:${VOX_REF:?set the reference root}"
for seed in 817 818 819; do
    python -B tools/hf_cpu.py --backend compact --model-seed "$seed" --ticks 352 --strict
done
```

`--model-seed` changes only compact's random model initialization. Feature
seed 2602 is fixed. Inspect each JSON separately: `--strict` exits nonzero
on any BF16 bit mismatch. Do not select a seed based on the result.

## What the test checks

At decision 150 the model has seen 752 rows. The 753-row union is 3 through
755, so the first visible row is at column 3 in the physical ring even though
writes have not wrapped yet. `compact` gathers that same row to column 0.
For pre-append position `p`, the first logical column is `max(0,p-749)`.
After inserting the four new K/V rows, each layer gathers 753 successive
columns modulo 768. The additive BF16 mask excludes absolute ages outside
0 through 749, including unused trailing columns during fill. At saturation
query `i` sees precisely columns `i` through `i+749`. The diagnostic uses the
cache's private planner dispatch but retains head-major storage; it does not
use an external paged-attention implementation.

The HF prefix initializes both paths at 156 rows. Across 352 continuations,
writes restart at slot 0 on decisions 154 and 346. The compact JSON reports
checks for each layer's attention output (input to `o_proj`), retained K and V,
convolution histories, hidden and projection, including prefix. The harness
also checks persistent addresses, absolute clock, insert slots and each
query's chronological columns and bias. The compact comparison is against
HF DynamicCache, not the default physical SDPA path. Matching a finite set of
CPU traces does not guarantee equality for other inputs or reduction schedules.

## Cost, not a timing result

The planner has fixed shapes and no host length read. It adds one reusable
`[2,32,753,64]` BF16 workspace (6,168,576 bytes) and 48,232 bytes of metadata
per stream. **Every layer, every continuation**, even during fill, inserts
32 KiB of K/V and gathers the full 6,168,576-byte payload. Counting the gather
read and write gives 23.53125 MiB for two layers or 376.5 MiB extrapolated to
32, before SDPA, indexing, append or packing. This is logical tensor traffic,
not DRAM traffic. SDPA returns a 16 KiB result per layer; contiguous packing
may copy another 16 KiB. Internal temporaries are not measured. The reference,
validation, hooks and ordered cache inspection are untimed and may allocate
or read host values. Fixed persistent addresses are not a graph proof.
