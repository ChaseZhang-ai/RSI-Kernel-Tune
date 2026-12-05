# Operator 016 warp-local short HMMA

**Reject this attempt and keep the measured seed dispatcher.** The one-warp route removes shared-memory traffic but spills for legal strided 64-column metadata on both required stock compilers. The candidate remains in `kernel.py` as `_short_warp`. The short dispatcher selects `_single_sequence` with the original four warps. Changing that one assignment to `short_kernel, warps = _short_warp, 1` selects the experimental route.

The exact 0.9204/0.9205 seed remains in `baseline.py`, SHA-256 `95c7a7a14bd1c4f931cac037d1e8443544bb48459df20d0b9ed590b9dfde4c55`. The candidate file SHA-256 is `b47bbfa09be3cbc47a92f2305a355048d75cf1798fd347464e777f08e70a47ba`.

## SM100a lowering

The experimental route uses one warp, one head and 16 query rows per CTA. It retains the seed's causal width selection and single launch. Q, K and V load into explicit MMA operand layouts. The score reductions use the FP32 MMA accumulator layout. The BF16 probability conversion feeds the A operand of PV, and the BF16 output converts to a lane-compatible store layout. O and base-2 LSE write directly to the supplied strides.

Table entries show **actual registers per thread / ptxas spill store bytes / ptxas spill load bytes**.

| Query × KV length | Tile widths in build | Strides | Triton 3.5.0 | Triton 3.6.0 |
|---|---|---|---:|---:|
| 16 × 13 | 16 | Contiguous | 80 / 0 / 0 | 80 / 0 / 0 |
| 16 × 13 | 16 | Strided | 207 / 0 / 0 | 206 / 0 / 0 |
| 23 × 23 | 32 | Contiguous | 110 / 0 / 0 | 110 / 0 / 0 |
| 23 × 23 | 32 | Strided | 206 / 0 / 0 | 206 / 0 / 0 |
| 34 × 34 | 16, 32, 64 | Contiguous | 148 / 0 / 0 | 148 / 0 / 0 |
| 34 × 34 | 16, 32, 64 | Strided | **254 / 32 / 32** | **254 / 24 / 24** |
| 64 × 34 | 16, 32, 64 | Contiguous | 160 / 0 / 0 | 160 / 0 / 0 |
| 64 × 34 | 16, 32, 64 | Strided | 244 / 0 / 0 | **255 / 24 / 24** |
| 16 × 64 | 64 | Contiguous | 168 / 0 / 0 | 168 / 0 / 0 |
| 16 × 64 | 64 | Strided | **255 / 144 / 144** | **255 / 24 / 24** |

All 20 builds produced cubins and complete resource reports. Each compiled branch has two BF16 HMMA dots with the BF16 probability operand conversion visible between them in TTGIR. Each build contains native HMMA and warp shuffles. Every build has zero static and dynamic shared memory and zero PTX or native shared stores and loads across the entire kernel, including the score, probability and output conversions. The native local-memory instructions and ptxas reports independently establish the spills. Counts in the evidence describe static instructions across compiled branches.

[3.5.0 summary](evidence/triton-3.5.0/summary.json) · [3.6.0 summary](evidence/triton-3.6.0/summary.json)

## Invariants and limits

CPU emulation ran the candidate's actual Python bodies for all 3,584 short length pairs through width selection. Six finite fixtures and one NaN/Inf fixture checked numerical invariants across all heads, including leading fully masked rows, independently sized Q/KV, strided inputs, and writes that preserve destination padding. Fully masked rows with nonempty KV produce NaN O and negative-infinity LSE. Empty Q returns without a launch, and empty KV delegates to the original packed path. Mocked dispatch checked these paths and the other retained routes against the seed. CPU emulation checks indexing and math with logical tensors. Native lane behavior and CUDA floating-point execution remain unverified.

The two GPU timing runs, 15/15 workload correctness, latency, achieved residency, and the 0.9260 SOL gate remain unmeasured. The conditional prefix/suffix experiment was skipped. This result applies to the implemented layout and sampled stride specializations.

## Reproduction and provenance

Copy this directory to scratch, then copy the [measured seed](../2026-12-06-short-causal-keywidth/submission.py) beside `kernel.py` as `baseline.py`. Set `python_bin` to the workspace Python and run the checks from the scratch directory using local CUDA binary utilities. The lowering test returns 1 for any spill failure or unavailable proof. The per-case JSON distinguishes `FAIL` from `UNAVAILABLE`. Change `--cuobjdump` if the utility is installed elsewhere.

```bash
python_bin=/path/to/workspace/.venv/bin/python
export UV_CACHE_DIR="$PWD/.tool-cache/uv"
export CUDA_VISIBLE_DEVICES=""
for version in 3.5.0 3.6.0; do
  uv pip install --python "$python_bin" --target "$PWD/.tool-cache/$version" --no-deps "triton==$version"
  PYTHONPATH="$PWD/.tool-cache/$version" "$python_bin" -B verify_invariants.py
  PYTHONPATH="$PWD/.tool-cache/$version" "$python_bin" -B verify_lowering.py
done
```

The inherited source is the supplied Apache-2.0 seed. Its original attribution comments remain, including Tencent Hyra submission 25891, CompoundingKernel Explorer, and the MIT-licensed Triton warp-specialization tutorial. The new route uses the public in-repo SM100 HMMA register-feed note for background and stock MIT-licensed Triton/Gluon APIs. The minimal 3.5 compatibility wrapper uses the stock Triton 3.5 dot-builder interface, following the API role of the stock Triton 3.6 Ampere `mma_v2` builtin. The short tile and its layout code were written for this attempt.

The campaign pause stopped a separate teacher follow-up before it returned a decision on a canonical-stride dispatch. No B200 evaluation of this warp-local source was launched. [Teacher guidance](teacher.md)
