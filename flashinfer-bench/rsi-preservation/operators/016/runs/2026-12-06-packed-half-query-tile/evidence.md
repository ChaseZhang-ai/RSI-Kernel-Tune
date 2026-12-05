# Operator 016 packed query tile

**Offline decision: NO-GO. Retain the exact seed.** The 14 matched affected packed pairs compiled on stock Triton 3.5.0 and 3.6.0. Three independent-stride pairs added both spill stores and spill loads. The measured keeper gate and official replay were ineligible. [Triton 3.5 evidence](sm100-triton35.json) · [Triton 3.6 evidence](sm100-triton36.json)

The candidate changes one value in the largest packed bucket, from 16 to 8 query rows with eight heads per row. The key step remains 64, with two stages, four warps, reverse order, a fully visible prefix and a masked suffix in one launch. The compiler probe exercised the real host dispatch with CPU tensors and a stubbed SM100 property response. On 3.6, both canonical large rows selected the byte-identical Gluon descriptor binary. Strided views and the unaligned contiguous Q view selected packed. Every other sampled launch reused the seed binary and grid. [Exact change](candidate.patch) · [Candidate](kernel.py) · [Seed](baseline.py)

## Compiled packed pairs

The table reports cubin registers per thread, total shared bytes per CTA (Triton dynamic allocation plus the 1,024 bytes reported by cuobjdump), and ptxas spill-store/load bytes. Each affected pair used 128 threads and allocated **256 TMEM columns** in the emitted `tcgen05.alloc`, matching Triton's metadata. Each pair had a ceiling of **2 → 2 CTAs per SM**.

| Triton | Card row | Layout | Registers | Total shared bytes | Spill store/load bytes |
|---|---:|---|---:|---:|---:|
| 3.5.0 | 4 | Canonical | 255 → 240 | 99,360 → 83,968 | 168/236 → 0/0 |
| 3.5.0 | 5 | Canonical | 255 → 232 | 99,360 → 83,968 | 168/232 → 0/0 |
| 3.5.0 | 4 | Strided Q | 255 → 232 | 99,360 → 83,968 | 152/276 → 0/0 |
| 3.5.0 | 5 | Strided Q | 255 → 238 | 99,360 → 83,968 | 152/272 → 0/0 |
| 3.5.0 | 4 | Unaligned contiguous Q | 255 → 240 | 99,360 → 83,968 | 168/236 → 0/0 |
| 3.5.0 | 5 | Unaligned contiguous Q | 255 → 232 | 99,360 → 83,968 | 168/232 → 0/0 |
| 3.5.0 | 4 | Independent views | 255 → 255 | 82,968 → 66,584 | 268/704 → 12/16 |
| 3.5.0 | 5 | Independent views | 255 → 255 | 82,968 → 66,584 | **268/704 → 460/1,260** |
| 3.6.0 | 4 | Strided Q | 255 → 220 | 99,360 → 83,968 | 136/268 → 0/0 |
| 3.6.0 | 5 | Strided Q | 255 → 228 | 99,360 → 83,968 | 136/264 → 0/0 |
| 3.6.0 | 4 | Unaligned contiguous Q | 255 → 234 | 99,360 → 83,968 | 148/208 → 0/0 |
| 3.6.0 | 5 | Unaligned contiguous Q | 255 → 242 | 99,360 → 83,968 | 148/204 → 0/0 |
| 3.6.0 | 4 | Independent views | 255 → 255 | 82,968 → 66,584 | **244/680 → 572/1,364** |
| 3.6.0 | 5 | Independent views | 255 → 255 | 82,968 → 66,584 | **244/680 → 572/1,364** |

Native SASS corroborates the regressions. On 3.5 row 5 the independent views went from 176 LDL and 67 STL sites to 315 LDL and 115 STL sites. On 3.6 both rows went from 170 LDL and 61 STL sites to 341 LDL and 146 STL sites. These are static counts and ptxas byte reports. Dynamic local-memory traffic requires runtime measurement.

The canonical 3.5 builds retain both loops, two-stage K and V shared buffers, 14 async copies in TTGIR and 112 LDGSTS sites in SASS. Both loops contain TCGEN05 score and PV operations with BF16 inputs and FP32 results. Per binary there are 10 TTGIR TCGEN05 ops and 64 native UTCHMMA sites. Both canonical candidates have zero LDL and STL sites.

The CTA ceiling takes the minimum of the register, shared-memory, TMEM, warp and CTA limits. The relevant capacities are 65,536 registers, 228 KiB shared memory, 512 TMEM columns, 64 warps and 32 CTAs per SM. The register allocation estimate rounds up to 256 registers per warp. Even before rounding, three 128-thread CTAs at the lowest candidate count (220 registers/thread) exceed the register file. At 83,968 bytes per CTA the async builds also exceed shared capacity at three CTAs. Independent-view candidates can fit three by shared memory alone. All affected pairs reach the TMEM limit at two CTAs. The ceiling represents eight resident warps if both CTAs fit. Achieved occupancy remains unmeasured. [Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) · [TMEM reference](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/primitives.html)

## CPU schedule and contract

The CPU model exhaustively covered every query row on both frozen large cases and checked 400 generated offset pairs. It recomputed the aligned prefix from the first valid row and the key-loop end from the last valid row. Fixtures covered both directions of unequal Q/KV length, partial query tiles and key blocks, repeated offsets, distinct positive strides and nonzero storage offsets, and exactly one write per active O/LSE element with padding untouched. Source parity confirms the existing direct BF16 O and FP32 base-2 LSE stores and FP32 score, softmax and accumulation with BF16 P. Empty Q produced zero modeled writes. Empty KV gave zero O and negative-infinite LSE. Fully masked rows with nonempty KV gave NaN O and negative-infinite LSE. [CPU results](discrete.json) · [Check source](check_discrete.py)

The IEEE scalar model also exposes a potential nonfinite parity difference. With 4,096 Q and 4,097 KV, query row 48 sees keys 0–49. The seed visits key blocks 0 and 64 because later rows share its CTA. The candidate visits only block 0. With NaN or either infinity in masked V[64] and otherwise finite unit V, the seed model yields NaN O via zero times nonfinite V, while the candidate model yields O=1. Both LSEs are log2(50). The check uses scalar arithmetic and models the source-level block schedule. Tensor Core numerical behavior for this fixture remains unmeasured.

The launch grid grows from 1,049 to 2,065 CTAs per head group on row 4 and from 791 to 1,555 on row 5. Modeled K/V block visits per head group rise from 15,957 to 31,848 and from 10,972 to 21,809 respectively. These counts measure scheduling work before cache effects. [CPU results](discrete.json)

## Reproduce

Run `bash run_offline.sh` in the artifact directory. It uses the checkout's CPU-capable PyTorch environment and sibling stock Triton installations `../triton35` and `../triton36`. Set `PYTHON_BIN` and `CUOBJDUMP` to use equivalent installations. The archived runs used bundled ptxas 12.8.93 and 12.9.86, respectively, and cuobjdump 13.3.73. Use `bash run_offline.sh --cpu-only` for the discrete checks. The runner keeps compiler caches and intermediate cubins in a temporary subdirectory. Published evidence contains parsed compiler records, source and binary hashes, instruction counts and excerpts.

The requested B200 GPU 0 keeper gate would require the repaired ordinary card at 1500/3996 MHz with cold-L2 single-call CUPTI and a byte-identical repeat. Both runs would need 15/15 correct and timed, timer consistency `ok`, SOL strictly above 0.9208, both targeted medians faster than their faster controls by more than their respective spreads, and no repeatable fallback regression beyond its row spread. Official-stack replay requires local SOL of at least 0.943486. [Repaired controls](../../../flashinfer-bench/rsi-preservation/operators/016/runs/2026-12-06-repaired-evaluator/README.md)
