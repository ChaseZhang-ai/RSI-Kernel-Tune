# Operator 026 fixed scan with contiguous output slices

The independent [teacher guidance](teacher-guidance.md) focused on the five small workloads. The [student decision](student-decision.md) keeps the exact standalone seed’s dispatch and gives each CTA a fixed coalesced row-statistic scan. Each output owner reloads only its contiguous slice for the epilogue. The coordinator committed the exact student patch as `fb1304f0b5f01730b33f61bebfd4f5c4d3954543` in the local RSI workspace. [Candidate source](candidate.py)

Triton 3.5.0 compiled every affected aligned specialization for SM100a. Register use fell from 28 per thread to 24 for the first three spans and to 27 for span 3584. Both emitted two static PTX barriers, and all specializations had zero spill loads and stores. Static PTX load instruction count increased from four to nine. The candidate trades an extra slice read for fixed reduction addressing and lower register allocation. The compiler output establishes that tradeoff, and the live cold-L2 B200 timings will determine its effect. [Seed build](seed-ptxas.json) · [Candidate build](candidate-ptxas.json)

The Triton 3.5.0 CPU interpreter produced a match fraction of 1.0 under the local elementwise bound for each of the five small workloads on synthetic activations and nonuniform weights. This candidate awaits the complete B200 correctness and timing gate. [Synthetic correctness record](candidate-cpu-check.json)

```bash
base=flashinfer-bench/rsi-preservation/operators/026/runs
CUDA_VISIBLE_DEVICES='' TRITON_DUMP_PTXAS_LOG=1 TRITON_CACHE_DIR="$(mktemp -d)" \
  uv run --no-project --with 'triton==3.5.0' python \
  "$base/2026-12-06-register-cap/compile_registers.py" \
  "$base/2026-12-06-fixed-scan/candidate.py" \
  --small-span 512 --small-span 1024 --small-span 1792 --small-span 3584
```
