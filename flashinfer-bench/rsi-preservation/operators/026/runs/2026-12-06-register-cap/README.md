# Operator 026 register-cap trial

The independently generated [teacher guidance](teacher-guidance.md) proposed lowering register allocation for the two large workloads. The [student decision](student-decision.md) applied the cap to the existing general large-batch launch. The coordinator committed the exact student patch as `6212bbea341f9fe0a7ba6bfc5e4cc80325e5d172` in the local RSI student clone. [Candidate source](candidate.py)

An aligned, offline Triton 3.5.0 SM100a build used 70 registers per thread for the seed and 64 for the candidate. The seed used no stack frame and had no spills. The candidate required a 16-byte stack frame plus 16 bytes each of compiler-reported spill stores and spill loads. Both reported 16 bytes of shared memory. [Seed compiler result](seed-ptxas.json) · [Candidate compiler result](candidate-ptxas.json)

The candidate failed the teacher’s pre-timing spill gate. No live B200 performance, correctness, or official score is associated with this candidate.

```bash
base=flashinfer-bench/rsi-preservation/operators/026/runs/2026-12-06-register-cap
CUDA_VISIBLE_DEVICES='' TRITON_DUMP_PTXAS_LOG=1 TRITON_CACHE_DIR="$(mktemp -d)" \
  uv run --no-project --with 'triton==3.5.0' python "$base/compile_registers.py" \
  "$base/candidate.py" --maxnreg 64
```
