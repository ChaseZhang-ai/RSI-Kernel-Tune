# Operator 016 B200 bootstrap

SOL-ExecBench kernel 225 is `016_gqa_ragged_prefill_causal_h32_kv4_d128`. The December 5 public B200 v1.1 leader was submission 102969 at 0.950865 SOL and 5.264 µs, with all 15 workloads timed. [Public API](https://research.nvidia.com/benchmarks/sol-execbench/api/leaderboard/kernel/225/B200?evaluation_stack_version=v1.1)

The warmstart is the byte-identical preserved source for 107416 (`f44f2ccd344665c47a7f03dd98a2189deef6350610bc79a1f8709d9c32c667d4`). It reported 0.857106 with 14 of 15 timed and an empty-detail `RUNTIME_ERROR` for the failing six-token input. The latest preserved 107836 used a different source and reported 0.849695 with 14 timed and an empty-detail `RUNTIME_ERROR` for a one-token input. The collection candidate's 15-workload GB300 pass applies to a different source. [Preserved feedback](../../current/official-feedback.json)

The [native task](../../../../../../tasks/rsi-fb-016/task.toml) uses SM100 for development and evaluation and runs Codex teacher and student turns at `gpt-6.2-sol` medium effort. Its 15 frozen workload definitions and offset blobs match the shared official dataset. The task inherits the archived latency target and run budget. First place is judged by official SOL score and full workload coverage. The card uses the repository's unchanged evaluator with destination-passing BF16 output and FP32 base-2 LSE. The official tolerance is per output with absolute and relative terms of `1e-2`, a required matched fraction of `0.99`, and matching negative infinity allowed. Timing uses cold L2, CUPTI, and the declared 1500/3996 MHz lock.

`forge new tasks/rsi-fb-016 --dry-run`, the board upload validator, and export integrity passed. The focused GPU-free suite passed 235 tests. The generic SM100 compile check raised no blocking static finding and classified ten code-generation probes as unknown. An exact specialization probe reached the removed `tma.async_copy_global_to_shared` frontend at local Triton 3.9. That error is specific to the reproduced compiler and long route. It does not diagnose either archived short-route failure.

Direct SSH to the assigned development host timed out before authentication. Native GPU evaluation and official submission were pending when this preparation started. The teacher preparation is a fresh, unevaluated guidance turn using the shipped Codex backend. This bootstrap carries no new GPU latency, confirmed candidate, or official evaluation ID.

## Offline compatibility result

The student initially guarded both TMA calls inside the Gluon JIT function. Triton 3.6 resolved the missing `async_load` attribute while hashing both branches of the first long specialization, so the prototype failed admission on that compiler. The revised prototype binds the available builtin once at Python import and keeps the three loads' arguments and ordering intact. The revised source passed upload validation and export integrity. [Initial diff](initial-prototype.patch) · [Revised student decision](student-preparation-v2.md) · [Unpromoted prototype](portable-tma/kernel.py)

| Source | Triton 3.6.0 | Triton 3.9.0 |
|---|---|---|
| Preserved warmstart | 18/18 compiled | 15/18 compiled |
| Revised prototype | 18/18 compiled | 18/18 compiled |

The local probe compiled the dispatch selected for all 15 contiguous workload shapes and the three strided-Q long cases. It uses meta tensors to select launch signatures and compiles cubins for SM100 without launching them. No kernel output, GPU latency, or throughput was measured. The portability result leaves the archived one-token and six-token grader failures unresolved. [Probe](compile_specializations.py) · [Results and source hashes](offline-results.json) · [Reference notes](reference-notes.md)

Forge created the immutable task snapshot `rsi-fb-016_261205-214820-493b` from bootstrap commit `aeccbbaf069f290c1906d6b77933ece570bd1dd5`. The native run is waiting on SSH transport. Prepare the first replay from that snapshot on the shared GPU 0 lock, using the paired same-shape controls in the teacher guidance. The official dispatcher receives only a B200-validated candidate. The private grader and its quotas have not been verified in this chat.
