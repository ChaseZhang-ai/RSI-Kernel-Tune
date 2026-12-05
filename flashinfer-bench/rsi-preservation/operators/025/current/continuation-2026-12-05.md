# Operator 025 continuation

## Verified starting point

- FlashInfer-Bench `025_rmsnorm_h4096`, SOL-ExecBench kernel 234, B200 v1.1. The [public leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/234/B200) listed ForgeKernel first at 0.844858 SOL and 5.457 µs on 2026-12-05. The corresponding public submission ID is 76749.
- The archived full B200 result [107711](../submissions/c9ae1e82560b1ab0aca422b418a66731bc2fc22a2f6786105fe5ee9d732a39fd/result.json) timed 14/14 at 0.720692 SOL. The archived RSI workspace commit was `9f29a57cabb5353778870a6b7077bf72e38b4ebe`. Both `kernel.py` and `prior/submission.py` match the receipt's SHA-256 `c9ae1e82560b1ab0aca422b418a66731bc2fc22a2f6786105fe5ee9d732a39fd`.
- The later full pass 107795 timed 14/14 at 0.693335 SOL with a row-pair variant. Trials 107805, 107859, and 107938 reported runtime errors at batch sizes `34, 11832, 10827`, `15`, and `14509` respectively. They provide regression cases for the next B200 round. Their archived scores cover 11, 13, and 13 timed workloads respectively.

## Card and checks

The native card was rebuilt from the shared official dataset and kernel detail using `forge init`, `--workload 0-13`, `--init-kernel current/kernel.py` and the board's B200 scoring record. The shared workload records matched the local dataset snapshot `63699402f003496acc3af4eb534a5304a8ac1ea9`. All 14 UUIDs, batch axes, generated input kinds and effective numeric tolerances matched the archived evaluator records.

The card calls `run(hidden_states, weight, output)` with BF16 tensors. The operation uses FP32 rowwise mean square, epsilon `1e-5`, FP32 scale and weight multiply, and a BF16 result written into the preallocated output. The numerical gate requires at least 99% of elements to satisfy `abs(error) <= 0.01 + 0.01 * abs(reference)` on each of 10 generated-input rounds, with seed 200 and finite results. The card uses the stock cold-L2 timing protocol and the B200 clock check.

The stock `forge target compile-check --arch sm100` passed static checks and returned an unknown Triton result with synthetic arguments. A targeted offline build then used Triton 3.5.0 `ASTSource` with BF16 pointers, width 4096, one stage, and the seed's actual `(partitions, warps)` pairs `(8, 16)`, `(2, 16)`, `(1, 16)` and `(1, 4)`. Each pair produced an SM100 cubin for both contiguous strides and stride-two inputs and output. The eight builds exercised code generation only.

The focused CPU suite passed 136 tests covering the agent backend, board policy and validation, warmstart validation, and leaderboard runtime. The public submission validator accepted the exact seed. A Triton CPU interpreter smoke applied the card's numerical gate to batch sizes 1, 34, 79 and 257 with contiguous tensors and stride-two views. All eight cases matched the tolerance at every element. These results cover the seed on the control machine.

The shipped Codex backend completed independent teacher and student smoke calls at the requested `gpt-6.2-sol` medium setting. The staged native run uses the open leaderboard path, with the seed in the shared `prior/` slot and the framework's role-specific prompts. The local run ID is `rsi-fb-025_261205-214321-fdc4`.

## Round status

The shared Nebius B200 SSH endpoint timed out from the coordinator. The first on-device card self-test, seed remeasurement, and native teacher/student optimization round are pending the working route. Official submission and quota verification are pending access to the shared dispatcher. There is no new candidate commit or B200 result for this continuation.
