# rsi-fb-001 milestone

## 0. Problem statement and target

- Operator — fused residual addition and weighted RMS normalization over the hidden dimension. The card varies the row count at a fixed hidden width. See Worked Example for the timed shapes.
- Execution — Triton on NVIDIA B200 (SM100 per `task.toml` and `arch_baseline.json`). The operator uses elementwise arithmetic and a row reduction.
- Correctness reference — the FP32 PyTorch definition in `eval/leaderboard/problem.json`, evaluated by the SOL-ExecBench judge in `eval/leaderboard.py`.
- Timing reference — SOL-ExecBench board `T_b`, geometric mean over the timed group, archived by the run in `arch_baseline.json`. The matched boundary is one complete call in the cold-L2 CUPTI device window, with the destination preallocated for the submission. `eval/bench.py` is the benchmark entry and `eval/ncu_run.py` is the standalone profiler entry.
- target_window: device
- target_ms: 0.0014023456
- The target is the configured stop threshold from `task.toml`. [MEASURED] The reference is 0.0062792267 ms from `arch_baseline.json`. [ESTIMATE] The implied reference-to-target ratio is approximately 4.48, computed by division.

## 1. Problem contract (Math Spec)

- Let `B` denote row count and `H` hidden width. Inputs `hidden_states` and `residual` are BF16 matrices of shape `[B, H]`. Input `weight` is a BF16 vector of shape `[H]`, broadcast across rows. The destination `output` is a BF16 matrix of shape `[B, H]`. The timed tensors are dense and row-major.
- For each row and column, `x = FP32(hidden_states) + FP32(residual)`. Let `q` be the FP32 mean of the squared entries of that row of `x`, and `s = rsqrt(q + epsilon)`. Output is `BF16((x * s) * FP32(weight))`, with FP32 arithmetic before the final cast. The fixed epsilon is in Worked Example.
- The positional entry is `run(hidden_states, residual, weight, output)`. Write the caller-provided destination in place and return `None`. The harness entry is in `kernel.py` and the leaderboard packages a single Python submission.

## 2. Decision DAG + phase order

- M0 → fused Triton foundation. Deliver the D0.1 decision, certify real launches, then submit the separate M0-gate.
- Architecture source — the Apache-2.0 `prior/submission.py` listed in `task/prior.md`, specifically its native Triton row path. Use that path across the workload group in Triton mode. The starter also has a separate NVRTC dispatch, which is outside the native Triton decision.
- Reference evidence — the board archive holds timings with an empty NCU signature and `loop.toml` disables the loop NCU hook. [MEASURED, job 1796479094] The standalone starter preflight captured the aligned CUDA branch on the Worked Example comparison workload. Its block and grid readings provide launch context only. The M0 mechanism check uses a GPU launch trace of the actual Triton entry with an analytic grid predicate.

## 3. Decision details

### M0 — fused Triton foundation

#### D0.1 Fused full-row CTA

- Action: Use the licensed starter's native Triton row program as the sole compute path, with each CTA owning a complete row through the destination write.
- Purpose: Keep the sum, normalization statistic and epilogue within one GPU launch and avoid global intermediate tensors or cross-CTA communication.
- Trigger condition: Initial build for the card's dense rows, whose fixed width fits the starter's full-row tile.
- Cost: The normalized row needs its FP32 residual-sum fragment live through the row reduction. Small row counts limit CTA parallelism, and the cross-warp reduction may require a CTA-local exchange. Use the starter's warp count in Worked Example and leave register allocation to the compiler.
- Depends on: none.

- Verification: [VERIFY: correctness] for the positional destination and FP32-to-BF16 numerical contract. [VERIFY: ncu-direct] for the launch footprint, read from the GPU trace probe when the loop NCU hook is unavailable.
- Resource topology and live set — global reads of hidden state, residual and broadcast weight feed a register-resident FP32 row sum and reduction. Reduce row statistics before normalization and destination write. The residual sum survives the reduction, the statistic is row-local, and the normalized fragment ends at the BF16 write. No global scratch ABI. Shared-memory inventory consists only of any compiler-lowered CTA reduction scratch for warp partials, which ends at the reduction. No row-sized exchange buffer or explicit staging pipeline. Intermediate MMA consumption-path ledger — none. [SYNC: none] for cross-role supply, [GATHER: none] for affine addressing, [PHASE: none] for the row-local reduction and epilogue.

#### M0-gate

- [ ] Whole-machine smoke certificate first. Lower and launch the delivered entry at every real timed shape and synchronize successfully. Record the passing GPU probe before submitting this gate.
- [ ] Correctness [VERIFY: correctness]. All board workload checks pass with the destination ABI and §5 tolerances.
- [ ] Mechanism-verification line [VERIFY: ncu-direct]. In the smoke probe, collect a CUPTI-backed GPU launch trace of the warmed `run` on each timed workload, with setup and synchronization outside the measured call. [ESTIMATE] Require exactly one compute kernel, grid `(B, 1, 1)` and block width equal to the starter warp count times the hardware warp width. Require zero auxiliary GPU kernel, copy or memset activities inside the call. One fused kernel is the starter architecture's expected launch count. The full-row grid follows from one CTA per row. Worked Example records the measured starter footprint and the expected change. A mismatch calls for checking launch ownership or intermediate materialization before gate closure.
- [ ] Record the group device timing against the board reference for diagnosis. M0 closure requires the smoke, correctness and mechanism lines above. The configured target governs the global stop.

Gate ruling per checklist line:

| State | Rule |
|---|---|
| PASS | Record one line with the observed value and `[MEASURED, job N]`. |
| DEFERRED | After measured misses, requires all three conditions — same-envelope reference reachability, measured local non-response with a mechanism explanation, and a named planned receiving gate with a falsification test. Carry the line as mandatory to that gate. Correctness and structural completion are rigid. M0 has no receiving gate in this DAG. |
| INFEASIBLE | After measured misses, apply §6 and give a metric-by-metric reference comparison with a reachability counter-proof. |
| N/A | Runtime backstop only for a structurally inapplicable line. Mark it `N/A (workload-structural)` and remove it. |

The last structural gate must resolve every deferred line as PASS or INFEASIBLE. Device timing alone cannot close a missed mechanism line.

## 4. Known dead ends

- None recorded. Iteration zero stopped before decision selection, so no kernel attempt was evaluated.

## 5. Global correctness / performance gate

- Correctness — board defaults from `eval/leaderboard.py` apply to every workload. For finite outputs of the required shape and dtype, the elementwise bound is `abs(error) <= atol + rtol * abs(reference)`. Worked Example gives the configured tolerances and required matched fraction. The judge rejects nonfinite outputs and an all-zero output against a nonzero reference.
- Performance — after correctness, compare the group geometric mean to `target_ms` in the configured device window. Verify `device_window_basis = cupti_kernel_span` and use the archived group reference as the timing anchor. Retain per-workload times for attribution. Use the M0 launch trace to locate extra device work or an unexpected grid even if timing improves.

## 6. Rules

- Follow phase order and dependency edges. Choose delivery granularity within a milestone. Build-phase deliveries use compile and local probe self-checks and record NEUTRAL through the driver. Submit a gate row on its own. After first correctness PASS, record one driver measurement per code delivery. A notes-only gate may reuse the same tree's latest KEEP reading or be filed separately via `[CLOSES: M0-gate]` when the driver permits it.
- Keep the post-green device-time watermark within measurement noise [ESTIMATE] (approximately ±1% per template A.6). For a bundle, join decision IDs with `+` and record the shared resource budgets and knobs. A bundle has one reading and one verdict. After a REVERT, attribute it to the composite ID and unbundle for member attribution.
- Mount high-risk runtime mechanisms individually and smoke each mount. If an identical multi-decision bundle fails the whole-machine check twice, unbundle before retrying. If a temporary conservative form is used in response to those failures, tag its delivery `[PLACEHOLDER: D<x>.<y> → <real form>]` and tag restoration `[RESTORED: D<x>.<y>]`. Clear the ledger before submitting the gate.
- Use `[MEASURED]` with a job or archive source for observed values and `[ESTIMATE]` with a derivation for expected values. Card constants, such as epsilon and tolerances, are specification values with a cited local source.
- Read the task card, local evaluator, licensed prior and permitted hardware KB. Keep the prior's Apache-2.0 attribution for reused code. The unknown-license artifacts listed in `task/prior.md` are reference-only. Oracle or hidden submission sources are forbidden. Public material is for understanding mechanisms. Reject copied online code in a milestone, probe or KB entry, oracle-body transcription, and incorporation of code without a reuse grant. GPU-certify hardware mechanisms used as KB evidence under the KB rules.
- Keep the entry, output ABI and judge intact. Reject timer or judge changes, CUDA streams started outside the measured path, evaluation background threads, lazy outputs and degenerate outputs that disagree with the reference.
- INFEASIBLE — give a measured metric-by-metric reference comparison and a reachability counter-proof. A reference that meets a line with the same resources rules out that argument. Driver stop requires the meta diagnosis `cause_class: INFEASIBLE`, reachability BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, policy's stop margin]. An OPEN ruling calls for continued diagnosis within the decision graph.

### Tightness rules for performance metric lines

Performance metric lines may appear in early milestones in a relaxed form as health checks, but
**the comment must state what exactly is being caught and what is let through**; the tightened
version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
INFEASIBLE.

Performance relaxation during the rebuild phase is distinguished by companion group, not applied
across the board: **intermediate commits inside a companion group** (declared in the ledger) are
expected to regress (let through, not refined; the performance account is settled at the group's
end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can be
estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
this step before freezing, rather than letting it through and freezing.
**Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
implementation" cannot be told apart from "the concept is useless at this shape", so no forced
judgment — just A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid /
binary throughout, with no relaxed version and no deferral.

## Worked Example

- [ESTIMATE] Scope and contract values from the shipped card, rather than a new GPU reading. Hidden width `H = 2048`, epsilon `= 1e-6`. Board-judge defaults from `eval/leaderboard.py` are `atol = rtol = 0.01` and required matched fraction `0.99`.
- [ESTIMATE] D0.1 uses the starter's source settings of a full row per CTA and `num_warps = 4`. With `32` threads per warp, this gives `128` threads per CTA and a grid size of `B`.
- [MEASURED, job 1796479094] The starter preflight on `wl0` recorded a grid of `12` CTAs and `128` threads per CTA for its aligned CUDA variant. [ESTIMATE] The native Triton ownership rule yields `6` CTAs for the same workload, with the same block width. This footprint comparison is independent of the board timing comparison.

| Workload | Rows [ESTIMATE, card shape] | Board T_b (ms) [MEASURED, card] |
|---|---:|---:|
| wl0 | 6 | 0.00328 |
| wl1 | 1 | 0.003264 |
| wl2 | 34 | 0.0031995 |
| wl3 | 79 | 0.003072 |
| wl4 | 16254 | 0.0385445 |
| wl5 | 12383 | 0.0318875 |
| wl6 | 64 | 0.002976 |
