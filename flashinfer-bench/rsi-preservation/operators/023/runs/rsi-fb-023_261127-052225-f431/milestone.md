# rsi-fb-023 milestone

## 0. Problem statement and target

- Operator — row-wise RMS normalization with a weight vector shared across rows. The frozen SOL-ExecBench card defines the workload group in Worked Example.
- Timing reference — SOL-ExecBench B200 board `T_b`, device-window geometric mean `0.01593172598755206 ms` [MEASURED, `arch_baseline.json` and frozen card]. The correctness reference is the card's FP32 eager definition in `eval/leaderboard/problem.json`. The frozen `gpu_entry.sh` and `eval/leaderboard.py` run the evaluation.
- Structural reference — the supplied starter's portable Triton row-reduction paths. The separate GB300 preflight observed `tensor_pct = 0%` on the starter's native branch [MEASURED, job 1795757074]. The B200 timing baseline contains no NCU structure data, and this run has NCU and the SASS census disabled for acceptance.
- Hardware — local GB300/SM103 with 152 SMs and official B200/SM100 with 148 SMs [MEASURED, `prior/HARDWARE.md`, development and grading profile]. Use the queried device for resource-sensitive choices. Cross-check SM100 compatibility and use the official B200 profile for full collection validation. The row reduction uses the scalar path. The run has no certified bandwidth or scalar-throughput anchor for this topology.
- Target — match the frozen board `T_SOL` geometric mean over the full group [MEASURED, aggregate of per-workload `t_sol_ms` in the frozen card, rounded to ten decimal places].

target_ms: 0.0010260893
target_window: device

## 1. Problem contract (Math Spec)

- Interface — `run(hidden_states, weight, output)` writes the preallocated `output`. For batch size `B` and row width `H`, `hidden_states` and `output` are BF16 `[B, H]` and `weight` is BF16 `[H]`. The last axis is the normalized axis. The starter also handles tensor strides and an empty batch.
- For each row `r`, let `m[r]` be the FP32 mean of the squares of the FP32-converted elements of `hidden_states[r, :]`. Let `s[r] = 1 / sqrt(m[r] + epsilon)`, using the card's fixed epsilon in Worked Example. Each `output[r, c]` is the BF16 conversion of `(FP32(hidden_states[r, c]) * s[r]) * FP32(weight[c])`.

## 2. Decision DAG + phase order

| Phase | Entry decision | Closing row |
|---|---|---|
| M0 — Runnable Triton foundation | `D0.1` (root) | `M0-gate`, after `D0.1` and whole-machine smoke |

## 3. Decision details

### M0 — Runnable Triton foundation

#### D0.1 Fused row-local normalization

- **Action** — Use a single Triton normalization launch per nonempty call, with whole rows owned by a CTA, from the FP32 row statistic through the BF16 destination write. Preserve no-op behavior for an empty batch.
- **Purpose** — Establish a runnable destination-passing path that keeps the statistic local to its row owner and eliminates global partial statistics, extra normalization launches and inter-CTA synchronization. [VERIFY: correctness] for the ABI and numerical contract. The M0 GPU probe verifies launch structure.
- **Trigger condition** — First student delivery. Use the starter's exact-row tile for aligned contiguous tensors and its padded stride-aware row tile when the dense layout or alignment predicate fails. Apply the same dispatch rule across the card's batch axis. The concrete starting parameters are in Worked Example [ESTIMATE, selected from the supplied Triton paths].
- **Cost** — Each CTA keeps its assigned rows' activation values live across the local FP32 reduction and through output scaling. Each FP32 row statistic lives from reduction through the last scaling use. Weight tiles are shared logically across rows and consumed by the epilogue. The dense path may leave an inactive row slot in the final CTA, and the stride-aware path masks its padded columns. Thread roles are symmetric. Leave register allocation and any intra-CTA reduction scratch to Triton. There are no explicit shared exchange buffers or global workspace. Intermediate MMA consumption-path ledger — none. There is no in-flight MMA schedule. [SYNC: none] [GATHER: none] [PHASE: none].
- **Depends on** — None. The destination-passing ABI and whole-row topology are the foundation to freeze at M0.

#### M0 Gate (`M0-gate`)

- [ ] **Prerequisite — whole-machine smoke.** On the delivery tree, run the actual `run` entry through the driver GPU probe at every real workload shape. Also exercise the stride-aware route at a card shape with strided tensors. Each selected kernel must lower and complete its launch, with synchronization before the driver-recorded `PROBE PASS max_diff=n/a`. Numerical comparison belongs to the gate.
- [ ] **Correctness** [VERIFY: correctness]. Submit `M0-gate` alone for the frozen evaluator. Require PASS across the full workload group using §5. Keep passing official B200 validation as the grading requirement.
- [ ] **Architecture conformance and mechanism-verification line.** Use a driver-recorded GPU probe on the same delivery tree to capture the actual CUDA device activity of an isolated call for each official workload and the stride-aware smoke case. Require `kernel_count == 1` and zero separate device copy or memset activities per nonempty call [ESTIMATE, analytically derived from the starter's one-launch destination-passing dataflow]. Check the observed grid and block against Worked Example so the probe distinguishes the Triton row-owner mapping from a native split-row route or a staged implementation. Record the activities and observed geometry with the probe job. Capture allocations and warmup outside the measured call. A missing device trace or a topology mismatch leaves the line open even when numerical correctness passes.

## 4. Known dead ends

| Entry | Evidence |
|---|---|
| None | The student status ledger is empty. Iteration 0 ended EXHAUSTED with the milestone absent, before correctness or timing. |

## 5. Global correctness / performance gate

- Correctness — require the frozen SOL-ExecBench verdict on each workload. Use finite outputs of the declared dtype and shape, with the evaluator's elementwise absolute and relative bound and required matched ratio in Worked Example.
- Performance — use the full workload group's `cupti_kernel_span` device geometric mean for the stop line in §0. Record the timing basis and workload coverage. A missing timing activity leaves that workload unmeasured. M0 closes on its smoke, correctness and mechanism checklist. Its reported latency establishes the first performance reading.

## 6. Rules

- Deliver at any granularity consistent with dependencies. In the build phase, compile and run the local contract probe as needed. The driver records these substeps as NEUTRAL. Submit the gate separately. Once green, use one whole-machine reading per delivery or the driver's same-tree reading reuse. Keep improvements subject to measurement noise and revert clear independent regressions. For bundled deliveries, join decision IDs with `+`, state shared resource budgets and knobs, and attribute the reading or revert to the bundle.
- Obtain a whole-machine smoke after mounting each high-risk runtime mechanism. If the same bundle FAILs twice in a row, unbundle before retrying. Record a temporary fallback as `[PLACEHOLDER: <decision> → <intended form>]` and its restoration as `[RESTORED: <decision>]`. Clear the placeholder ledger before submitting the gate. Freeze the delivered signature and topology at M0.
- Gate rulings
  - **PASS** — record the mechanism and result on one line with `[MEASURED, job N]`.
  - **N/A** — remove a line only when its structural inapplicability first becomes known at runtime.
  - **DEFERRED** — for eligible performance lines, require measured reference reachability in the same resource envelope, measured lack of response to local levers with a mechanism explanation, and a named later gate whose mechanism can falsify the attribution. Resolve every deferred line by the final gate.
  - **INFEASIBLE** — compare metrics against the reference and document the measured resource bound. Stop only through a meta diagnosis of `INFEASIBLE` with a verified blocked reachability check above the driver's disproof threshold.
- Mark GPU and frozen-board readings `[MEASURED]` with their job or artifact. Mark analytic projections and unmeasured topology choices `[ESTIMATE]` with their basis.
- L0 and provenance — allowed sources are the current workspace's starter and harness, this milestone, the approved `hw_kb/` and the prior/public material explicitly allowed in the agent prompt. Other branches, the original optimized reference and equivalent implementations outside the permitted inputs are forbidden to the student. Online code may be read under the run's source rules, and its mechanism may be independently described and certified. Copying online code into a milestone, KB or probe voids the delivery. The harness checks forbidden access and rejects violations. The milestone carries decisions and interface contracts only.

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

Fixed card inputs [MEASURED, `eval/leaderboard/problem.json`, frozen workload definitions]. `H = 1536` and `epsilon = 1e-6` for every row.

| Workload | `B` |
|---|---:|
| wl0 | 7 |
| wl1 | 1 |
| wl2 | 32 |
| wl3 | 18 |
| wl4 | 539 |
| wl5 | 14521 |
| wl6 | 11949 |
| wl7 | 64 |

| D0.1 regime [ESTIMATE, parameters from `prior/submission.py`] | Row tile and launch geometry |
|---|---|
| Contiguous `hidden_states`, `weight` and `output`, with all pointers aligned to 16 bytes | 2 independent rows per CTA with 3 column stripes of 512 elements per row. Grid x `ceil(B / 2)`, block x 64 (2 warps). Mask out any final batch tail. |
| Strided or unaligned | 1 row per CTA, with a padded width of 2048. Grid x `B`, block x 128 (4 warps). Exclude padded lanes from the sum and store. Divide the sum by the real row width. |

The frozen evaluator's bound is `abs_error <= 0.01 + 0.01 * abs(reference)` on at least `0.99` of elements per check [MEASURED, frozen `eval/leaderboard.py` SOL tolerance configuration].
