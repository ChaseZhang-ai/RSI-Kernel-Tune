# rsi-fb-024 milestone

## 0. Problem statement and target

- The operator is destination-passing RMS normalization over the hidden dimension, with one read-only weight vector broadcast across rows. The fixed workload table is in the Worked Example.
- The eager FP32 definition in `eval/leaderboard/problem.json` supplies numerical truth and a launch-count comparison. Run the judge through the unchanged `eval/bench.py --mode all` and card runner. `eval/ncu_run.py` is the representative profiler entry point. The frozen board baseline supplies the timing comparison.
- [MEASURED, `arch_baseline.json`] The official B200 scoring baseline is a group geometric mean of 0.009170267872262413 ms in the CUPTI device span. The baseline contains timing, with the reference launch footprint to be read in the M0 probe.
- The overall target is below the board's baseline in the same device window. The exact stop threshold comes from the run's governor policy.
- [MEASURED, `prior/baseline-b200.json`] The archived public leader's official SOL is 0.815575. The archived prior submissions have incomplete official timing coverage, so compare the M0 tree to that score only once it has its own full official B200 evaluation.
- B200 SM100/SM100a is the grading target. Use local GB300 SM103 for correctness and directional evidence under the locked card runner. Apply the B200 envelope in `prior/HARDWARE.md` to every build, and cross-check the export for SM100.

target_ms: 0.0012134203
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Dtype and access |
|---|---|---|
| `hidden_states` | `[B, H]` | BF16 CUDA input, with the caller's row and column strides |
| `weight` | `[H]` | BF16 CUDA input, with the caller's stride |
| `output` | `[B, H]` | BF16 caller-allocated CUDA destination, with the caller's row and column strides |

- The frozen interface `run(hidden_states, weight, output)` writes the entire logical destination on the active stream. Inputs are read-only. An empty batch is a no-op, as in the starter.
- For row \(r\), let \(a_{r,c}\) be the FP32 value of `hidden_states[r,c]` and \(w_c\) the FP32 value of `weight[c]`. The row mean square is \(m_r = \sum_c a_{r,c}^2 / H\). The output at \((r,c)\) is the BF16 conversion of \((a_{r,c}/\sqrt{m_r+\varepsilon})w_c\). Epsilon is fixed by the card and is listed in the Worked Example.
- Check the reduction axis, denominator, epsilon placement, weight broadcast, destination strides, and final BF16 conversion when the numerical gate misses.

## 2. Decision DAG + phase order

- **M0 — First runnable Triton delivery.** Establish the fused row computation and precision contract, then connect the public entry to its CTA mapping for the entire card.
- **Order** `D0.1 → D0.2 → D0.3 → M0-gate`. Sub-steps have build self-checks. The close is a separate gate row.
- **Reference anchors.** The timing anchor is the official `T_b` group baseline in §0 and the Worked Example. The eager definition materializes separate tensor operations, while the supplied Triton path is fused by source inspection. Capture actual eager and candidate launch counts with the same GPU activity collector for the M0 mechanism comparison.

## 3. Decision details

### D0.1 Fused full-row computation

- **Action** — Use the supplied starter's strided `@triton.jit` full-row path as the fused RMSNorm computation, with FP32 reduction and scaling and BF16 destination conversion.
- **Purpose** — Keep the input row local through its FP32 statistic and application, then write the destination directly, avoiding an inter-kernel statistic or normalized tensor.
- **Trigger condition** — The row statistic depends on the full hidden dimension and the weight is shared across rows. The supplied path implements both with the frozen destination-passing interface.
- **Cost** — The row values remain live across the reduction. The reduction may need compiler-managed intra-CTA scratch. Use compiler-default allocation within the B200 envelope.
- **Depends on** — None.
- [VERIFY: correctness] For the build self-check, lower and launch the row specialization on a real card extent using the caller's strides.
- **Intermediate consumption-path ledger** — None for inter-kernel intermediates and MMA operands. The CTA owns any compiler-managed reduction scratch, whose lifetime is confined to the reduction. The path has no explicit staging buffers or tensor-memory allocation.

### D0.2 Public Triton dispatch and row ownership

- **Action** — Route all nonempty calls through the starter's fused Triton row path, using the caller's strides, one CTA per row, and the starter's Triton launch geometry recorded in the Worked Example.
- **Purpose** — Give every row exclusive destination ownership with a uniform Triton execution path across the workload set.
- **Trigger condition** — The selected language is Triton, and the card's rows are independent with a complete statistic computable inside each CTA. The existing `run` selects native fast paths for aligned inputs, so the public aligned case must exercise the Triton path as well.
- **Cost** — [ESTIMATE] The CTA-per-row grid exposes limited parallelism when the batch is smaller than the device's SM count. Large batches must move the full input and output, and compiled register and scratch usage may limit residency. Test the launch geometry and resource envelope on GB300. Only an official B200 run can price its latency and SOL.
- **Depends on** — ⇐ D0.1
- [VERIFY: ncu-direct] For the build self-check, compare the launch geometry and compiled resource metadata with the Worked Example and B200 envelope.
- [SYNC: none] The CTA's warps cooperate on a reduction within a single role.
- [GATHER: none] Input, weight and output addressing is affine in the logical coordinates.
- [PHASE: none] Each CTA owns a single independent row reduction.

### D0.3 Fused row issue order and register budget

- **Action** — Capture the operand issue order, reduction-to-scaling dependency and segmented live-register budget of the delivered fused row specialization in a GPU contract probe.
- **Purpose** — Verify that weight loads overlap the row reduction within the register budget and that the completed statistic supplies the scale for every output fragment.
- **Trigger condition** — The public Triton path launches with the D0.1 row values carried across the CTA reduction and the independent weight used by the output scaling.
- **Cost** — The reduction overlaps live row and weight fragments. Use the per-segment non-accumulator caps in the Worked Example and compiler-default allocation within the B200 envelope. On a cap miss, shorten addressing or conversion temporary lifetimes, then retire consumed fragments earlier within the same schedule. A persistent cap miss or spill falsifies the budget.
- **Depends on** — ⇐ D0.1, D0.2
- **Operand issue and live-set contract** — Record the following from the compiled kernel that actually ran. Issue order refers to the compiled instruction order within the CTA's kernel.

| Segment | Required issue or dependency relation | Fragments allowed to coexist |
|---|---|---|
| A. Entry to first cross-lane reduction exchange | Issue the row-operand loads before the weight-operand loads. The row operand feeds the thread-local sum of squares. Weight issue may begin during thread-local work. | Row fragments, any early weight fragments, FP32 square and reduction partials, and addressing and conversion temporaries. |
| B. First cross-lane exchange to inverse RMS | Issue weight loads during the cross-lane reduction and finish weight issue before the inverse RMS. Carry the full CTA sum through the mean and epsilon adjustment to the inverse RMS. | Retained row fragments, arriving or resident weight fragments, reduction partials and the completed sum, and address and exchange temporaries. |
| C. Inverse RMS through destination stores | Derive each output fragment's scale from the completed reduction via the inverse RMS. Consume the weight in the output multiply and end each FP32 output fragment's live range at its BF16 conversion. | Inverse RMS, remaining row and weight fragments, scaling and conversion temporaries, packed BF16 fragments awaiting stores, and destination addresses. |

- [VERIFY: correctness] Use `PROBE_REQUEST: notes/<name>.py` to launch and synchronize the public entry on the representative card workload and the nonunit-stride fixture in the Worked Example using nonconstant inputs and weights. Check the destination against §1 with the card tolerances. For each launch, use that specialization's compiled artifact to record row and weight load order, trace the completed reduction through the inverse RMS to the scaling consumers, and report coexisting fragments and peak live GPR words for each segment. Check all three rows of the contract, the caps and zero spills before emitting the GPU probe verdict. Record the compiled order and liveness as report evidence.

### M0-gate

- [ ] **Entry prerequisite.** Obtain a whole-machine smoke certificate on the delivered tree using `PROBE_REQUEST: notes/<name>.py`. Exercise the public entry for every real card workload, synchronize after each launch and require the driver's `PROBE PASS max_diff=n/a` with the exercised workloads logged. Numerical judgment belongs to the closing eval.
- [ ] [VERIFY: correctness] Run the full unchanged card gate on the delivered tree. Every workload must pass the definition judge and the card's integrity checks.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] [ESTIMATE, launch bound taken from the starter's fused Triton path] Each nonempty card call has exactly one GPU kernel activity and zero device copy or memset activities within the isolated call. Use the card's CUPTI/Torch profiler activity collector with memory activities included in a GPU probe. Warm up first and keep setup outside each trace. Record the candidate count for each workload and the eager definition count for the representative workload using the same collector. The expected direction is fewer launches than the eager definition, with the candidate count fixed at one. An extra activity falsifies the fused execution boundary even when correctness passes.
- [ ] [VERIFY: ncu-direct] [ESTIMATE, geometry taken from the starter's Triton launch] The traced grid is one CTA per logical row, with the CTA size in the Worked Example. Use NCU or a GPU launch trace for the grid, and the launch record or compiled metadata for the CTA size. A geometry mismatch falsifies the row-ownership mapping. Check compiled register and shared-memory usage against the B200 envelope.
- [ ] **D0.3 probe verdict.** Require the driver's `PROBE PASS` on the delivered tree with the measured numerical difference and the segment report for both specializations. A missing dependency, a load-order or live-set mismatch, a cap overrun or a spill fails the contract even if whole-card correctness passes.
- **Close.** Submit `M0-gate` separately. Record the device geometric mean alongside the frozen baseline and the target. M0 closure is based on correctness, the launch predicates and the D0.3 probe verdict. The overall target is evaluated independently.
- **Four-state ruling per line.** Record PASS in one line with [MEASURED, job] evidence. Use N/A only for a line found structurally inapplicable at runtime and remove that line. DEFERRED requires the reference meeting the metric within the same envelope, measured local nonresponse with its mechanism explanation, and a named planned receiving gate with a falsification test. Correctness and structural predicates are rigid. M0 is the final gate in this graph and must settle all lines. For INFEASIBLE use §6.

## 4. Known dead ends

None recorded. The log stopped at milestone lookup before any student evaluation.

## 5. Global correctness / performance gate

- **Correctness.** Require the SOL-ExecBench verdict on the whole group. [ESTIMATE, exact judge configuration from `eval/leaderboard.py`] The defaults used by these workloads are `atol = rtol = 0.01` and a matched fraction of at least `0.99` for the bound `|out − ref| ≤ atol + rtol × |ref|`. The judge also checks type, dtype, shape, nonfinite values and all-zero output against a nonzero reference.
- **Performance.** Use the geometric mean of the complete set of valid per-workload device spans. Preserve shifted buffers, cold L2, locked clocks, and the board's per-call device activity window. Report times and per-workload SOL against the Worked Example's board anchors. Treat local SOL as directional evidence.
- **Health.** Extra GPU activities route to the dispatch/workspace path, grid discrepancies to row ownership, and numerical misses to the reduction or destination mapping. Inspect compiled resource usage and investigate spills if reported. The required B200 resource ceilings are in `prior/HARDWARE.md`, including shared memory, registers and residency, TMEM and total HBM. For any persistent grid, SM-scaled split count, or per-SM workspace, clamp `FK_TARGET_SMS` to the queried SM count and use the queried count when the override is absent.

## 6. Rules

- Deliver any dependency-respecting slice per commit. During build, each slice gets a compile and local probe self-check and a NEUTRAL record. After green, record one whole-machine reading per measured tree and reuse the reading on unchanged trees. Submit gate rows separately and freeze the public signature and resource topology once accepted. Work only within the decision graph.
- Measure post-green changes once, retain the performance watermark outside measurement noise, and revert clear independent regressions. For a bundle, join its decision IDs with `+` and record the shared knobs and budgets. Attribute a bundle verdict to the composite ID. Unbundle before a retry unless the original bundle's precondition has changed.
- Mount each new launch-sensitive mechanism separately and obtain a whole-machine smoke certificate after each mount. If the same multi-decision bundle FAILs twice in a row, unbundle it and use a temporary conservative form for the failing mechanism if needed. Track that state with `[PLACEHOLDER: decision → real form]` and clear it with `[RESTORED: decision]` before the gate. Measure independent restorations individually and use the declared step-package channel for a coupled restoration.
- Mark readings [MEASURED, job] and unverified expected values [ESTIMATE], with their sources. Configuration values cite the input that fixes them.
- For L0, read the milestone, workspace starter and card, supplied `prior/` manifest and files, allowed local DSL sources, and the operator-agnostic `hw_kb/`. Use the workspace starter as the starting tree. The mirror's manifest records an unknown license, so obtain a permitting license before importing code from it. Student source access is limited by the card's offline and branch rules. The oracle and equivalent external implementations are forbidden. The driver rejects prohibited source reuse or a harness modification.
- For INFEASIBLE, give a metric-by-metric comparison to the reference and the measured attempts. A metric the reference meets under the same envelope cannot justify that ruling. The driver stops only on a meta diagnosis of `INFEASIBLE` with reachability BLOCKED and a proven floor above the target by the required margin.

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

- [ESTIMATE, exact definition constants from `eval/leaderboard/problem.json`] `H = 2048` and `ε = 1e-6`.
- [ESTIMATE, starting geometry from `kernel.py`'s Triton path] The CTA tile covers one row and all 2048 columns with four warps (128 threads). The grid is `(B, 1, 1)`. The path uses zero explicitly allocated staging or tensor memory. Check any compiler scratch and register use in the GPU job. The thread-count ceiling alone admits at most 16 resident CTAs per B200 SM, with registers and shared memory potentially lowering that bound.
- [ESTIMATE, exact fixture configuration from `notes/m0_row_smoke.py`] The D0.3 nonunit-stride fixture uses the `wl0` extent with hidden-state strides `(2H + 1, 2)`, weight stride `2` and destination strides `(3H + 1, 3)`, in elements.
- [MEASURED, GB300 job 1795758474 and its cached launch cubins] Both D0.3 specializations issue row loads first and overlap weight-load issue with the cross-lane reduction. The table caps the non-accumulator live sets using the observed maximum live GPR words per thread as conservative bounds. Check these caps using the inclusive counts, which also charge reduction accumulators to the bound.

| D0.3 segment | Card live-set cap (32-bit words/thread) | Nonunit-stride live-set cap (32-bit words/thread) |
|---|---:|---:|
| A. Entry to first cross-lane exchange | 26 | 46 |
| B. Cross-lane exchange to inverse RMS | 34 | 53 |
| C. Inverse RMS through stores | 35 | 51 |

- Workload axes are fixed card inputs. Time anchors are [MEASURED, `eval/leaderboard/problem.json` board snapshot], in ms.

| Workload | Batch size `B` | Board `T_b` | Board `T_SOL` |
|---|---:|---:|---:|
| wl0 | 6 | 0.005184 | 0.0004 |
| wl1 | 1 | 0.006272 | 0.0004 |
| wl2 | 34 | 0.0051045 | 0.0004 |
| wl3 | 79 | 0.005088 | 0.0005 |
| wl4 | 16254 | 0.0401125 | 0.0178 |
| wl5 | 12383 | 0.03184 | 0.0136 |
| wl6 | 64 | 0.0050565 | 0.0005 |
