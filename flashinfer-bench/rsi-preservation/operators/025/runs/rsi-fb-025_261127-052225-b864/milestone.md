# rsi-fb-025 milestone

## 0. Problem statement and target

- Operator: RMS normalization and per-column weight scaling of independent BF16 rows. Scope and the frozen workload group are in **Worked Example**.
- Architecture reference and scoring baseline: the board's SOL-ExecBench `T_b`, **[MEASURED] 0.014883222483670928 ms** B200 device geomean (`arch_baseline.json`, archived board records in `eval/leaderboard/problem.json`). The board publishes the timing baseline and this archive has no reference NCU signature or separate timed library baseline. The eager definition in the card is the untimed numeric golden. Use the frozen `gpu_entry.sh` and `eval/leaderboard.py` for judging and the card's `eval/ncu_run.py` for optional local profiling.
- Hardware: local GB300, SM103 (152 SMs), graphics 1500 MHz and memory 3996 MHz [MEASURED, run context and clock readback in job 1795757135]. The official profile specifies B200, SM100/SM100a (148 SMs), fbtriton 3.7.1 and PyTorch 2.9.0 (`prior/HARDWARE.md`). The board hardware envelope specifies 8 TB/s peak HBM bandwidth (`agent/student.md`). The math has zero MMA FLOPs, so tensor-core throughput is immaterial here. Compile portable Triton source for the queried device, and record the stock SM100 compatibility check separately from official B200 validation.
- The run governor sets the equivalence threshold for the full-group single-call device window. It implies a baseline/target ratio of approximately 7.408 [ESTIMATE, arithmetic from the archived baseline and configured threshold].
- target_ms: 0.0020090193
- target_window: device

## 1. Problem contract (Math Spec)

- `run(hidden_states, weight, output)` is destination-passing. `hidden_states` and `output` are BF16 row-major matrices of logical shape `(R, H)`. `weight` is a BF16 vector of length `H` shared by all rows. The caller supplies output storage. Preserve input values and write the supplied output in place.
- Let `x_rc` and `w_c` denote the input and weight values viewed in FP32. The result for row `r` and column `c` is `BF16((x_rc * rsqrt(mean_j(x_rj²) + ε)) * w_c)`. The mean covers all `H` columns of that row, even where output ownership is partitioned. The definition fixes `ε` as listed in **Worked Example**.
- For a mismatch, check row boundaries, the full-row mean denominator, epsilon placement, per-column weight indexing and the final dtype conversion against the golden definition.

## 2. Decision DAG + phase order

| Phase | Construction order | Closing gate |
|---|---|---|
| M0 | `D0.1 → D0.2 → D0.3 → D0.4` | `M0-gate`, on its own row |

M0 delivers the runnable fused architecture. The ABI and FP32 contract determine what each program must produce. Program ownership determines the reduction and storage lifetimes. The prior supplies the partitioned-row and whole-row designs (`prior/submission.py`). The scope of the measured prior footprint is the representative shape in **Worked Example**. M0 uses that prior for design evidence, with unmeasured Triton parameters and derived checks labelled [ESTIMATE].

## 3. Decision details

### M0 — fused row RMS normalization

#### D0.1 Fused destination-passing ABI

- **Action**: Deliver a Triton `run` that fuses statistics and scaling in one GPU kernel launch per nonempty call [ESTIMATE, one fused producer of the output], with the caller's tensors on the active stream.
- **Purpose**: Keep the row statistic private to its producing program and remove cross-kernel workspace, allocation and handoff from the call.
- **Trigger condition**: The card requires an output-only destination and all operands needed by a row are directly accessible from the invocation.
- **Cost**: The work of finishing a row or output slice stays inside its owning program. Empty batches retain the prior's no-launch behavior.
- **Depends on**: —.
- [VERIFY: ncu-direct] Read the per-call GPU launch count with CUPTI or explicit profiling.

#### D0.2 Numeric domain

- **Action**: Keep the square, sum, mean, inverse RMS and two scaling products in FP32, narrowing once to BF16 at the output.
- **Purpose**: Preserve the definition's precision and operation order on the full set of columns.
- **Trigger condition**: The FP32 golden defines the statistic and scaling before BF16 output rounding.
- **Cost**: FP32 reduction values and the inverse occupy registers. The destination carries only BF16.
- **Depends on**: ⇐ D0.1.
- [VERIFY: correctness] The frozen evaluator judges the resulting tensor against the golden.

#### D0.3 Full-row reduction tile with disjoint output ownership

- **Action**: Map a Triton program to a row and an output partition, with a full-row reduction tile and an exclusive, equal-width contiguous output slice.
- **Purpose**: Supply additional CTAs for small row counts while allowing a single owner per row where the row grid supplies parallel work.
- **Trigger condition**: Choose partition count `P` and cooperating warps `W` by the row-count regimes in **Worked Example**. For the stride-aware route, use the actual tensor strides and the whole-row regime. A positive row count always maps to a grid of `(R,P,1)` [ESTIMATE, row and partition axes].
- **Cost**: A row's activation reads and statistic computation repeat `P` times. Output and corresponding weight columns have one owner per row. All warps in a program cooperate on the same row and there are no dedicated supply warps.
- **Depends on**: ⇐ D0.2.
- [VERIFY: ncu-direct] Check grid and block dimensions using a launch record. Partitioned programs each reduce all `H` columns and have no cross-CTA dependencies.
- [GATHER: none] Row, weight and destination addresses are affine in row/column coordinates and tensor strides.

#### D0.4 Register residence and reduction exchange

- **Action**: Keep the activation tile local to the program through the FP32 statistic reduction and use the program's statistic to finish its owned output columns.
- **Purpose**: Limit staging to the scalar reduction exchange and reuse the activations loaded for the statistic in the output epilogue.
- **Trigger condition**: Each program requires the full-row sum of squares and scales only its owned output slice.
- **Cost**: The reduction live set contains the activation fragment and FP32 square/partial values. The epilogue live set contains the owned activation/weight fragments and the scalar inverse. In-flight asynchronous supply, tensor memory and operator-managed scratch are absent from this topology.
- **Depends on**: ⇐ D0.3.
- [VERIFY: ncu-direct] Use measured local load/store sectors or the compiled kernel's spill report to check register pressure. Use compiled shared-memory allocation as diagnostic evidence for the reduction exchange.
- [SYNC: none] The only inter-warp exchange is the compiler-managed CTA-local scalar reduction among cooperating warps. [PHASE: none] There are no mutually pipelined consumer warpgroups.
- **Intermediate consumption-path ledger**: none. There is no MMA producer/consumer pair. **Shared-memory inventory**: no operator-managed buffers or operand exchange atoms. Compiler-managed scalar partials may be exchanged only within the CTA during the row reduction.
- **Issue order and live-set budget** [ESTIMATE, derived from the fused row data flow]: activation tile and FP32 square/reduction values first, then the owned columns and weight values for scaling, then BF16 output. With `q = ceil(H / block_size)`, budget activation plus square values as at most two fragments of `q` words per lane under an even distribution, plus row scalar and address state. This is a logical working-set budget. Consume square/partial state before the epilogue and end the FP32 output live range at conversion. On measured spills, first shorten temporary lifetimes and then confine weight/result liveness to owned columns. Continued spills falsify this resource assumption and go back to meta with the reading.

### M0 Gate — M0-gate

- [ ] **Prerequisite — whole-machine smoke certificate**. Before submitting this gate row, obtain driver-recorded `PROBE PASS max_diff=n/a` for the delivery tree launching the real DPS entry at the frozen shapes and synchronizing successfully. Exercise every dispatch regime and all kernel variants used by the delivery. The smoke checks launch completion.
- [ ] **Correctness** [VERIFY: correctness]. The standalone gate row runs the frozen evaluator. Require board-protocol PASS across the whole group per §5.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct]. Check the fused row/slice launch footprint for every dispatch regime on the same tree. Require `kernel_count = 1`, `grid = (R,P,1)` and `block_size = 32 × W` [ESTIMATE, single fused launch, one program per row/slice and hardware warp width]. CUPTI kernel activity or a GPU probe reading actual launch records can establish these when the automatic NCU path is off. The measured seed anchor for the partitioned representative is in **Worked Example**. Record the launch count and dimensions before issuing the probe verdict. This detects extra statistics launches and loss of the prescribed row/slice mapping.
- [ ] **Resource conformance** [VERIFY: ncu-direct]. Require zero spill load/store sectors or a compiler report of zero spills on the GPU-compiled variants [ESTIMATE, local activation and scalar reduction design, with the representative seed spill reading in **Worked Example**]. Attach the observation to the gate. If it misses after temporary lifetimes have been shortened, report the failed resource assumption to meta.
- [ ] **Gate ruling**. A correctness PASS with a missing mechanism reading leaves M0 open. Apply the following four states to the applicable lines.

| Ruling | Required evidence or action |
|---|---|
| PASS | Record one line per passing item with its measured result and job ID. |
| N/A | Remove a line only when a structural inapplicability is discovered at runtime and record the reason. |
| DEFERRED | Requires measured same-envelope reference reachability, measured nonresponse inside the current phase with a mechanism explanation, and a named later gate with a falsifiable receiving change. M0 has no receiving gate in this version. Correctness and structural completion are rigid. |
| INFEASIBLE | Provide the metric-by-metric reference comparison and reachability counter-proof in §6. The final gate must close every applicable line or refer the unresolved line to meta with its evidence. |

## 4. Known dead ends

None recorded. The student trajectory is empty. The iteration-zero exit recorded in the run log was a missing milestone, so it provides no failed kernel decision.

## 5. Global correctness / performance gate

- **Correctness**: take the frozen SOL-ExecBench verdict on each workload. The card uses finite-value and shape/dtype checks, rejects a zero output against a nonzero expected output, and requires a matched ratio of at least 0.99 under `|error| ≤ 0.01 + 0.01 × |golden|` (frozen specification, `eval/leaderboard.py` `SOL_TOLERANCE_DEFAULTS`). The board's own verdict is authoritative.
- **Performance**: report the single-call, cold-L2 CUPTI kernel span (`cupti_kernel_span`) and the geometric mean across the frozen group. Compare that geomean to the §0 run-wide threshold. M0 closes on correctness, architecture and mechanism. Report absent timed activity with the affected workload and timer basis. Use local locked readings for comparison and official B200 evaluation for the score.
- **Health checks**: extra launches point to fusion or dispatch. Wrong grid or block dimensions point to the regime and launch mapping. Spill sectors point to live-range pressure. Local NCU measurements are advisory outside the stated M0 predicates. A missing reference NCU signature gives no basis for reference bands on bandwidth or stalls.

## 6. Rules

- **Delivery granularity**. A delivery can carry one decision or a dependency-ready bundle. Inside the build phase record compilation and local probe self-checks and keep the checkpoint as NEUTRAL. Submit `M0-gate` as a standalone acceptance row. After first correctness PASS use the whole-machine result for each code delivery and retain an existing same-tree KEEP reading for a notes-only gate.
- **Bundle ledger**. Join bundled IDs with `+` and record shared tile, register and synchronization budgets. One measurement and verdict belong to the bundle. Record a REVERT against the composite ID. Unbundle for member attribution and require a changed precondition before retrying a rejected combination unchanged.
- **Failure response**. Smoke-test each newly mounted launch-sensitive mechanism separately. If the same bundle FAILs whole-machine twice in a row, split it before retrying. If a temporary conservative form is needed after that trigger, use the `[PLACEHOLDER: D<x>.<y> → <real form>]` ledger and clear it with `[RESTORED: D<x>.<y>]` before gate acceptance.
- **Freeze**. Keep the DPS signature and the M0 topology fixed after closing the gate. Follow the decision DAG for additional deliveries.
- **Provenance**. Label GPU and reference readings [MEASURED] and derivations [ESTIMATE], with their sources. Cite actual GPU job IDs when reporting probe/eval results. The frozen card supplies the API, numeric constants and tolerances, and the governor supplies the run threshold.
- **Anti-plagiarism**. Allowed reads are the current workspace, its frozen card and authorized `prior/`, the assigned `hw_kb/triton/sm100/` tree and public material as allowed by the run. Keep hidden oracle sources, other branches and forbidden reference paths outside this read set. The prior manifest records an unknown license for the seed, so use its design decisions as evidence. Code seen online cannot be copied into the milestone, KB or probes. Use original descriptions and GPU certification for KB mechanisms. Reject deliveries that copy a forbidden implementation or edit the protected evaluation harness.
- **INFEASIBLE**. Give a metric-by-metric comparison with the reference and the measured attempts before referring the line to meta. The driver stops through the meta diagnosis `cause_class: INFEASIBLE` only with a BLOCKED reachability counter-proof satisfying `floor_opt > target × 1.20` (POLICY §3 and template A.6). Leave an OPEN result with meta for diagnosis.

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

**Frozen card shape and constants** (`eval/leaderboard/problem.json`): `H = 4096`, `ε = 1e-5`, BF16 inputs and output. The table lists the complete score group in order.

| Workload | Rows `R` | Workload | Rows `R` |
|---|---:|---|---:|
| wl0 | 7 | wl7 | 16 |
| wl1 | 1 | wl8 | 10827 |
| wl2 | 34 | wl9 | 8804 |
| wl3 | 170 | wl10 | 63 |
| wl4 | 14418 | wl11 | 79 |
| wl5 | 11832 | wl12 | 14509 |
| wl6 | 64 | wl13 | 15 |

**M0 tile and dispatch parameters** [ESTIMATE, design values based on `prior/submission.py`]. Each CTA reduces 4096 columns, outputs `4096/P` columns, and uses `32 × W` threads. The whole-row launch uses the prior's portable Triton warp count. Select the strided route for noncontiguous views, and use the contiguous regimes for the frozen card. An empty batch launches nothing.

| Regime | Predicate | `P` | `W` | Owned width | Threads |
|---|---|---:|---:|---:|---:|
| Singleton row | Contiguous and `R = 1` | 8 | 8 | 512 | 256 |
| Small batch | Contiguous and `1 < R ≤ 79` | 2 | 16 | 2048 | 512 |
| Remaining or stride-aware | `R > 79` or a noncontiguous view, with `R > 0` | 1 | 4 | 4096 | 128 |

**Seed anchor** [MEASURED, job 1795757135, `wl0`, locked GB300, `.jobs/1795757135/log.txt`]: each profiled seed call used a grid of `(7,2,1)`, a block of 512 threads, 256 B/CTA static shared memory, 0 local load/store sectors and 0% tensor activity. Those readings cover the seed at this representative workload. The board baseline archive has timing only, and the other regime dimensions above are derived M0 expectations.
