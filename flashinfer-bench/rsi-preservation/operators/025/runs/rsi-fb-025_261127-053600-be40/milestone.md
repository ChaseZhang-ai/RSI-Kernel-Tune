# rsi-fb-025 milestone

## 0. Problem statement and target

- Operator: RMS normalization and per-column weight scaling of independent BF16 rows. Scope and the frozen workload group are in **Worked Example**.
- Timing baseline: the board's SOL-ExecBench `T_b`, **[MEASURED] 0.014883222483670928 ms** B200 device geomean (`arch_baseline.json`, archived board records in `eval/leaderboard/problem.json`). Use this archive for timing and scoring. Use the active Triton delivery and its local GPU launch records as architecture evidence. The eager definition in the card is the untimed numeric golden. Use the frozen `gpu_entry.sh` and `eval/leaderboard.py` for judging and the card's `eval/ncu_run.py` for optional local profiling.
- Hardware: local GB300, SM103, graphics 1500 MHz and memory 3996 MHz [MEASURED, job 1795758189]. The official profile specifies B200, SM100/SM100a (148 SMs), fbtriton 3.7.1 and PyTorch 2.9.0 (`prior/HARDWARE.md`). The board hardware envelope specifies 8 TB/s peak HBM bandwidth (`agent/student.md`). The math has zero MMA FLOPs, so tensor-core throughput is immaterial here. Compile portable Triton source for the queried device, and record the stock SM100 compatibility check separately from official B200 validation.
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
| M0 | `D0.1 → D0.2` | `M0-gate`, on its own row, before any M1 work |

D0.1 supplies the runnable Triton delivery. D0.2 records its launch and resource topology so the gate can verify that foundation on the delivery tree.

## 3. Decision details

### M0 — fused row RMS normalization

#### D0.1 Fused destination-passing ABI

- **Action**: Deliver a Triton `run` that fuses statistics and scaling in one GPU kernel launch per nonempty call [ESTIMATE, one fused producer of the output], with the caller's tensors on the active stream.
- **Purpose**: Keep the row statistic private to its producing program and remove cross-kernel workspace, allocation and handoff from the call.
- **Trigger condition**: The card requires an output-only destination and all operands needed by a row are directly accessible from the invocation.
- **Cost**: The work of finishing a row or output slice stays inside its owning program. Empty batches retain the prior's no-launch behavior.
- **Depends on**: —.
- [VERIFY: ncu-direct] Read the per-call GPU launch count with CUPTI or explicit profiling.

#### D0.2 Verify the row and output-slice topology

- **Action**: Record the active delivery's program ownership, dispatch regimes and CTA-local resource contract, then verify them on that tree at M0-gate.
- **Purpose**: Preserve the fused launch and full-row statistic while using disjoint output owners to expose parallel work for small batches.
- **Trigger condition**: D0.1 has a correctness KEEP and M0 lacks a topology certificate. Select the packed route only if all caller tensors meet the contiguous-layout and alignment predicates in **Worked Example**. The stride-aware route uses actual element strides and one owner per row.
- **Cost**: Each output partition independently computes the full-row FP32 statistic, replicating the input work across partition CTAs. Each owner writes only its equal-width output slice. All warps in a CTA cooperate on that row; the grid is nonpersistent and requires no per-SM allocations.
- **Depends on**: ⇐ D0.1.
- [VERIFY: ncu-direct] Report actual GPU launch count, grid and block dimensions and compiler or profiler resource readings per dispatch variant. The existing D0.1 tree is eligible for a notes-only D0.2 delivery when its topology matches. A mismatch falsifies conformance and leaves M0 open.
- [SYNC: none] Inter-warp communication is confined to the compiler-managed CTA-local scalar reduction. [GATHER: none] Each route uses affine row and column addressing. [PHASE: none] All warps cooperate on the same row statistic.
- **Intermediate consumption-path ledger**. None. The operator has no MMA-to-MMA operand, tensor memory or cross-kernel intermediate. The shared-memory inventory is compiler-managed scalar reduction exchange inside each CTA. Its write and read are scalar partials exchanged during the reduction, with no tile staging, operator-managed scratch or asynchronous supply.
- **Issue order and live set** [ESTIMATE, from the active Triton dataflow]. The packed owner may load its weight slice ahead of reduction. The owned activation and weight stay live through reduction. Peer activations are transient inputs to FP32 partial sums. The CTA reduces those partials before scaling its owned columns. The stride-aware route keeps the full-row activation and weight fragments through the same statistic-to-epilogue dependency. The final BF16 conversion ends the FP32 result lifetime. For a packed slice, budget up to five logical words per lane-local packed slot during accumulation for the owned activation, weight, peer input and two FP32 partials, plus scalar and address state [ESTIMATE, logical fragments rather than allocated registers]. For the stride-aware reduction, budget up to three FP32 words per lane-local column for activation, weight and square/reduction state, plus scalar and address state [ESTIMATE]. If spills appear, first shorten transient and conversion lifetimes, then restrict epilogue liveness to owned columns. Continued spills falsify the live-set budget and require a measured report to meta.

### M0 Gate — M0-gate

- [ ] **Prerequisite — whole-machine smoke certificate**. Obtain driver-recorded `PROBE PASS max_diff=n/a` for the same delivery tree before submitting M0-gate. Invoke the real DPS entry at all frozen workload shapes and synchronize. Include an empty batch and stride-aware controls for noncontiguous and contiguous misaligned tensors at a real width. Check launch completion in this smoke.
- [ ] **Correctness** [VERIFY: correctness]. Require board-protocol PASS across the full group per §5. The standalone gate row may use the same tree's whole-machine KEEP per §6.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct]. Use CUPTI kernel activity or an explicit GPU launch-record probe. For a single isolated DPS call in each dispatch regime and each stride-aware control, require `kernel_count = 1`, `grid = (R,P,1)` and `block = (32 × W,1,1)` [ESTIMATE, fused per-call row/slice mapping and hardware warp width]. For an empty call require zero launches [ESTIMATE, empty dispatch]. Read the kernel variant, count and dimensions from actual launch records and compare them to **Worked Example**. This detects extra launches, wrong route selection and wrong CTA geometry. Record the measurements and job IDs before closing the gate. The active small-batch trace anchors one row of this check.
- [ ] **Resource conformance** [VERIFY: ncu-direct]. Record shared bytes and register/spill metadata for each GPU-compiled variant and check the B200 limits in `prior/HARDWARE.md`. Require zero local spill load/store sectors or a compiler report of zero spills [ESTIMATE, CTA-local activation and scalar reduction design]. Report compiler-managed shared memory against the reduction-only inventory. The active small-batch observation is in **Worked Example**.
- [ ] **Gate ruling**. A correctness PASS alone leaves M0 open. Close the standalone gate before M1 using the rulings below.

| Ruling | Required evidence or action |
|---|---|
| PASS | Record one line per passing item with its measured result and job ID. |
| N/A | Remove a line only when a structural inapplicability is discovered at runtime and record the reason. |
| DEFERRED | Requires measured same-envelope reference reachability, measured nonresponse inside the current phase with a mechanism explanation, and a named later gate with a falsifiable receiving change. Correctness and topology conformance must close at M0. |
| INFEASIBLE | Provide the metric-by-metric comparison and reachability counter-proof in §6. Refer any unresolved final-gate line to meta with its evidence. |

## 4. Known dead ends

None recorded for the active run.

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

**Active M0 tile and dispatch parameters** [ESTIMATE, transcribed from the D0.1 delivery's launch configuration in `kernel.py`]. `R` is the row count, `P` is output partitions per row and `W` is warps per CTA. Each nonempty CTA reduces all 4096 columns and writes `4096/P` contiguous logical columns. The packed route requires contiguous input, weight and output with each data pointer aligned to 16 bytes. Apply the stride-aware regime when this predicate fails. The starting compiler stage setting is 1 across the variants. An empty batch returns before route selection.

| Regime | Predicate | `P` | `W` | Owned width | Threads |
|---|---|---:|---:|---:|---:|
| Singleton | Packed eligible, `R = 1` | 8 | 4 | 512 | 128 |
| Small | Packed eligible, `1 < R ≤ 79` | 2 | 8 | 2048 | 256 |
| Medium | Packed eligible, `79 < R < 4096` | 1 | 8 | 4096 | 256 |
| Large | Packed eligible, `R ≥ 4096` | 1 | 4 | 4096 | 128 |
| Stride-aware | Packed ineligible, `R > 0` | 1 | 4 | 4096 | 128 |

**Active-run revalidation**. The earlier draft's partition counts agree with the active source where their regimes overlap. The active singleton and small configurations use 4 and 8 warps, respectively. The medium range is a distinct 8-warp packed route. The large and stride-aware routes use 4 warps. The source also establishes the 16-byte alignment check [ESTIMATE, launch configuration and dispatch inspected on the D0.1 tree].

- [MEASURED, job 1795758288] On locked GB300, `wl0` used the packed kernel with grid `(7,2,1)`, block `(256,1,1)`, 32 B/CTA dynamic and 0 B/CTA static shared memory, and zero local load/store sectors. The profile's eight activity records are repeated calls to the same launch. This evidence covers the small regime.
- [MEASURED, job 1795758189] The same D0.1 tree passed all 14 frozen workloads on locked GB300. The device geomean was 0.0068 ms in the `cupti_kernel_span` window. The dispatch table combines source-derived predicates with the measured small-batch anchor. The M0 certificate supplies the remaining launch and resource readings.
