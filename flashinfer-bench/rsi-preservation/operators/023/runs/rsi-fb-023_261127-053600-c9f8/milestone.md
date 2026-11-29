# RMSNorm milestone

## 0. Problem statement and target

- Compute row-wise RMS normalization with a shared per-column scale. The fixed official workloads are in Worked Example and originate in `eval/leaderboard/problem.json`.
- Timing reference is the board's SOL-ExecBench `T_b`. [MEASURED] `arch_baseline.json` gives a B200 group geometric mean of **0.01593172598755206 ms** on `cupti_kernel_span`. The FP32 eager definition in `eval/leaderboard/problem.json` is the correctness judge. `gpu_entry.sh all` runs the frozen `eval/bench.py` card. `eval/ncu_run.py` is the single-workload profiling entry point.
- The run target is the geometric mean of the board's per-workload `T_SOL` values, rounded as in the run governor. [ESTIMATE] This is `T_b` divided by approximately **15.52665**, from the two device-window geometric means in Worked Example.
- Grade on B200 (SM100/SM100a, 148 SMs) and develop on GB300 (SM103, 152 SMs observed) with the card's locked clocks. `prior/HARDWARE.md` specifies the hardware limits. [MEASURED] `prior/baseline-b200.json` reports standalone incumbent SOL **0.829062**, correct with complete timing coverage, and a public lead of **0.929768** at the recorded snapshot. Use an official full-group B200 result for any score comparison of the M0 delivery.

target_ms: 0.0010260893
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype | Layout |
| --- | --- | --- | --- |
| `hidden_states` | `[B, H]` | BF16 | Batch rows, hidden dimension last |
| `weight` | `[H]` | BF16 | One scale per hidden column, broadcast across rows |
| `output` | `[B, H]` | BF16 | Preallocated output, same axis order as `hidden_states` |

- For each row `b`, `m[b] = sum_h(float32(hidden_states[b,h])²) / H` and `output[b,h] = BF16((float32(hidden_states[b,h]) × (m[b] + ε)^(-1/2)) × float32(weight[h]))`. The epsilon and width come from the frozen definition in Worked Example. Compute the reduction and both products in FP32 and round at output.
- Entrypoint `run(hidden_states, weight, output)` writes the provided output on the calling stream. Respect tensor strides and keep the inputs read-only. An empty batch has zero elements to write.

## 2. Decision DAG + phase order

- **M0 — runnable fused RMSNorm.** D0.1 → D0.2 → M0-gate. Start with the card's `kernel.py`, which matches the supplied incumbent `prior/submission.py`. Existing behavior that satisfies the decisions can be certified in place.
- **M0 terminal decision.** D0.2 → D0.3, the access-family specification for the existing row reduction.
- [MEASURED, job 1795757920] The local launch preflight sampled the incumbent's fused split-row kernel on the representative workload. `arch_baseline.json` supplies the B200 reference time and has an empty profiler table. Automatic NCU is disabled in `loop.toml`. Use direct CUDA activity in a GPU probe for the closing mechanism reading.

## 3. Decision details

### M0 — algorithm contract

#### D0.1 Fused row normalization and destination passing

- **Action:** Keep each row's FP32 sum of squares, inverse RMS, scaling, and BF16 output write inside the same GPU kernel, with direct destination passing and no intermediate global tensor.
- **Purpose:** Avoid a global normalization intermediate and its additional launch and traffic.
- **Trigger condition:** Every nonempty call. Each row's scale depends on that row alone, and the weight is shared by column.
- **Cost:** Each output owner needs the full-row statistic. Keep its output slice live through the reduction, then scale and store it. If a row has multiple owners, each forms its own statistic and writes a disjoint slice.
- **Depends on:** None.
- [VERIFY: correctness] Frozen card judge for the precision and destination contract. Fused execution and lack of a separate producer launch are verified by the direct launch count at M0-gate.

### M0 — hardware architecture

#### D0.2 Row ownership, tile geometry, and portable dispatch

- **Action:** Use a row-local CTA reduction with stride-aware single-row coverage, cooperative row ownership on aligned inputs, and exact-width row packing on the large-batch Triton route. Use the Worked Example to select existing routes and tile parameters.
- **Purpose:** Prefer distinct output owners for undersubscribed batches and packed rows for saturated batches. The stride-aware route covers arbitrary supported strides and alignment.
- **Trigger condition:** Select by runtime batch, width, strides, alignment, and supported launch resources. Use the stride-aware Triton route when the aligned route's predicates or B200 launch bounds are unmet. A cluster above the portable limit requires explicit SM100 support for the exact launch and opt-in. A successful SM103 launch alone cannot establish that support.
- **Cost:** [ESTIMATE] Replication repeats a full activation read and reduction per output owner. Packing rows shares CTA scheduling costs while increasing concurrent per-CTA live values. Account for registers, the local reduction exchange, any launch-time shared-memory reservation, and CTA residency before choosing geometry.
- **Depends on:** ⇐ D0.1.
- [VERIFY: ncu-direct] Check the direct launch footprint and resource metadata at M0-gate. [SYNC: none] Same-row reduction synchronizes cooperating lanes or warps inside a CTA. A replicated CTA completes independently. [GATHER: none] Addresses are affine. [PHASE: none] Row owners execute independent reductions.

| Intermediate or resource | Owner, lifetime, and path |
| --- | --- |
| MMA consumption-path ledger | None. The row reduction and elementwise scale consume scalar or vector values. |
| Activation values, partial sums, inverse RMS | Owner lanes retain their output slice in registers from input through normalization. Accumulate the other slice when replicating the statistic, then end that slice's live range. Retire square and partial-sum temporaries after the reduction. |
| Intra-CTA reduction exchange | Exchange FP32 partial sums only when the row spans warps. The incumbent's native route publishes scalar partials and reads the combined partials in vector groups. Triton owns the lowering of its local reduction. Release the exchange at row reduction completion. |
| Global scratch, TMEM, asynchronous tile staging | None in the fused data path. Count any launch-time shared-memory reservation toward residency. |

#### D0.3 Cross-warp FP32 reduction access families

- **Action:** Use the shared-memory write and read families below for the selected D0.2 route's FP32 partial-sum exchange.
- **Purpose:** Specify how producer warps publish partial sums and how consumer warps read them for the same row.
- **Trigger condition:** A row's reduction spans multiple warps within its CTA owner. Each replicated owner exchanges partials within its own CTA.
- **Cost:** The exchange adds shared-memory traffic and a rendezvous among the participating threads. Count the exchange buffer in D0.2's CTA residency budget.
- **Depends on:** ⇐ D0.2.
- [VERIFY: ncu-direct] Use a GPU probe to record the write and read opcodes of the FP32 exchange with positive Nsight Compute `thread_inst_executed_true` counts on both sides. Record the executed families and probe verdict per selected specialization. Existing matching routes can be certified in place.

[MEASURED, job 1795759118] The locked-clock GB300 probe recorded the following executed SASS. The board reference supplies timing only.

| Route | Shared-memory write | Shared-memory read |
| --- | --- | --- |
| Stride-aware and large exact-width packed Triton routes in both implementations | Scalar `STS` | Scalar `LDS` |
| Current aligned Triton routes: split ownership, single-row CTA, and paired-row CTA | Scalar `STS` | Scalar `LDS` |
| Incumbent native split-row route, including the programmatic launch variant | Scalar `STS` | Vector `LDS.128` and `LDS.64` |
| Incumbent native single-row and paired-row routes | Scalar `STS` | Vector `LDS.128` |

### M0-gate

- [ ] **Whole-machine smoke certificate, required before submission.** Via `PROBE_REQUEST` on the current delivery, lower and launch `run` at every official shape with the card's tensors and with a representative stride-aware input. Synchronize each call, covering all selected routes and an odd packed-row tail. Record the job and `PROBE PASS max_diff=n/a` for completed launches.
- [ ] **Correctness.** Submit `M0-gate` as a standalone row after smoke. Require the frozen SOL-ExecBench correctness PASS for the full workload group and preserve the configured integrity checks. [VERIFY: correctness]
- [ ] **Architecture conformance.** Check selected route/grid and available compiled launch metadata against Worked Example and the B200 limits in §5. Report the actual CTA threads, registers per thread, static and dynamic shared memory, and cluster size where used. Reject unsupported launches or excess allocations. [VERIFY: ncu-direct]
- [ ] **Mechanism-verification line.** [ESTIMATE] Require exactly one completed GPU kernel activity for each warmed, nonempty `run` in the smoke matrix. A fused row owner writes the destination from its own reduction, so the expected launch footprint is one fused kernel with no additional reduction or scaling launches. Isolate one call in a CUDA activity trace through the card GPU probe, build inputs and warm up outside the trace, synchronize, and record the observed activity count per workload and the GPU probe verdict. [VERIFY: ncu-direct] The CUDA activity trace supplies the direct launch count when automatic NCU is disabled. More than one kernel activity falsifies fusion even if correctness and timing pass.

**Four-state ruling**

- **PASS** — Record the observed predicate and its `[MEASURED, job N]` evidence in one line.
- **DEFERRED** — Requires reference reachability in the same resource envelope, measured local non-response with mechanism attribution, and a named receiving gate and lever. The receiving gate must check the hypothesis. Correctness and structural completion are rigid. M0 is the last structural gate in this graph, so it must resolve every applicable line as PASS or substantiate INFEASIBLE.
- **INFEASIBLE** — Give the metric-by-metric reference comparison and follow §6.
- **N/A** — Remove a line only when runtime evidence establishes structural inapplicability. Record the reason.

## 4. Known dead ends

- No evaluated student trajectory is available.

## 5. Global correctness / performance gate

- **Correctness.** Use the existing SOL-ExecBench judge in `eval/leaderboard.py` for every official workload and configured round. The frozen card uses `atol = rtol = 1e-2`, a required matched element ratio of `0.99`, and the suite's nonfinite and all-zero sanity checks. Debug row indexing and tails, the divisor and epsilon, weight broadcast, and FP32-to-BF16 conversion against the definition on failure.
- **Timing.** Use the frozen card and the device window in `window.toml`; report full-group geometric mean and workload coverage. M0 closure is determined by the smoke, correctness, and mechanism checklist. The driver uses §0 for the run target.
- **Resources.** B200 bounds from `prior/HARDWARE.md` apply on the development GPU as well. Budget 48 KiB default or 227 KiB opt-in shared memory per CTA and 228 KiB per SM. Count padding and all launch reservations. Bound concurrent usage by 65,536 registers and 64 warps, 2,048 threads, and 32 CTAs per SM, with at most 255 registers per thread and 1,024 threads per CTA. Keep clusters within 8 CTAs unless explicit SM100 support and opt-in are established for the requested size, with an upper bound of 16. Budget 512 TMEM columns per SM and 180,000,000,000 HBM bytes including allocator, native, and harness allocations. Use the strictest effective residency limit including allocation granularity. Clamp persistent grid, split-count, and per-SM workspace sizing to the lesser of the queried SM count and `FK_TARGET_SMS` when set. Query device capability at runtime and cross-check portable source for SM100.

## 6. Rules

- **Delivery.** Respect the DAG. Sub-steps have compile and local probe checks. The build phase records NEUTRAL until whole-machine evaluation. Submit the closing gate as its own row. After green, reuse a same-tree KEEP reading for a notes-only gate or use the driver's `[CLOSES: M0-gate]` channel when applicable. Freeze the entrypoint and resource topology at closure.
- **Measurement and rollback.** Record one whole-machine reading per evaluated commit. Use `[MEASURED]` with its source and `[ESTIMATE]` with its derivation. Revert clear regressions outside a declared companion group and treat differences inside the measurement noise as ties.
- **Bundle ledger.** Join bundled decision IDs with `+` and record shared budgets and knobs. A revert applies to the whole bundle. Attribute member effects using smaller bundles or single-member evidence.
- **Build failure response.** Mount new launch-sensitive mechanisms individually with smoke coverage. If the same bundle fails whole-machine twice, unbundle it. A temporary conservative form then requires `[PLACEHOLDER: D<x>.<y> → <real form>]` in the change ledger. Restore independent mechanisms separately after green, mark `[RESTORED: D<x>.<y>]`, and clear the placeholder ledger before gate submission.
- **L0.** Read the current workspace `kernel.py`, authorized `prior/` files, this milestone, the card and repository infrastructure, the Triton SM100 KB, and installed toolchain sources allowed by the run. Keep the oracle, other branches, and restricted reference sources listed by the card and run configuration outside the read set. Reuse code only with a permitting license. Keep implementation bodies and copied online code out of the milestone, KB, and probes. Preserve the card and harness files. The run rejects boundary violations.
- **INFEASIBLE.** Supply measured failed attempts and a metric-by-metric reference comparison. A stop requires the meta diagnosis `cause_class: INFEASIBLE` with a BLOCKED reachability ruling and `floor_opt > target × 1.20` under the template rule.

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

Fixed card parameters from `eval/leaderboard/problem.json`: `H = 1536`, `ε = 1e-6`, and the following full B200 suite. The timings are [MEASURED] board inputs from that file.

| Workload | Batch `B` | `T_b` (ms) | `T_SOL` (ms) |
| --- | ---: | ---: | ---: |
| wl0 | 7 | 0.0099045 | 0.0004 |
| wl1 | 1 | 0.009920 | 0.0004 |
| wl2 | 32 | 0.009968 | 0.0004 |
| wl3 | 18 | 0.009984 | 0.0004 |
| wl4 | 539 | 0.014192 | 0.0008 |
| wl5 | 14521 | 0.059472 | 0.0120 |
| wl6 | 11949 | 0.050369 | 0.0100 |
| wl7 | 64 | 0.0099845 | 0.0005 |

| Route | Starting parameters from `prior/submission.py` |
| --- | --- |
| Stride-aware Triton | One CTA per row, 4 warps, a padded width of 2048 with only the first 1536 elements contributing. Use this route when a tensor is noncontiguous, any of the pointers lacks 16-byte alignment, or the aligned launch fails eligibility. |
| Small aligned batches | For `B = 32`, one 192-thread CTA owns each row. For the other official `B ≤ 128` cases, two 96-thread CTA owners each reduce the full row and write one half. [ESTIMATE] The logical grid has `B` or `2B` CTAs, respectively, rounded to a cluster multiple only for an eligible clustered launch. |
| Medium aligned batches | For `128 < B ≤ 1024`, use two independent rows per CTA, 192 threads per row, and predicate the tail row. [ESTIMATE] The logical grid is `ceil(B / 2)` before any eligible cluster rounding. |
| Large aligned batches | For `B > 1024`, use two rows per Triton CTA, 2 warps, and three equal 512-element slices per row with an odd-row tail mask. [ESTIMATE] The grid is `ceil(B / 2)`, from one CTA covering two rows. |

- [MEASURED, job 1795757920] The GB300 preflight's `wl0` split-row launch had 14 CTAs, 96 threads per CTA, 192 B static shared memory and 48 KiB dynamic shared memory. This is a starting-path reading for `wl0`. Other workloads and official B200 scores require their own readings.
