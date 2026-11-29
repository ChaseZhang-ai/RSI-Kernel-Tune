# rsi-fb-003 milestone

## 0. Problem statement and target

- **Operator and scope** — Fused BF16 residual add and rowwise RMS normalization with a shared column weight. The fixed SOL-ExecBench workload group is in Worked Example. The same destination-passing entry point serves the entire group.
- **Correctness reference** — The FP32-intermediate PyTorch definition in `eval/leaderboard/problem.json`, judged by the unmodified `eval/bench.py` and `eval/leaderboard.py`.
- **Timing reference** — [MEASURED, frozen B200 board ledger `arch_baseline.json`] The board scoring baseline `T_b` has a device-time geometric mean of **0.012032396474720137 ms**. Both sides cover one call with cold L2 and the same input/output boundary. The card uses the CUPTI kernel span and preallocates the candidate's output. The eager correctness reference is untimed.
- **Target** — Pass the full card and meet the configured device-time geometric mean. The configured threshold implies ≈5.286× baseline throughput [ESTIMATE, ratio of the measured baseline to the configured threshold].

target_ms: 0.0022762462

target_window: device

- **Hardware** — Target NVIDIA B200 SM100/SM100a. Develop on GB300 SM103 under the existing clock lock. Use the B200 ceilings from `prior/HARDWARE.md` for local builds and sweeps: 148 SMs, 48 KiB default or 227 KiB opt-in shared memory per CTA and 228 KiB per SM, 65,536 registers per SM and 255 per thread, 64 warps, 2,048 threads and 32 CTAs per SM, 1,024 threads per CTA, 512 TMEM columns per SM, and 180,000,000,000 bytes of HBM including harness allocations and runtime headroom. The B200 HBM peak used for estimates is 8 TB/s (B200 profile in `agent/student.md`). Derive the architecture from the device. The effective SM count is the queried count clamped by `FK_TARGET_SMS` when set.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Layout and dtype |
|---|---|---|
| `hidden_states`, `residual` | `[B, H]` each | Contiguous row-major BF16 |
| `weight` | `[H]` | Contiguous BF16, shared across rows |
| `output` | `[B, H]` | Preallocated contiguous row-major BF16 |

- **Entry** — `run(hidden_states, residual, weight, output)` writes the destination on the current stream and preserves the inputs.
- **Definition** — For row `b` and column `j`, let `x[b,j] = fp32(hidden_states[b,j]) + fp32(residual[b,j])`. The inverse RMS for row `b` is `rsqrt(sum_j(x[b,j]^2) / H + epsilon)`. The output is `bf16((x[b,j] * inv_rms[b]) * fp32(weight[j]))`. The card fixes `epsilon = 1e-6`. The reduction covers the full true width.

## 2. Decision DAG + phase order

| Phase | Entry and closure | Dependencies |
|---|---|---|
| M0 — First runnable Triton architecture | `D0.1` → `D0.2` → `M0-gate` | `D0.1` is the root. `M0-gate` follows delivery, the smoke certificate and the exchange probe. |

- **Baseline evidence** — The board ledger has timing but no reference NCU signature. [MEASURED, job 1795757770] The local GB300 NCU preflight on the supplied starter observed a single fused launch per representative call with the replicated-row grid shown in Worked Example. It is a topology cross-check for the prior, with the B200 board ledger supplying the timed baseline.

## 3. Decision details

### D0.1 Fused row reduction and stripe ownership

- **Action** — Deliver one `@triton.jit` fused row-reduction launch per call, using independent CTAs for disjoint output stripes when the batch underfills the device and a whole-row CTA when the grid already fills the device.
- **Purpose** — Keep the FP32 add, row statistic and normalization within the owning CTA. Replicate the full row reduction only where more CTAs can use otherwise idle SMs. Keep the destination ABI and perform the final BF16 conversion at the store.
- **Trigger condition** — M0 starts with an empty decision ledger and the supplied starter. Use its row decomposition and existing Triton row path as design inputs. Choose the largest supported stripe count `S` with `B × S` within the effective SM budget. Use the whole-row regime when even the whole-row grid exceeds that budget. Each CTA reads the full row and writes exactly its contiguous stripe of output, including in the whole-row regime. Use a masked next-power-of-two logical tile over columns and the warp count in Worked Example for every alignment.
- **Cost** — [ESTIMATE] `S`-fold logical hidden/residual loads and square-reduction work per row, with unchanged total weight and destination elements when weight loads are restricted to the owned stripe. Cache reuse can reduce the extra off-chip reads. There is no global intermediate, cluster allocation or TMEM workspace. The peak live set includes the FP32 residual-sum lanes and the reduction state. Keep the row lanes in registers through normalization and end their live range at BF16 conversion.
- **Depends on** — None (root). The entry follows the §1 contract and the frozen card.
- **Verification** — [VERIFY: ncu-direct] Check the launch count, block size and total grid CTAs. [VERIFY: correctness] Check full-width normalization and complete stripe coverage with the official judge.
- **Topology ledger** — MMA-to-MMA intermediate consumption paths: none. CTA-local exchange only [ESTIMATE]: if emitted as planned, the cross-warp reduction uses compiler-managed shared memory for FP32 warp partials. Warp reductions publish scalar partials [SOURCE: smem] and the CTA reduction consumes them before producing the inverse RMS. This buffer is owned by the CTA and lives for that reduction. Added launches, scratch passed between CTAs, or incorrect stripe values falsify the topology. Compiler resource metadata and launch evidence establish the physical allocation.
- **Schedule** — FP32 residual add and square reduction precede the inverse RMS and stripe epilogue. Warps cooperate in the same reduction role [SYNC: none]. Addresses are affine in row and column [GATHER: none]. There is no separate consumer warpgroup schedule [PHASE: none].

### D0.2 Verify D0.1’s CTA-local FP32 warp-partial exchange

- **Action** — Record the producer and consumer instruction families for D0.1’s compiler-managed shared-memory handoff of FP32 warp partials.
- **Purpose** — Establish that the CTA reduction reads the partials published by its warps before computing the inverse RMS.
- **Trigger condition** — Once D0.1’s multiwarp row kernel runs, inspect the delivered binary for each launch regime through the explicit probe channel. [ESTIMATE] Expect the measured write and read families below on a fresh local build.
- **Cost** — The existing exchange reserves one FP32 scalar per warp in CTA-local shared memory for the duration of the reduction. Delivery adds a probe and its recorded evidence.
- **Depends on** — ⇐ D0.1.
- **Verification** — [VERIFY: ncu-direct] Cross-check the fused launch’s shared-memory allocation. Use the explicit probe verdict to establish the producer-to-consumer handoff and record the instruction families as evidence.

| Exchange buffer | Write family | Read family | Evidence |
|---|---|---|---|
| CTA-local FP32 warp partials [SOURCE: smem] | Scalar shared store `STS` publishes the warp partials | Scalar shared load `LDS` feeds the CTA reduction after CTA synchronization | [MEASURED, job 1795758297] SASS disassembly of the GB300 Triton binaries from the full-card run. |

### M0 Gate (`M0-gate`)

- [ ] **Entry prerequisite** — Obtain a passing whole-machine smoke probe on the delivered tree. Exercise the real card shapes, synchronize after each call and cover every dispatched configuration. Record the non-numerical result with `PROBE PASS max_diff=n/a`.
- [ ] **Correctness** — [VERIFY: correctness] The frozen card passes the entire workload group under §5. The gate is a separate ledger row.
- [ ] **Mechanism-verification line** — [VERIFY: ncu-direct] Use the card's explicit `ncu` task through the probe channel on one workload per launch regime. The expected footprint is one fused operator launch per warmed call with `B × S` CTAs and the declared warp count [ESTIMATE, CTA ownership and launch configuration]. The prior's representative call demonstrates the same launch count and grid multiplication [MEASURED, job 1795757770]. A second operator kernel or a grid without replication in a split regime misses the line even if timing is favorable. Count operator launches within each call, excluding input creation and warm-up. The run has automatic NCU collection disabled and the preflight exercised the card's explicit NCU task.
- [ ] **Exchange conformance** — Require an explicit `PROBE PASS max_diff=n/a` on the delivered tree that verifies, for each launch regime, that the CTA reduction reads its warps’ FP32 partials from the same CTA-local shared buffer after synchronization. A missing or disconnected handoff fails the probe. Record the observed write and read families and the job ID in the probe evidence.
- [ ] **Resource conformance** — Check compiled registers and shared memory, including allocation rounding and concurrency, against §0. Use the default per-CTA shared-memory envelope. Calculate B200 residency with the tightest bound. Check the exported Triton source for SM100 support. Report local spill sectors where measured.

| Per-line ruling | Required record |
|---|---|
| PASS | Record the passing reading in one line with `[MEASURED, job N]`. |
| DEFERRED | Requires measured reference reachability in the same resource envelope, measured non-response to local levers with an explanation, and a named later gate and mechanism whose change can falsify that explanation. Correctness and structural delivery are binary. M0 is the final gate in this graph and must resolve every applicable line. |
| INFEASIBLE | Give the metric-by-metric comparison and reachability counter-proof in §6. |
| N/A | Remove the line only if structural inapplicability first becomes evident at runtime. |

## 4. Known dead ends

| Entry | Evidence | Retry precondition |
|---|---|---|
| None recorded | Iteration 0 exited before choosing a decision. There are no evaluated student rows. | — |

## 5. Global correctness / performance gate

- **Correctness** — Use the card's official per-workload PASS, including shape/dtype and finite-output checks. The frozen SOL defaults in `eval/leaderboard.py` require a matched fraction of at least 0.99 under `abs_error ≤ 1e-2 + 1e-2 × abs(reference)`. All workloads must pass.
- **Timing** — Require full workload timing coverage and `device_window_basis = cupti_kernel_span` for a comparison to the B200 device target. Record per-workload times and the group geometric mean as [MEASURED, job N]. Compare with `T_b` at the same call boundary. M0 closes on the checklist in §3. The configured time threshold governs the run-level stop.
- **Paired comparison** — On GB300, compare the delivered tree and the supplied starter under the same clock lock and frozen card, using the same workload group and timed window. Attribute short-batch regressions to the replication hypothesis only after checking the grid and comparing timings. For streaming batches, first check for spills or duplicate output traffic. Use official B200 coverage and SOL for comparisons with the recorded submission and public leader.

## 6. Rules

- **Delivery** — Commit the topology in M0 and freeze it and the signature at delivery. Substeps can be committed at any granularity consistent with the DAG. During build, verify compilation and the local contract with probes. The lineage's first full correctness reading comes from the separate M0 gate. After green, each code-bearing commit is measured once and the performance watermark rejects clear regressions beyond noise. Log shared resource budgets for bundled changes and keep measured verdicts and dead-end entries at the bundle granularity. An unchanged retry of a rejected bundle needs a changed precondition. No optimization outside the declared DAG.
- **Launch discipline** — Smoke-test each high-risk runtime mechanism as it is mounted. If the same multi-decision bundle FAILs whole-machine twice in a row, unbundle it and temporarily use the applicable conservative form, marking `[PLACEHOLDER: <decision ID> → <real form>]`. Restore independent mechanisms one at a time with `[RESTORED: <decision ID>]`. Close the gate only after all placeholders are cleared.
- **Evidence and source boundary** — Label readings `[MEASURED, job N]` and forecasts `[ESTIMATE]` with their basis. Read the current `kernel.py`, its `prior/` and provenance records, the frozen card, the milestone and the applicable Triton KB. Respect the license before reusing any source text. Keep sealed reference sources, upstream equivalents and other branches outside the read set. Online material is for mechanism descriptions in your own words. Copying online code into a milestone, KB entry or probe violates the harness boundary. Kernel bodies stay in the implementation, and general hardware how-tos belong in the GPU-certified KB.
- **INFEASIBLE** — Supply a metric-by-metric comparison and a supported hardware floor. The stop requires the meta diagnosis `cause_class: INFEASIBLE`, `reachability: BLOCKED` and `floor_opt > target × 1.20`, per POLICY and template A.6.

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

- **Fixed width** — The card defines `H = 7168`. [ESTIMATE, D0.1 launch design] The logical tile has 8192 columns, of which only the true width participates, with 8 warps (256 threads) per CTA as in the starter's Triton row path. The supported stripe counts are 1, 2 and 4, matching the prior's regimes. Maximum stripe replication is 4 and its launch is non-clustered. The 148-SM cap gives split thresholds of 37 and 74 rows by integer division by the stripe count.
- **Footprint check** — [MEASURED, job 1795757770] The starter used a grid of `(7, 4, 1)` and 448 threads per CTA for `wl0`. [ESTIMATE, D0.1 launch design] The Triton grid has the same 28 CTAs for this workload with 256 threads per CTA. Profile `wl0`, `wl7` and `wl5` to cover each regime. The `S` and CTA columns below are derived with the B200 cap. The `T_b` column is [MEASURED, frozen B200 board ledger].

| Workload | Batch `B` | `S` | Total CTAs | `T_b` (ms) |
|---|---:|---:|---:|---:|
| wl0 | 7 | 4 | 28 | 0.004992 |
| wl1 | 1 | 4 | 4 | 0.004608 |
| wl2 | 32 | 4 | 128 | 0.004928 |
| wl3 | 18 | 4 | 72 | 0.0050555 |
| wl4 | 539 | 1 | 539 | 0.007584 |
| wl5 | 14521 | 1 | 14521 | 0.156384 |
| wl6 | 11949 | 1 | 11949 | 0.1299045 |
| wl7 | 64 | 2 | 128 | 0.004976 |

- **Resource estimate** — [ESTIMATE, B200 register and warp ceilings] At 64 registers/thread, a 256-thread CTA permits up to 4 CTAs and 32 active warps per SM before other limits. Use the compiled allocation to compute the actual cap. [ESTIMATE, `6BH` BF16 input/output bytes at the 8 TB/s B200 peak] The ideal hidden/residual/output streaming times are 0.0781 ms on `wl5` and 0.0642 ms on `wl6`, excluding weight traffic and cache or write-back effects. For short batches, the extra CTA work is useful only if the measured latency falls when replication is enabled. For the streaming regime, excess traffic or spills falsify the intended register-resident path.
- **Official comparison** — [MEASURED, `prior/baseline-b200.json`] The supplied starter's standalone submission covered all 8 workloads at SOL 0.651831 and a 0.008433 ms reported latency. The recorded public leader scored 0.863498. Comparisons for the Triton port require full official B200 readings.
