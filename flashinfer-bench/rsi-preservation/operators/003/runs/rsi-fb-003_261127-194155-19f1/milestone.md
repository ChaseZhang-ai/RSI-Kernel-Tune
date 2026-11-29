# Fused Add + RMSNorm milestone

## 0. Problem statement and target

- Compute destination-passing fused add and row-wise RMS normalization for the fixed workload group in `eval/leaderboard/problem.json`. The definition's eager PyTorch reference is the correctness golden. Use `eval/bench.py` for the card's verdict and device timing, and `eval/ncu_run.py` for the local launch profile.
- [MEASURED] `arch_baseline.json` records the official B200 SOL-ExecBench scoring baseline, a group geometric mean of 0.012032396474720137 ms in the `cupti_kernel_span` device window. The record provides timing and workload coverage. Its `ncu` and `kernels` fields are empty.
- Grading uses B200 (SM100/SM100a). GB300 (SM103) supplies local correctness and mechanism evidence. Apply the supplied B200 ceilings in `prior/HARDWARE.md` to both targets, including 148 SMs, 255 registers per thread, 65,536 registers and 64 warps per SM, and 48 KiB default shared memory per CTA. Build for the queried architecture and check the exported source for SM100.
- Preserve the run's device stop threshold from the governor ledger, approximately 18.92% of the measured B200 scoring baseline [ESTIMATE, configured goal].

target_ms: 0.0022762462
target_window: device

## 1. Problem contract (Math Spec)

- `hidden_states`, `residual`, and destination `output` are BF16 row-major tensors of shape `[B, H]`. `weight` is a BF16 vector of length `H`, broadcast over rows. The entry point is `run(hidden_states, residual, weight, output)`.
- For row `i` and column `j`, let `x[i,j] = FP32(hidden_states[i,j]) + FP32(residual[i,j])` and `q[i] = sum_j(x[i,j]^2) / H`. The result is the BF16 rounding of `(x[i,j] * rsqrt(q[i] + epsilon)) * FP32(weight[j])`, with the addition, statistics, and scaling in FP32. Use the definition's fixed epsilon.

## 2. Decision DAG + phase order

| Phase | Decision | Close |
| --- | --- | --- |
| M0 | D0.1 fixes row and stripe ownership, FP32 reduction, and the CTA's resource topology together. | M0-gate |

## 3. Decision details

### D0.1 Fused row reduction and stripe ownership

- **Action** — Use one fused launch per nonempty call with a row-local reduction in each CTA and disjoint output-stripe ownership across CTAs assigned to a row. [VERIFY: ncu-direct] [VERIFY: correctness]
- **Purpose** — Keep the add, reduction, and normalization within the same CTA and the intermediate row off global memory. Replicate the reduction where row-only dispatch would underfill the device.
- **Trigger condition** — Use the covered workload regimes in the Worked Example. Each CTA reduces all valid columns of its row once, independent of its stripe. Mask padded lanes out of the statistic and output stores. A whole-row CTA is the single-stripe regime.
- **Cost** — The striped regime repeats the logical input-pair loads and FP32 reduction by the stripe count. It still writes each output element once. The only software-owned shared allocation is the CTA's reduction scratch. The CTA also pays a local reduction rendezvous and holds its output values live until normalization.
- **Depends on** — None.

**Resource-topology contract**

- **Dispatch and stationarity.** Let `T` be the least power of two covering `H`, `S` the number of stripes for the workload, and `W` the selected warps per CTA. The grid has dimensions `(B, S, 1)` and each block has `W * warp_size` threads. Each CTA owns one stripe of the padded row intersected with the valid columns. CTAs execute independently. Inputs and weights feed directly from their affine global addresses. There is no intermediate ABI, global workspace, persistent grid, or CTA cluster.
- **Intermediate consumption-path ledger.** MMA producer-to-consumer paths are absent. For the scalar reduction, the CTA register-to-register path carries the input sum to the statistic and epilogue. The cross-warp reduction is the sole shared-memory consumer and endorses the buffer below.

| Shared buffer | Producer and consumer | Lifetime and budget | Write atom | Read atom |
| --- | --- | --- | --- | --- |
| FP32 partial sums and reduction result | Participating warps deposit partials. Participating threads consume the CTA's reduction result. | Reduction only, with the scalar scratch reused for the result. Budget one FP32 word per participating warp. [MEASURED, job 1795810140 and job 1795808745 compiler artifacts] | Scalar 32-bit shared store | Scalar 32-bit shared load |

- **Order and live sets.** [ESTIMATE, source-derived] During input and add, allow one pair of widened input fragments plus the stripe's weight fragment if issued early. Each input fragment dies after its addition. During reduction, keep the sum fragment needed by the CTA's epilogue and any early weight in registers. The reduction accumulator and short-lived square terms supply the scalar exchange. The epilogue uses the CTA's own completed statistic and keeps just the owned output lanes and their weights through scaling. BF16 conversion ends the FP32 output live range. The non-accumulator payload budget is three per-thread tile fragments at input, then two through reduction and epilogue, plus address and predicate state. These are logical lifetimes. Exact physical live ranges and issue order on B200 are unverified.
- **Synchronization and levers.** [SYNC: none] [GATHER: none] [PHASE: none] All participating warps perform the same reduction role. The inter-warp scalar exchange is a CTA-local collective for the current row, with no cross-role streaming handoff or asynchronous MMA chain. The stage setting in the Worked Example is a starting value. CTA resources and temporary storage must fit the B200 envelope. Account for allocation granularity and simultaneous CTAs per SM, and apply the clamped `FK_TARGET_SMS` if sizing any per-SM resource.
- **Evidence and falsification.** The local GB300 launch and compiler records in the Worked Example establish the starting topology. The official B200 reference leaves launch count, grid/block geometry, register allocation, spills, shared memory and its access atoms, residency, stalls, DRAM traffic, and instruction schedule unverified. Keep those B200 observables open until measured. An extra launch, overlapping output ownership, a row-sized staging buffer, excess scratch, or spills falsifies the corresponding M0 predicate. For a spill miss, first shorten the address and mask lifetimes, then check that the widened operands die at the add and only the owned output lanes survive to the store. If spills persist, report the observed footprint to meta for adjudication.

### M0 Gate (M0-gate)

1. **Whole-machine smoke certificate.** On the delivered tree, record a passing smoke probe showing that all covered workloads lower and complete their launches at the real shapes. Exercise the recorded failed B200 workload explicitly within the group. Job 1795808745 provides full-group GB300 execution and correctness evidence for the retained tree. Rerun smoke for a changed tree.
2. **Correctness** [VERIFY: correctness] — The unchanged SOL-ExecBench judge passes every workload and its integrity checks. [MEASURED, job 1795808745] Full-group correctness and the harness's fresh-input, global-state, and reference-stability checks passed locally.
3. **Architecture conformance** [VERIFY: ncu-direct] — Confirm one fused GPU launch per timed call in the launch trace, with `kernel_count = 1` in the profiler. Check grid and block dimensions against D0.1 for each dispatch configuration. [MEASURED, job 1795810140] The representative local profile saw one kernel group, with one launch per profiled call. Its exact footprint is in the Worked Example. Scope the existing local profiler to the other configurations if launch evidence is missing.
4. **Mechanism-verification line** [VERIFY: ncu-direct] — Require `0 < smem_static + smem_dynamic <= W * sizeof(FP32)` for the fused kernel [ESTIMATE, one shared scalar slot per participating warp]. This permits the CTA scalar exchange and catches row-sized staging even if timing passes. [MEASURED, job 1795810140] The representative launch uses exactly the per-warp scalar budget. [MEASURED, job 1795808745 compiler artifacts] All covered local specializations have the matching dynamic scratch size. Compiler resource metadata can substitute for a local launch resource reading where profiling is unavailable.
5. **Spill health** [VERIFY: ncu-direct] — Require `spill_ld_sectors = 0` and `spill_st_sectors = 0` under the local profile. [MEASURED, job 1795810140] Both are zero for the representative. Check the other configurations using scoped local counters or compiled spill reports. Record allocated registers as evidence and check the hardware cap.

The gate closes on smoke, correctness, and the topology predicates. Record the device timing against the matching reference window as context. A mechanism miss keeps the gate open while the footprint is attributed and corrected.

| Gate ruling | Required record |
| --- | --- |
| PASS | One line per predicate with its [MEASURED] reading and job or trace identifier. |
| DEFERRED | Requires measured reference reachability in the same envelope, measured local nonresponse with an explanation, and a named receiving gate and mechanism. The receiver must resolve the line as PASS or INFEASIBLE if its mechanism fails to move it. M0 has no receiving gate in this graph. |
| INFEASIBLE | Provide a metric-by-metric measured counterproof before meta may stop. A reference that meets the line at the same resource cost rules out this disposition. |
| N/A | Remove a line only if runtime evidence establishes that it is structurally inapplicable. Missing B200 observations remain explicitly unverified. |

## 4. Known dead ends

| Recorded case | Observation | Evidence needed |
| --- | --- | --- |
| Previous official trial 106685 | [MEASURED] `prior/B200_CAMPAIGN.json` records a runtime error on the workload identified in the Worked Example. The grader supplied no error detail. The retained Triton tree passes that case locally [MEASURED, job 1795808745]. | Check that case's launch first and require full official B200 coverage on the exact candidate source. The failure's root cause remains unverified. |

## 5. Global correctness / performance gate

- Use the card's unmodified workload inputs, BF16 outputs, and SOL-ExecBench tolerance and integrity checks in `eval/leaderboard.py`. The card configuration requires a matched fraction of at least 0.99 at `abs_error <= 0.01 + 0.01 * abs(reference)` and the suite's output sanity checks. Reject any failed workload. Keep outputs destination-passing, the reference boundary fixed by `window.toml`, and timing scoped to the complete group.
- Use the geometric mean of the full-group `cupti_kernel_span` for the run threshold in §0. Use full-coverage official B200 SOL to compare candidates against `prior/B200_CAMPAIGN.json`. GB300 timings are diagnostic evidence.
- A footprint miss is actionable on its own. Compare demand against the B200 hardware envelope from `prior/HARDWARE.md` for registers, residency, CTA size, shared memory including any padding or buffers, tensor memory, and HBM including harness and native allocations. B200 register, spill, and occupancy observations are still open.

## 6. Rules

- Inside M0, a build self-check compiles and probes the local contract. The gate settles whole-machine correctness and topology, and is filed as its own row. Freeze the signature and topology at PASS. Land high-risk runtime mechanisms one at a time with whole-machine smoke after each mount.
- If the same bundle fails whole-machine twice in a row, unbundle it. Temporarily use a conservative form only in response to those failures, with the required placeholder marker. Once green, restore the affected mechanisms one at a time with the restoration marker.
- Choose commit granularity subject to dependencies. Measure each delivered commit once outside NEUTRAL build steps, keep above-noise regressions out of the foundation, and join the IDs of a bundle with `+` and record its shared budgets and knobs. A reverted bundle is evidence about the combination. Unbundle to attribute individual effects.
- Use `[MEASURED]` with the source for observations and `[ESTIMATE]` for modeled or proposed values. Use local card inputs, the current student tree, the designated hardware KB, and licensed material in `prior/` under its license. Public material may inform mechanisms. Keep public code, oracle implementation bodies, and hardware-interface implementations out of the milestone and probes. Preserve the harness and the existing integrity checks.
- To stop on INFEASIBLE, submit the metric-by-metric reachability counterproof through meta's `cause_class: INFEASIBLE`; follow the driver reachability and floor requirements in the policy.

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

- The card defines `H = 7168` and `epsilon = 1e-6`. The resulting padded tile is `T = 8192`. The following dispatch values are read from the retained D0.1 source at `4f13e5c6a1c8490ee1c3867568454be43fbec2e2`. The one-stage starting value is compiler-confirmed [MEASURED, job 1795808745 compiler artifacts].

| Workload | Batch `B` | Warps `W` | Stripes `S` | [MEASURED] B200 scoring baseline (ms) | [MEASURED, job 1795808745] GB300 D0.1 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| wl0 | 7 | 16 | 4 | 0.004992 | 0.0032 |
| wl1 | 1 | 16 | 4 | 0.004608 | 0.0035 |
| wl2 | 32 | 8 | 4 | 0.004928 | 0.0038 |
| wl3 | 18 | 8 | 4 | 0.0050555 | 0.0037 |
| wl4 | 539 | 8 | 1 | 0.007584 | 0.0076 |
| wl5 | 14521 | 8 | 1 | 0.156384 | 0.0956 |
| wl6 | 11949 | 8 | 1 | 0.1299045 | 0.0804 |
| wl7 | 64 | 8 | 2 | 0.004976 | 0.0043 |

- [MEASURED] The B200 timing column is `group[*].sol_board.t_b_ms` from the frozen card. The B200 geometric mean is 0.012032396474720137 ms. The GB300 geometric mean was 0.0089 ms [MEASURED, job 1795808745].
- [MEASURED, job 1795810140] At wl0 (GB300), `block_size_dims = 512x1x1`, `grid_size_dims = 7x4x1`, `smem_static = 0`, `smem_dynamic = 64` bytes, `regs_per_thread = 32`, and both spill-sector counters were zero. The register count is an observed allocation.
- [MEASURED, job 1795808745 compiler artifacts] The retained tree's SM103 Triton cache reports 64 bytes of dynamic shared memory for the 16-warp specialization and 32 bytes for each 8-warp specialization. The PTX and cubins show scalar shared loads and stores on the reduction path. Audit by compiler-hash prefixes `c25737c7` (16 warps, 4 stripes), `37b634fe` (8 warps, 4 stripes), `dddc0595` (8 warps, 2 stripes), and `71887ced` (8 warps, 1 stripe). These compiler readings do not establish B200 runtime behavior.
- [MEASURED, official B200] `prior/B200_CAMPAIGN.json` records a best full score of 0.678822 on submission 106583 and the public leader at 0.863498. The best seed's source digest matches `prior/submission.py`. Trial 106685 timed 7 of 8 workloads, with `RUNTIME_ERROR` on wl2, UUID `042aaf83-e452-482a-844f-0267918beaf2`. Full B200 coverage and score for this Triton tree remain unverified.
