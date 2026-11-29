# RMSNorm milestone

## 0. Problem statement and target

- **Operator** — row-wise RMS normalization with a shared feature-weight vector. The frozen workload group and shapes are in Worked Example.
- **Timing reference** — SOL-ExecBench board baseline `T_b` on B200, 0.005995933513233 ms [MEASURED, `arch_baseline.json` and timed-window ledger], the geometric mean of the complete group. The frozen device window is the CUPTI kernel span of one call with cold L2 and preallocated destination. Use `eval/bench.py` and `eval/leaderboard.py` through `gpu_entry.sh`.
- **Correctness reference** — the FP32 PyTorch definition frozen in `eval/leaderboard/problem.json`, evaluated by the SOL-ExecBench judge.
- **Hardware** — official B200 (SM100a, 148 SMs) and local GB300 (SM103a, 152 SMs), both with nominal 8 TB/s HBM bandwidth [ESTIMATE, hardware specification in `docs/target-hardware.md` and `prior/HARDWARE.md`]. Local SM and memory clocks are 1500 and 3996 MHz [MEASURED, job 1795757104]. Qualify stock Triton on SM103 and cross-check SM100. The pinned B200 fbtriton profile establishes official compatibility.
- **Stop threshold** — the configured timed-window target in `task.toml` and the governor ledger, equivalent to about 8.23× the board baseline throughput [ESTIMATE, baseline divided by configured target]. M0 establishes the first correctness and timing reading.

target_ms: 0.0007284171
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype and layout |
|---|---|---|
| `hidden_states` | `[B, H]` | contiguous row-major BF16 |
| `weight` | `[H]` | contiguous BF16, shared by every row |
| `output` | `[B, H]` | caller-allocated contiguous row-major BF16 |

- **Entry point** — `run(hidden_states, weight, output)` writes in place to the destination.
- **Definition** — for each row, compute the mean of the squared activation values over the hidden dimension. Add the fixed epsilon from Worked Example and take the reciprocal square root. Multiply each activation by its row factor and then by the corresponding feature weight. The definition uses FP32 math and converts the result to BF16 for the destination.

## 2. Decision DAG + phase order

| Phase | Dependency order | Closing gate |
|---|---|---|
| M0 | `D0.1 → D0.2 → D0.3` | smoke certificate → standalone `M0-gate` |

- **Starting point** — adopt the existing `kernel.py` seed as the delivery tree. It matches `prior/submission.py` byte for byte. Report verified seed decisions using their IDs and reserve edits for an observed contract failure.
- **Reference footprint** — `arch_baseline.json` has timing only. The GB300 seed preflight provides the representative launch footprint [MEASURED, job 1795757104]. Automatic NCU collection is disabled in `loop.toml`. Use the GPU probe in the gate for fresh launch-count and geometry evidence.
- **Compatibility evidence** — `prior/baseline-b200.json` records small-batch blocked-path errors on an earlier submission [MEASURED, B200 collection child 106091]. Qualify the current seed's blocked route on the pinned B200 profile independently of the packed route.

## 3. Decision details

### M0 — runnable seed foundation

The destination and precision contract fixes the data flow, which fixes row ownership. Dispatch then selects a supported realization of that ownership.

### D0.1 Destination and precision contract

- **Action** — Preserve the seed entry point and destination-passing ABI, FP32 row statistics and weighted result, and final BF16 conversion. [VERIFY: correctness]
- **Purpose** — Match the frozen definition and keep the shared weight a feature vector.
- **Trigger condition** — Every invocation of the card entry point.
- **Cost** — FP32 intermediates live through the normalization and weighting, followed by a BF16 output conversion.
- **Depends on** — None.

### D0.2 Fused row ownership

- **Action** — Use one fused launch per nonempty call with exclusive CTA ownership of complete rows and a CTA-local reduction and epilogue. Keep the seed's small-batch multi-warp row and large-batch independent warp-row mappings at the Worked Example settings. [VERIFY: ncu-direct]
- **Purpose** — Keep row statistics local to their consumers and eliminate a global intermediate and its launch.
- **Trigger condition** — A nonempty batch whose rows can be reduced independently over the full hidden extent.
- **Cost** — Activation fragments remain live through the row reduction and output scaling. A multi-warp row needs an intra-CTA partial-sum exchange. Warp-owned rows reduce within their owning warp.
- **Depends on** — ⇐ D0.1.

### D0.3 Shape and capability dispatch

- **Action** — Preserve the seed's small, medium, and large settings in Worked Example. Select the large-batch packed path only when every pointer meets its alignment contract and the target toolchain supports the path. Use the multi-row blocked route for other large-batch calls. [VERIFY: ncu-direct]
- **Purpose** — Cover real batch sizes with the seed topology and provide a callable route on both target profiles.
- **Trigger condition** — Dispatch on batch extent, alignment, and target support. Empty batches return without a launch. Partial tiles require safe input reads and writes limited to valid rows.
- **Cost** — The blocked route gives up packed accesses when they are unavailable. Partial tiles may compute unused rows. A target-specific blocked-layout lowering failure calls for a compatible layout within the same row ownership.
- **Depends on** — ⇐ D0.2.

**Topology rulings** — [SYNC: none] [GATHER: none] [PHASE: none]. Input addresses are affine. The reduction has a single consumer role with CTA-local coordination. The intermediate MMA consumption-path ledger is empty. The multi-warp row uses compiler-managed intra-CTA partial sums. The representative seed used 8 bytes of dynamic shared memory [MEASURED, job 1795757104], recorded as footprint evidence.

### M0 Gate (`M0-gate`)

- [ ] **Entry prerequisite** — Obtain a passing whole-machine smoke certificate on the delivery tree. Use `PROBE_REQUEST` to invoke the real entry point on the frozen group with preallocated outputs and synchronize each call. Include a misaligned contiguous large-batch call at a card shape to exercise the blocked route. Cover every applicable delivery specialization on the tested target. Record the job and covered routes with `PROBE PASS max_diff=n/a`. Run the smoke before submitting the gate.
- [ ] **Correctness** [VERIFY: correctness] — Submit `M0-gate` alone. The frozen judge must pass every workload per §5, including the partial final CTA in the medium and large batches. Record the group device-window timing and ratio to the board reference.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Expect exactly one CUDA compute-kernel activity per nonempty invocation and the block and grid geometry derived in Worked Example [ESTIMATE, fused row ownership and seed launch parameters]. Use a CUPTI-backed CUDA activity trace in the GPU probe on the delivery tree, with allocation and warmup outside the trace. Count all compute kernels in each isolated call and record block and grid dimensions from the activity trace. The representative seed trace has one repeated kernel per invocation with the same representative geometry [MEASURED, job 1795757104]. Extra launches or mismatched geometry fail this line even when the timing target is met.

**Gate rulings**

| State | Required evidence or action |
|---|---|
| PASS | One line per passing criterion with its reading and `[MEASURED, job N]`. |
| N/A | Remove a structurally inapplicable line only when its inapplicability is discovered at runtime. |
| DEFERRED | Require measured reference reachability within the same resource envelope, measured lack of response to local levers with a mechanism explanation, and a named later gate that will test the controlling change. Correctness and structural completion are rigid. M0 currently has no receiving gate. |
| INFEASIBLE | Document the metric-by-metric reference comparison and measured attempts, then send the unresolved line to meta for the §6 reachability ruling. |

## 4. Known dead ends

None recorded. The student ledger is empty.

## 5. Global correctness / performance gate

- **Correctness** — Use the frozen SOL-ExecBench judge in `eval/leaderboard.py` on the entire group. Its configured element bound is `|out − ref| ≤ 0.01 + 0.01·|ref|` with matched fraction at least `0.99` and the evaluator's sanity checks. The thresholds are card protocol constants.
- **Timing** — Report the full group device-time geometric mean, per-workload readings, and timer basis. Compare it with the measured board baseline and the configured threshold in §0. The standalone M0 gate closes on smoke, correctness and mechanism evidence. The global timing threshold controls the run's stop condition.
- **Health checks** — Extra CUDA compute launches point to a split or auxiliary path. A geometry mismatch points to row tiling or dispatch. Correctness failure on a partial final tile points to bounds handling, and failure across full rows points to the reduction, weight broadcast, or output conversion.

## 6. Rules

- **Delivery** — Follow the DAG. Sub-decisions have local compile and probe checks. In the build phase the driver records these decision rows as NEUTRAL. Submit the M0 gate as its own row. Freeze the entry point and topology once M0 closes.
- **Measurement and bundles** — Record one reading per evaluated delivery with its job, and mark derived expectations [ESTIMATE]. After green, revert clear independent regressions beyond measurement noise. Join bundled decision IDs with `+`, name shared resources and knobs, and attribute the verdict to the combined delivery. Retry a failed bundle by unbundling or after its preconditions change.
- **Runtime failure** — Smoke each newly mounted high-risk mechanism separately. If the same multi-decision bundle FAILs twice in a row, unbundle it and use any temporary conservative form only under the placeholder ledger. Tag its introduction `[PLACEHOLDER: decision → real form]`, tag restoration `[RESTORED: decision]`, and clear the ledger before the gate.
- **Source boundary** — Read `kernel.py`, `eval/`, this milestone, the supplied `prior/` files, and the hardware KB. Treat `prior/SOURCES.json` as the license record for copying from prior sources. Use public sources for mechanism research in your own words. Keep sealed oracle/reference implementation sources, other solution trees and other submissions outside the allowed paths. Reject copied bodies or online code in the patch, KB, or probe.
- **INFEASIBLE** — Compare the unresolved line with the reference metric by metric after measured attempts. The driver stops only on meta's INFEASIBLE diagnosis with BLOCKED reachability and an optimistic floor above the configured target multiplied by 1.20, the policy factor.
- **Tightness** — Apply the following rules from the milestones template §B.

> Performance metric lines may appear in early milestones in a relaxed form as health checks, but
> **the comment must state what exactly is being caught and what is let through**; the tightened
> version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
> the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
> DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
> INFEASIBLE.
>
> Performance relaxation during the rebuild phase is distinguished by companion group, not applied
> across the board: **intermediate commits inside a companion group** (declared in the ledger) are
> expected to regress (let through, not refined; the performance account is settled at the group's
> end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can be
> estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
> this step before freezing, rather than letting it through and freezing.
> **Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
> implementation" cannot be told apart from "the concept is useless at this shape", so no forced
> judgment — just A/B and accept the result.
>
> Correctness lines and structural completion items are not subject to tightness tiers — rigid /
> binary throughout, with no relaxed version and no deferral.

## Worked Example

- **Frozen card constants** — hidden extent `H = 512` and `epsilon = 1e-6` from `eval/leaderboard/problem.json`.
- **Seed launch parameters** — values transcribed from the existing `kernel.py`. Let `R` be rows per CTA. For every positive batch the grid is `(ceil(B/R), 1, 1)` and four warp32 warps give block `(128, 1, 1)` [ESTIMATE, seed dispatch and warp width].

| Dispatch regime | Seed path | Rows per CTA | Warps per CTA | Row ownership |
|---|---|---:|---:|---|
| `0 < B ≤ 64` | blocked | 1 | 4 | 4 warps per row, vector setting 8 |
| `64 < B ≤ 1024`, packed path supported with all pointers 32-byte aligned | packed | 4 | 4 | 1 warp per row |
| `B > 1024`, packed path supported with all pointers 32-byte aligned | packed | 8 | 4 | 2 rows per warp |
| `B > 64`, pointer alignment or target support precludes packed path | blocked | 4 | 4 | 1 warp per row, vector setting 8 |

| Workload | `B` from card | Grid X with packed path available and aligned where selected [ESTIMATE, ceil(B/R)] |
|---|---:|---:|
| wl0 | 7 | 7 [MEASURED, job 1795757104] |
| wl1 | 1 | 1 |
| wl2 | 32 | 32 |
| wl3 | 18 | 18 |
| wl4 | 539 | 135 |
| wl5 | 14521 | 1816 |
| wl6 | 11949 | 1494 |
| wl7 | 64 | 64 |

For the representative `wl0`, the seed preflight recorded block `(128, 1, 1)`, grid `(7, 1, 1)` and 0% tensor-pipe activity [MEASURED, job 1795757104]. The run provided launch-footprint evidence only. Seed correctness and workload-group timing await the standalone gate.
