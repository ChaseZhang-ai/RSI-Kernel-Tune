# Fused Add + RMSNorm milestone

## 0. Problem statement and target

target_ms: 0.0014023456
target_window: device

- Deliver the Triton destination-passing entry `run(hidden_states, residual, weight, output)` for the fixed card workloads in Worked Example. `eval/bench.py` supplies the timing boundary and `eval/leaderboard.py` supplies the definition judge and integrity checks.
- [ESTIMATE, configured objective in task/task.toml] The machine-read threshold above is the configured device target. [MEASURED, arch_baseline.json] The B200 scoring reference `T_b` is 0.0062792266902288955 ms over the workload group in the CUPTI kernel-span window.
- Use SM100/SM100a for the B200 export and SM103 for local launch, correctness, and diagnostics. Use the budgets in `prior/HARDWARE.md` on both devices, including the effective SM limit and B200-normalized capacity. Use official B200 SOL and full workload coverage for candidate ranking.

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Storage | Contract |
| --- | --- | --- | --- |
| `hidden_states`, `residual` | `[B, H]` | BF16 | Read-only |
| `weight` | `[H]` | BF16 | Read-only and shared across rows |
| `output` | `[B, H]` | BF16 | Preallocated destination |

- Form `x[b,h] = FP32(hidden_states[b,h]) + FP32(residual[b,h])`. Compute `r[b] = rsqrt(mean_h(x[b,h]^2) + epsilon)` in FP32. Write `BF16((x[b,h] * r[b]) * FP32(weight[h]))` at every logical output position. Use the card's epsilon in Worked Example.

## 2. Decision DAG + phase order

- **M0** — D0.1 → M0-gate. D0.1 is the root and the only decision.
- [MEASURED, prior/B200_CAMPAIGN.json] Official B200 submission 107847 achieved SOL 0.530056 with 7/7 timed workloads. It is the architecture comparator. Worked Example pairs the exact archived source's per-workload launch trace with its SM100 compiler metadata.
- [MEASURED, arch_baseline.json] The scoring reference has a timing record and an empty NCU signature. Use the launch and compiler observations of the architecture comparator for structural checks. No official per-launch trace is available.

## 3. Decision details

### M0 — Fused row topology

#### D0.1 Fused row ownership and launch contract

- **Action** — Establish a fused Triton launch with CTA-local FP32 row normalization, disjoint output ownership, and dispatch based on row-grid occupancy and actual tensor layout. [VERIFY: ncu-direct] [SYNC: none] [GATHER: none] [PHASE: none]
- **Purpose** — Keep the sum and normalization statistic inside the CTA and write directly to the destination. A replicated grid exposes independent stripe CTAs when the row grid underfills the SM budget. Independent complete-row tiles provide streaming coverage when the row grid fills the device.
- **Trigger condition** — Consider replicated stripes when the row grid underfills the effective SM limit and the feature width admits a complete disjoint partition. Use whole-row tiles for streaming and guard packed accesses with the actual pointer alignment and strides. Select stride-aware addressing when the packing premises fail. [MEASURED, official 107709] The small-grid failure in Worked Example puts that route first in the same-tree launch smoke. Record the stage of any failure before attributing its cause.
- **Cost** — Each stripe repeats its row's full reduction and activation reads. Grouped streaming tiles can reuse weights and extend activation live ranges. Smaller row tiles can reduce shared scratch and increase the number of CTAs. For each compiled route, use the strictest B200 residency limit across allocated registers, shared memory, warps, threads, and CTAs. Cap any replicated grid with `FK_TARGET_SMS` clamped to the queried count, using the queried count when the override is absent. Ordinary independent row tiles can span waves. Count concurrent CTA allocations and all HBM consumers under `prior/HARDWARE.md`.
- **Depends on** — None. The card interface and Math Spec are inputs.

| Topology contract | Ownership, lifetime, and evidence |
| --- | --- |
| Launch and grid | [MEASURED, 107847 source trace and SM100 build] The reference uses a fused launch for every nonempty workload. Each replicated CTA reduces a complete row and owns a disjoint output stripe. A streaming CTA owns independent complete rows, and masks any invalid tail row. A strided CTA follows the same ownership contract using actual strides. Count a flattened or multidimensional grid by its product. The numeric grid, warp, row-group, replication, and stage values in Worked Example are starting values. Record and explain changes to them by workload. |
| Intermediate consumption-path ledger | FP32 warp partials → same-CTA final row reducer through compiler-managed shared scratch. The CTA owns the buffer from partial write through final reduction. [MEASURED, 107847 SM100 build] The binaries use scalar shared stores and loads and only the small allocation reported in Worked Example. This buffer exchanges row partials. No cross-CTA statistic, activation staging buffer, global intermediate, or TMEM is needed. |
| Issue order and live set | [ESTIMATE, topology budget] Accumulate the row sum-of-squares in FP32 while keeping the residual sums needed for the CTA's output. End the partials' lifetime when the final statistic is available. Retain the statistic and the CTA's owned output values through weighting and BF16 writeback. A spill calls for checking values that outlive the statistic or writeback. All packed data in this path are BF16 with FP32 math. |

#### M0-gate — Gate checklist

- [ ] **Entry prerequisite** [VERIFY: correctness] — On the delivery tree, smoke the failed UUID in Worked Example first. Exercise an initial and repeated call with the card's shape, BF16 dtype, actual strides, pointer alignment, and target prerequisites. Synchronize immediately after each dispatch and record compile, module-load, launch, and synchronization status. Then smoke every official workload and the stride-aware route locally. Cross-compile each dispatched specialization for SM100 and log the selected route and resource metadata. Submit the gate with the same-tree smoke record. The local execution and SM100 build are separate evidence from official B200 execution.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Observe `launches_per_call = 1` on every nonempty workload, matching the 107847 source [MEASURED, GB300 trace in Worked Example]. Use an NCU launch footprint or a per-call launch trace. Count dispatches, including repeated launches of the same kernel. An extra launch fails this line even when device time improves.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] — Compare each workload's grid, block size and total shared bytes with the 107847 record in Worked Example. Verify the grid covers exactly the declared ownership, the replication limit holds, and all tile tails are masked. [ESTIMATE, bounded by the 107847 SM100 build] Budget shared memory to the reference's maximum allocation in Worked Example for the sole reduction buffer. Use compiler metadata when NCU fields are missing. Check B200 residency with observed compiler resources and the hardware limits. A topology mismatch or extra exchange allocation keeps M0 open even with a passing latency.
- [ ] **Correctness** [VERIFY: correctness] — Pass the unchanged card judge and integrity checks on the workload group. Check the suspect dispatch, final valid row, and strided route with sentinel-filled output and guarded padding to expose skipped stores or writes outside the owned output. Official promotion requires complete B200 coverage.

| Ruling | Required record |
| --- | --- |
| PASS | Record the passing reading and evidence source on the gate tree. |
| DEFERRED | Record that the reference meets the line within the same resources, measured local non-response with a mechanism explanation, and a named receiving gate with a falsification experiment. M0 is terminal here. Correctness and structural completion are binary and every applicable line needs a final ruling at M0. |
| INFEASIBLE | Give the metric-by-metric reference comparison and reachability evidence from §6. |
| N/A | Remove a line only when runtime evidence establishes structural inapplicability. |

## 4. Known dead ends

- [MEASURED, official 107709] The failed configuration in Worked Example leaves the exact failure stage unobserved. Reproduce the dispatch and classify the failure before assigning it to compilation, module load, addressing, or launch execution.

## 5. Global correctness / performance gate

- [ESTIMATE, frozen card settings] Require the card's BF16 output shape and dtype, its sanity and integrity checks, and at least 0.99 matched elements per workload under `|actual − ref| ≤ 0.01 + 0.01 × |ref|`. The card judge is authoritative.
- Compare device-window performance with the measured `T_b` values in Worked Example and the group reference in §0. Report it as a health reading at M0. Inspect launch count and dispatch when latency or coverage regresses, and inspect the CTA live set when allocation grows or spills appear. Use official B200 results to decide promotion.

## 6. Rules

- Freeze the entry and resource topology at M0. Use compile and probe self-checks for build deliveries, and submit a gate row by itself. Measure each delivery after green, preserve the performance watermark outside the noise band, and record shared budgets and a joint reading for any bundle.
- Introduce high-risk launch mechanisms individually and run whole-machine smoke after each. If the same bundle fails whole-machine twice, unbundle it before retrying.
- Label observations [MEASURED] with their source and design values [ESTIMATE]. Preserve the card's judge, integrity checks, coverage, and timed window.
- Read the card, permitted local starting code and `prior/` artifacts, and the certified hardware KB. Reuse source only under a permitting license. Oracle and sealed source are off limits to the student. Reject kernel-body disclosures and public code copied into the milestone, KB, or probes under POLICY §4.
- INFEASIBLE must pass the driver's reachability check and be reported through the meta diagnosis. Give a metric-by-metric comparison before stopping. A reference pass in the same resource envelope calls for further diagnosis.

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

- [MEASURED, eval/leaderboard/problem.json] `H = 2048` and `epsilon = 1e-6`. The workload UUIDs and device `T_b` below come from the same card.
- [MEASURED, 107847 source trace and SM100 build] The archived source matches campaign SHA-256 `c3181cada0e6dfff84c6711853d458b210bdf3e00f33251dd4b3540597c3c265`. A Triton 3.6.0 launch trace on GB300 with `FK_TARGET_SMS=148` ran each card workload. The same JIT specializations cross-compiled for SM100. Each observed call launched once. The reference used 128 threads per CTA and a single stage across the group. The largest SM100 shared allocation was 32 B per CTA. Its SM100 binaries showed no local-memory load or store instructions.

| Workload | Batch | Official UUID | `T_b` (device ms) | 107847 ownership | Reference grid (CTAs) | Reference SM100 shared (B/CTA) |
| --- | ---: | --- | ---: | --- | ---: | ---: |
| wl0 | 6 | `906efdc6-aa3b-4b4f-a291-3a2be509d354` | 0.00328 | 8 stripes/row | 48 | 16 |
| wl1 | 1 | `1526086b-0c06-41a1-b7b9-47b5cfc830d7` | 0.003264 | 16 stripes/row | 16 | 16 |
| wl2 | 34 | `78c9b621-e151-4fb2-9162-f1b39afe573a` | 0.0031995 | 4 stripes/row | 136 | 16 |
| wl3 | 79 | `7fd454c3-9611-4376-a920-3d1c30639790` | 0.003072 | 1 stripe/row | 79 | 16 |
| wl4 | 16254 | `724a6dfa-06ff-45b7-9972-d174a0e23737` | 0.0385445 | 2 rows/CTA | 8127 | 32 |
| wl5 | 12383 | `5ede385e-9b04-4b49-903f-375a5180d815` | 0.0318875 | 2 rows/CTA, 1 valid row in final tile | 6192 | 32 |
| wl6 | 64 | `1602b8db-16e2-4d3f-b63d-68d4ee32e2cc` | 0.002976 | 2 stripes/row | 128 | 16 |

- [MEASURED, official 107709] SOL 0.475321 with 6/7 timed and `RUNTIME_ERROR` on wl1. Smoke batch 1 first. The 107847 worktree completed both a first and a repeat call on GB300 with card inputs and with a separate mixed-stride, offset-pointer case.
- [MEASURED, local trace and SM100 build of source b569edf3cfe3fd772e26df47673c3a35409d46270eca684d90f90b874dc7eea3] The pending 107944 source also completed both wl1 calls for each layout and all seven dense cases locally. Its dense wl1 launch used 8 CTAs × 256 threads and 32 B shared per CTA on the SM100 build. Its strided wl1 launch used 1 CTA × 128 threads and 16 B shared. Its streaming grids used 16254 and 12383 CTAs for wl4 and wl5, with 128 threads and 16 B per CTA. [ESTIMATE] Check the batch-1 replication tradeoff and the streaming grid's larger CTA count against 107847 on official B200. The local trace establishes the geometry and the official test establishes the performance effect.
- [MEASURED, official campaign] Submission 106232 remains the best full seed at SOL 0.615563. The public B200 leader is 0.721444. The official outcome of 107944 is pending in the supplied feedback.
