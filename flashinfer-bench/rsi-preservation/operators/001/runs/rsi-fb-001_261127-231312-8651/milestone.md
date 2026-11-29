# Fused Add + RMSNorm milestone

## 0. Problem statement and target

- **Operator** — Implement the card's destination-passing `run(hidden_states, residual, weight, output)` on the caller's CUDA stream for the full workload group in `eval/leaderboard/problem.json`.
- **References** — The frozen SOL-ExecBench `T_b` group device baseline is 0.0062792266902288955 ms [MEASURED, `arch_baseline.json`]. The configured stop is 22.33% of that baseline [ESTIMATE, configured threshold divided by `T_b`]. The timing basis is `cupti_kernel_span`. The in-tree FP32 PyTorch definition is the correctness reference. Use `gpu_entry.sh` and the unchanged card evaluator.
- **Hardware** — Grade on B200 SM100 and use GB300 SM103 for smoke, correctness and diagnostics. Apply the B200 limits in `prior/HARDWARE.md` to both targets, including concurrent CTA residency and allocation granularity. Size SM-dependent work from the queried SM count clamped by `FK_TARGET_SMS` when set. Rank candidates by official B200 SOL with full coverage.

target_ms: 0.0014023456
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Storage and access |
| --- | --- | --- |
| hidden_states, residual | [B, H] | BF16, read-only |
| weight | [H] | BF16, shared across rows, read-only |
| output | [B, H] | BF16, preallocated destination |

For each row, add the input matrices in FP32. Compute the row statistic as the mean of the squared sums across the full width. Add the card epsilon to the statistic before taking its reciprocal square root. Multiply each summed element by that scale and then by its corresponding weight in FP32. Round the result to BF16 for the destination. The Worked Example gives the card constants.

## 2. Decision DAG + phase order

- `M0 → D0.1 → M0-gate`. D0.1 is the sole delivery decision. The gate verifies the delivered topology on its evaluated tree.
- **Reference evidence gap** — `arch_baseline.json` has timing and empty `kernels` and `ncu` records. The B200 scoring baseline's launch split, operand consumption, issue order, live ranges, scratch and stall counters are unverified. The Worked Example distinguishes official coverage, candidate disassembly and candidate runtime evidence. Use candidate resource accounting for the M0 mechanism bounds and keep the reference timing for the configured stop.

## 3. Decision details

### D0.1 Fused Triton topology and route coverage

- **Action** — Freeze a single-launch Triton topology with CTA-owned full-row FP32 statistics, disjoint destination ownership, and an affine stride-aware whole-row route. [VERIFY: ncu-direct]
- **Purpose** — Keep the reduction and its consumers inside one CTA, use SM-capped replication for underfilled aligned or compile-certified dense calls, and extract row parallelism from large aligned calls without a cross-CTA handoff.
- **Trigger condition** — Apply on every nonempty card call. Use sliced ownership for the underfilled dense regime when the specialization supports the actual pointer alignment. Use warp-local streaming for sufficiently populated dense row groups whose participating bases and row pitches support the selected vector width. Dispatch the unreplicated stride-aware route for other calls. Select it from the actual strides and alignment, including output, and exercise it on the failed workload identified in the Worked Example.
- **Cost** — A sliced replica rereads the row and repeats its full statistic, so logical row-input reads and reduction work scale with the replica count [ESTIMATE, full reduction per replica]. Streaming holds a row per participating warp and uses the common logical weight across rows. The stride-aware route trades inter-warp statistic exchange, and sometimes a BF16 layout exchange, for correctness across supported strides. The Worked Example gives the segmented register and shared-memory budgets.
- **Depends on** — none.

**Algorithm and launch contract** [ESTIMATE, route ownership and card interface]

| Route | Launch and ownership | Consumption path |
| --- | --- | --- |
| Sliced row | One warp per CTA. Grid indexed by slice and row. A replica completes the full row statistic and owns one disjoint output slice. Bound replicas by the effective SM count and keep the slices exhaustive. | Warp shuffles finish the statistic. Its inverse RMS and the weights consume only the output owner's summed fragment. Other FP32 fragments retire after contributing to the statistic. |
| Streaming row group | Each CTA owns a group of rows with one warp per row. Mask the input reads and output writes for absent rows in the final group. The finite grid is the ceiling of batch divided by rows per CTA. | Warp-local stripe partials form each row's statistic. Each warp applies its own scale and the column weights before packing and writing that row. |
| Stride-aware row | One CTA per row. Use the actual element strides of both inputs, weight and destination. A wide access requires a valid contiguous span and alignment for its own address. | CTA-local partials produce the row scale. The normalized output goes directly to its owning store lanes or through the CTA-local BF16 layout exchange when the lowering needs a lane remap. |

The inter-kernel ABI is the card's destination only. All intermediates stay within the owning CTA. The MMA-to-MMA consumption-path ledger is empty. Affine addressing and cooperating row-reduction warps give [GATHER: none] [SYNC: none] [PHASE: none]. The shared-memory rendezvous below serve the cooperating warps of the same CTA.

**Issue order and segmented live set** [MEASURED, exact candidate SM100 and SM103 disassembly in Worked Example]. The order records static instruction placement. Segments A through D begin at entry, the first statistic shuffle, reciprocal square root and first BF16 pack respectively.

| Route | A · Feed | B · Reduce | C · Scale | D · Pack and store |
| --- | --- | --- | --- | --- |
| Sliced row | Input loads and FP32 partial formation precede the warp shuffle. The slice's weight loads issue before the shuffle in the measured dense builds. | Current row, current replica. Only the store-owned summed fragment and its weights survive the shuffle chain. | The inverse RMS and weights consume the owned fragment. | BF16 packing ends the corresponding FP32 result's live range. Stores are restricted to the owned slice. |
| Streaming row group | Predicated input loads feed each warp's current row. Initial weight issue precedes the shuffle. | The warp folds its stripes and shuffles its row statistic. The row fragment remains live. | The same row's scale and later weight loads feed the epilogue. | Later weight issue interleaves with BF16 packing in the measured build. Retire each FP32 result at its pack and store only valid rows. |
| Stride-aware row | Input loads feed the FP32 summed fragment and lane-local partials. | Weight issue can interleave with the shuffles. Wait for current-row warp partials, combine them and wait for the same row's published sum. The summed fragment survives both waits. | The inverse RMS and weights consume the summed fragment. | Retire each FP32 result at its pack. If the output layout needs exchange, finish reading the statistic before reusing the shared region. Then publish the current row's packed BF16 data before the store lanes read it. |

The measured candidates use synchronous loads with no async prologue or previous-row wait. The segmented non-accumulator budget uses the measured total live GPR maxima as upper bounds on the non-accumulator subset [ESTIMATE, Worked Example]. If a probe shows spills, first check for extra fragments spanning the statistic or surviving BF16 packing, then shorten their live ranges within the route and rerun the probe. Check rounded concurrent CTA allocation separately.

**CTA-local consumption ledger** [MEASURED, candidate binaries in Worked Example]. Each scratch allocation is accounted for by its scalar consumer.

| Producer → consumer | Shared write → read atoms | Lifetime and falsifier |
| --- | --- | --- |
| Warp partials → row-stat combine | Scalar FP32 STS → LDS | Current-row publication through combine. A separate full-row FP32 buffer exceeds the budget. |
| Row-stat combine → participating warps | Scalar FP32 STS → LDS in the same region | Current-row publication through broadcast consumption. The region can be reused after the statistic readers finish. |
| Packed output → strided store lanes, where needed | Vector STS.128 → LDSM.16.M88.4 | Reuse the region after the statistic, with a rendezvous before overwrite and another before reading packed output. An overlapping stat/pack lifetime or FP32 layout exchange falsifies this budget. |

#### M0-gate

1. [ ] **Whole-machine smoke certificate** [VERIFY: correctness] — On the gate tree, build each dispatched specialization for SM100 and complete the real-shape launches on GB300 through the DPS entry point. Cover the dense routes, streaming tail and focused strided/offset cases from the Worked Example. Synchronize the caller stream and record compile, dispatch and launch outcomes separately.
2. [ ] **Full workload correctness and address coverage** [VERIFY: correctness] — Pass the unchanged card evaluator and integrity checks for the full group. At the focused workload, record dtype, shape, all input and destination strides, pointer alignment, relevant row-start alignment and actual dispatch. Replay dense, independently offset, padded and nonunit-stride cases in the local probe. Check complete destination coverage and input preservation. An unsupported wide access, launch failure or wrong result fails this line.
3. [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Require one device launch per nonempty call [ESTIMATE, fused dispatch] and rule out repeats of the same kernel within one call. Check a scoped per-call launch trace and grid/block footprint for each route against the ownership formulas and Worked Example. For a fixed route, total launches must equal the number of measured calls after excluding warmup. A separate stage or conflicting route falsifies the topology. Use a scoped CUDA activity probe if automatic NCU collection is unavailable.
4. [ ] **Resource conformance** [VERIFY: ncu-direct] — Use scoped NCU measurements or same-tree compiler/launch metadata to check shared footprint and zero spills against the Worked Example bounds. Require zero launch-accounted shared memory on the warp-local paths and at most the corresponding statistic-only or layout-exchange budget on the stride-aware path [ESTIMATE, consumption ledger]. Check the B200 resource envelope for the compiled allocation. Excess workspace, a spill or a footprint above the applicable route budget falsifies the contract. Record disassembly order and liveness as probe evidence.

| Gate ruling | Record |
| --- | --- |
| PASS | Record the result in one line with [MEASURED, job N] evidence. |
| DEFERRED | For an applicable performance line, require measured reference reachability in the same envelope, measured local non-response with mechanism attribution, and a named later gate and lever that can falsify the attribution. Correctness and architecture are binary. M0 is the final structural gate in this DAG and must settle all applicable lines. |
| INFEASIBLE | Supply the metric-by-metric reference comparison and apply §6. |
| N/A | Remove a line only when runtime evidence establishes structural inapplicability. |

## 4. Known dead ends

The official runtime failures in Worked Example identify focused replay cases. Their reports leave the cause open.

## 5. Global correctness / performance gate

- **Correctness** — Apply the card's SOL-ExecBench shape, dtype, finiteness, matched-fraction and integrity checks including fresh inputs. See the Worked Example for numerical defaults and use any workload-specific overrides.
- **Resources** — Use the strictest B200 residency bound from allocation-rounded registers, static and dynamic shared memory, threads, warps and CTAs. The hardware policy also bounds cluster width, TMEM and total live HBM allocations. The D0.1 topology needs neither TMEM nor an inter-kernel workspace. [Hardware policy](prior/HARDWARE.md)
- **Timing** — Report the full-group device geometric mean in the frozen card window against `T_b`. The configured §0 stop is separate from M0's correctness and topology checks. Candidate promotion uses valid official B200 SOL.

## 6. Rules

- Choose delivery granularity within the DAG. Build substeps use compile and probe evidence and are NEUTRAL before whole-machine green. Deliver `M0-gate` as its own acceptance row. Freeze the DPS signature and topology at M0 closure.
- Record one reading per evaluated delivery. Cite [MEASURED] readings by job or official record and give the basis of [ESTIMATE] bounds. Revert meaningful regressions outside declared companion-group intermediates. Join bundled IDs with `+` and record shared budgets and knobs.
- Mount launch-sensitive mechanisms one at a time with a smoke probe for each. If the same bundle FAILs twice in a row, unbundle it per POLICY §3. Track any temporary conservative form with `[PLACEHOLDER: D<x>.<y> → <real form>]` and clear it with `[RESTORED: D<x>.<y>]` before acceptance.
- Read the card, workspace kernel, documented permitted prior inputs, and applicable `hw_kb/` material. Reuse prior code only with license permission. Describe public mechanisms in your own words and certify them on GPU under the KB rules. Reject copied online code, kernel implementation bodies in the milestone, oracle or sealed reference source access, and edits to the protected harness.
- INFEASIBLE requires a metric-by-metric comparison with the reference under the same envelope. Submit any stop through meta's INFEASIBLE diagnosis and the driver's reachability and floor checks.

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

- **Card constants** — [ESTIMATE, fixed card settings] `H = 2048`, `epsilon = 1e-6` and BF16 storage. By evaluator default, at least 0.99 of elements must satisfy `|error| ≤ 0.01 + 0.01 × |reference|`.
- **B200 record** — [MEASURED, submission 107572] 0.492840 SOL with 7/7 workloads timed, establishing coverage for an earlier fused Triton implementation. [MEASURED, submission 106232] The best confirmed seed scored 0.615563 with 7/7 timed. [MEASURED, submission 104624] The public leader scored 0.721444. The warp-local tree below is submission 107729, pending in the supplied snapshot.
- **Focused replay** — [MEASURED, submission 107456] `wl3`, UUID `7fd454c3-9611-4376-a920-3d1c30639790`, reported `RUNTIME_ERROR` and the trial timed 6/7. The error record supplies no causal detail. [MEASURED, submission 107502] `wl3` and `wl6`, UUID `1602b8db-16e2-4d3f-b63d-68d4ee32e2cc`, both reported runtime errors. Replay both dense cases and vary one tensor at a time with a one-element BF16 storage offset or inner stride of 2. Also test padded matrix pitches of 2049 elements [ESTIMATE, diagnostic perturbations]. The local checks log all four pointer residues modulo 16 bytes and each participating stride.
- **Dense dispatch** — The route table uses the local B200 budget of 148 effective SMs [ESTIMATE, scheduling policy]. For the sliced path the starting replicas are capped by the largest power of two that fits the effective SMs per row, with a minimum of one. Streaming starts at four rows per CTA and a 256-column stripe per warp. The wide streaming route requires all four bases and participating row pitches to preserve 16-byte alignment. Offset dense slicing can use a compile-certified narrower access. The starting stage value is one [ESTIMATE, candidate configuration].

| Card case | Batch [ESTIMATE, fixed card inputs] | B200 T_b (ms) [MEASURED, card snapshot] | Dense route and CTA grid [MEASURED, GB300 replay] |
| --- | ---: | ---: | --- |
| wl0 | 6 | 0.003280 | Sliced, 8 × 6 |
| wl1 | 1 | 0.003264 | Sliced, 32 × 1 |
| wl2 | 34 | 0.0031995 | Sliced, 4 × 34 |
| wl3 | 79 | 0.003072 | Stride-aware, 79 |
| wl4 | 16254 | 0.0385445 | Streaming, 4064 |
| wl5 | 12383 | 0.0318875 | Streaming, 3096 |
| wl6 | 64 | 0.002976 | Stride-aware, 64 |

- **Candidate runtime evidence** — [MEASURED, job 1795821595] tree `2428f8f` passed all seven card workloads on GB300. [MEASURED, job 1795821757] the `wl0` scoped NCU capture showed eight launches of the sliced kernel, a 48-CTA grid, 32 threads per CTA, zero static and dynamic shared bytes and zero spill sectors. [MEASURED, patch-time GB300 replay, source SHA-256 `ea03f77feedac481c06d2acaf9cf97cef5ed2f9b03c57e582d33bba6b1d3bbe1`] all seven dense calls and both focused cases with individual pointer offsets, individual nonunit inner strides and padded rows passed synchronized launch, output tolerance and input preservation checks. The offset-dense sliced example at batch 6 used scalar BF16 accesses. The all-offset batch 12383 dispatched to the stride-aware route.
- **Candidate compile evidence** — [MEASURED, patch-time replay of the same SHA, Triton 3.6.0 and nvdisasm 13.1.115] each replay specialization compiled for SM100 and ran as SM103 locally. Columns A–D are maxima of live 32-bit general-purpose registers per lane across the measured builds, including accumulators. Use the maxima as non-accumulator upper bounds [ESTIMATE]. The observed allocation is supplied only as input to padded occupancy arithmetic. All measured builds had zero stack and local bytes and no local spill loads or stores.

| Route and lowering | Threads per CTA | Dynamic shared bytes per CTA | CTA rendezvous | A | B | C | D | Observed max allocated registers per thread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sliced row | 32 | 0 | 0 | 61 | 31 | 36 | 29 | 64 |
| Streaming row group | 128 | 0 | 0 | 82 | 81 | 84 | 83 | 90 |
| Stride-aware row, statistic only | 128 | 16 | 2 | 42 | 41 | 39 | 29 | 47 |
| Stride-aware row, statistic and BF16 exchange | 128 | 4096 | 4 | 37 | 34 | 35 | 28 | 40 |

- **Shared and residency derivation** — [ESTIMATE, measured geometry and scratch lifetimes] the statistic allocation is one FP32 partial per warp with in-place broadcast. The layout-exchange branch uses the larger of that statistic allocation and one BF16 row, since their lifetimes are disjoint. Use 16 B or 4096 B respectively as the launch dynamic bounds for this example. The cubin reports a 1024 B shared field on the stride-aware builds. Budget it conservatively in the B200 residency check along with launch dynamic bytes [MEASURED, cubin resource report]. With a 256-register warp allocation unit, the observed maxima give 2048, 12288, 6144 and 5120 registers per CTA in table order [ESTIMATE, rounded per-warp allocation times CTA warps]. The resulting aggregate B200 residency ceilings are 32, 5, 10 and 12 CTAs per SM before partition or other scheduling limits [ESTIMATE, minimum of the aggregate register, shared-memory, thread, warp and CTA ceilings]. Use the strictest effective limit in §5.
