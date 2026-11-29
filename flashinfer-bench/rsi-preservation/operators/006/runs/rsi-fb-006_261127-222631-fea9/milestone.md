# rsi-fb-006 milestone

## 0. Problem statement and target

- **Scope** — Destination-passing FP16 GEMM on the frozen SOL-ExecBench workload group in `eval/leaderboard/problem.json`. The official device is B200. Use GB300 for local correctness and diagnostics under the B200 limits in `prior/HARDWARE.md`.
- **Timing reference** — [MEASURED, `arch_baseline.json`] The B200 scoring baseline has a device-window geometric mean of 0.026853391085167714 ms. It supplies timing only. The archive's NCU and kernel tables are empty. The eager card definition supplies the numeric reference.
- **Target** — [MEASURED, `student/governor_ledger.jsonl`] Use the configured device-window threshold, anchored to the official card's SOL times.

target_ms: 0.0084020424
target_window: device

## 1. Problem contract (Math Spec)

- `run(A, B, C)` writes `C = A @ B.T` into the supplied destination. For FP16 `A[M,K]`, `B[N,K]` and `C[M,N]`, each `C[i,j]` is the sum of `A[i,k] × B[j,k]` over K, within the card's tolerance. Respect tensor strides, destination bounds and input immutability. An empty destination requires no launch.

## 2. Decision DAG + phase order

- **M0** — D0.1 → M0-gate. The existing D0.1 KEEP supplies the runnable tree. Certify the topology and submit the M0 gate on that tree.

## 3. Decision details

### D0.1 Certify the delivered topology by launch route

- **Action** — Document and certify the delivered destination ownership, shared-resource paths, handoffs and live sets for each route, with separate launch checks for the complete-tile prefix, partial-row tail and exact single-row GEMV.
- **Purpose** — Localize runtime failures to a launch and establish that each route uses the intended precision, output bounds and resources before M0 closes.
- **Trigger condition** — A D0.1 KEEP exists and M0 still needs route-scoped certification. Start with the official runtime-error cases in Worked Example.
- **Cost** — One synchronized GPU smoke record and one matching SM100 compile record per selected launch. Attribute allocations to each launch and account for simultaneous resident CTAs, including rounded registers and TMEM, shared memory and opt-in, and HBM headroom.
- **Depends on** — None.
- **Verification** — [VERIFY: correctness] Bind runtime records and compiled observations to the same source hash, workload UUID, dtype, exact shapes, strides and alignment, selected symbol and launch geometry. Use a separate record per launch and match its compiled resource metadata. GB300 results establish local execution. Official B200 runtime coverage is established by the grader.

**Output ownership** — Every nonempty route writes FP16 directly into its assigned destination rows after FP32 accumulation. The explicit large-row route gives complete tiles to the TMA kernel and sends only the remaining rows to the masked dot kernel. Their row ranges are disjoint and cover the destination. The masked route uses the original tensor strides and masks the final partial tile on A loads and C stores. There is no inter-kernel workspace. The intermediate consumption ledger for an MMA result used as a later MMA operand is empty. [GATHER: none] The input addresses are affine. [PHASE: none] The explicit pipeline has one MMA consumer role.

| Route | Shared ownership and access paths | Issue order and live sets |
|---|---|---|
| GEMV and reused-weight vector | [MEASURED, SM100 compilation in Worked Example] The CTA owns the FP32 reduction scratch from partial publication to merge, using shared stores and loads. | Load the weight and current activation fragments, reduce FP32 partials within the owning CTA and release the partials on merge. The reused-weight route keeps its weight fragment across assigned rows. Convert the merged output once. |
| CTA-local split-K | [MEASURED, SM100 compilation in Worked Example] CTA-private input staging uses async copies and matrix loads. Layout and partial-result exchanges use matrix or ordinary shared stores and loads. | Prefetch operand pairs in the prologue. Consume the current pair after its wait while a later pair is in flight. Drain before merging register-resident FP32 partials and converting. |
| Masked dot for the tail and the stride guard | [MEASURED, SM100 compilation in Worked Example] The CTA owns staged operands and local layout-conversion scratch through their last reads. The contiguous tail specialization uses async copies and matrix loads, register FP32 accumulators and masked global stores. A strided operand may use global loads and shared stores before matrix loads. | Pair the oldest available prefetch with the current dot and keep the later prefetch in flight where the compiled route supports it. Drain pending transfers at the end of the reduction. End the FP32 fragment lifetime at conversion. |
| Descriptor-fed dot [SYNC: mbarrier-pipeline] | [MEASURED, SM100 compilation in Worked Example] The producer writes CTA-private A/B rings with TMA. The MMA role reads them through shared descriptors and owns the FP32 TMEM slots. The epilogue reads TMEM and owns a sliced FP16 shared stage from vector write through TMA store retirement. | The producer can fill free input slots before the first MMA. The consumer waits for the current output tile's current K slice, while supply can fill a later slot. On wraparound, supply waits for the previous generation's MMA to retire. The epilogue waits for the current tile's final MMA and releases its slot after its last TMEM read. With a free accumulator slot, conversion of the completed tile can overlap MMA for the next tile. The epilogue waits for the previous TMA reader before reusing the output stage and drains the final store. |

**Live-set budget and falsification** — Supply may hold current address, descriptor and barrier temporaries alongside its input stages. Compute may hold current operands and handoff state alongside the FP32 accumulator. Merge and epilogue may hold the current partial or readout, the converted fragment and store addresses. Conversion ends the upstream FP32 register view. Use each compiled route's whole-kernel register bound in Worked Example as a conservative bound for its non-accumulator set and verify zero local-memory spills. If the budget fails, check retained conversion fragments and then overlapping address and handoff temporaries. A wrong buffer owner, wait generation, unexpected launch, spill or resource overrun falsifies the applicable predicate. Any proposed topology change after a miss is an [ESTIMATE] candidate for priced diagnosis.

#### M0 Gate

- [ ] **Whole-machine smoke certificate** [VERIFY: correctness] — Lower and complete every delivered route at a real card shape, with the synthetic stride guard recorded separately. Require job-backed, independently synchronized launch records for the complete-tile main and the partial-row tail of the large-row failure case, and for the exact-shape GEMV failure case. Check the public dispatch and isolated destination ownership, including that the main leaves tail rows untouched and the tail leaves prefix rows unchanged. File the three results separately.
- [ ] **Correctness** [VERIFY: correctness] — Require the unchanged full-card numeric and integrity judge to pass on the certified source.
- [ ] **Topology mechanism-verification line** [VERIFY: correctness] — Require PASS of each route-matched smoke check with its SM100 compile evidence. Check launch geometry, row bounds, buffer paths, compiled precision, handoff generations and spill-free resource fit against D0.1 and Worked Example. The persistent launch is bounded by the tile count and the queried SM count clamped by `FK_TARGET_SMS` when set. Missing evidence for a required launch or a failed predicate keeps M0 open.
- [ ] **Sync mechanism-verification line** [VERIFY: ncu-direct] — On the descriptor-fed prefix, collect route-scoped `tensor_pct` where NCU is usable and require positive activity [ESTIMATE, active tensor MMA sanity bound]. Record `stall_barrier` for attribution. The timing-only archive supplies no counter band. Verify the current-slice and prior-generation handoffs from the matching compiled report and route probe. Use that probe's verdict when counters are unavailable.
- **Rulings** — PASS records the job and observation in one [MEASURED] line. DEFERRED requires measured reference reachability in the same resource envelope, measured local nonresponse with a mechanism explanation, and a named receiving gate with a falsification test. Correctness and structural completion are binary. N/A applies only to a structurally inapplicable predicate. Settle every applicable line at M0, the final gate, or refer an INFEASIBLE ruling to meta under §6.

## 4. Known dead ends

- [MEASURED, `prior/B200_CAMPAIGN.json` and live B200 feedback] Official runtime-error receipts identify a failing workload and source. Use the route checks in Worked Example to locate the failure. A reduced local memcheck and compile success alone leave that question open.

## 5. Global correctness / performance gate

- **Correctness** — Use the unmodified SOL-ExecBench workload group, tolerances and integrity checks in `eval/leaderboard.py`.
- **Timing** — Record the official card's device-window geometric mean using its CUPTI kernel-span protocol. Use §0 for the stop threshold. M0 closes on the evidence checklist. Rank candidates by correctness-qualified official B200 SOL.

## 6. Rules

- Deliver in dependency order. Compile and probe each build step. Before the M0 gate, smoke high-risk mechanisms individually as they enter the runnable tree. After green, use same-tree readings for evidence-only delivery and measure independently changed trees. If a bundle fails whole-machine verification twice, unbundle before retrying and track any triggered placeholder until restored.
- Freeze the API and topology at M0 closure. Record measurements with a job or artifact and derived values with their basis. Use the certified KB for hardware-interface recipes. Reuse prior code only with a permitting license. Keep kernel bodies and copied online code out of this milestone.
- **INFEASIBLE** — Compare the failed mechanism against a same-resource reference and send the metric-by-metric record to meta for a ruling. The policy requires BLOCKED reachability and the [ESTIMATE] `floor_opt > target × 1.20` test.

### Tightness rules for performance metric lines

Performance metric lines may appear in early milestones in a relaxed form as health checks, but
**the comment must state what exactly is being caught and what is let through**; the tightened
version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
INFEASIBLE.

Performance relaxation during the rebuild phase is distinguished by companion group, not applied
across the board: **intermediate commits inside a companion group** (declared in the ledger) are
expected to regress (let through, not refined; the performance account is settled in full at the group's
end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can be
estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
this step before freezing, rather than letting it through and freezing.
**Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
implementation" cannot be told apart from "the concept is useless at this shape", so no forced
judgment — just A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid /
binary throughout, with no relaxed version and no deferral.

## Worked Example

- **Frozen workloads** — [MEASURED, `eval/leaderboard/problem.json`] All 29 workload UUIDs use `N=2048`, `K=4096` and FP16 input and destination. The row counts below follow card order within each range. For the exact failure cases use the card's contiguous layout and seed, and record actual strides and the delivered dispatch's 16-byte alignment check.

| Card cases | M in card order |
|---|---|
| wl0–wl9 | 6, 1, 34, 969, 16, 15, 15813, 11938, 64, 17 |
| wl10–wl19 | 952, 172, 16294, 12251, 63, 2, 93, 4, 289, 5 |
| wl20–wl28 | 25, 8, 492, 14915, 32, 12853, 11006, 8828, 128 |

- **Priority evidence** — [MEASURED, official SOL Bench 106684, `prior/B200_CAMPAIGN.json`] Reported SOL 0.4687 with 28 of 29 workloads timed. `wl26` (`5ead6f71a44e46e2968fe3da8124b6af`, `M=11006`) returned `RUNTIME_ERROR`. Check the prefix independently with A and C descriptors bounded to rows `[0,10880)` and then the masked 126-row tail `[10880,11006)` with full N and K. [ESTIMATE, derived from the delivered 128-row main tile and the card's M] The prefix has 85 complete row tiles.
- **Exact GEMV evidence** — [MEASURED, official SOL Bench 107629, `prior/B200_CAMPAIGN.json`] Reported SOL 0.445785 with 28 of 29 workloads timed. `wl1` (`ff70a7abf26848aba6424c7571f777d4`, `M=1`) returned `RUNTIME_ERROR`. Check the standalone GEMV launch on `A[1,4096]`, `B[2048,4096]` and `C[1,2048]`, including the cross-warp reduction scratch and the whole destination write.
- **Campaign state** — [MEASURED, live B200 feedback] The latest completed submission 107661 reported 0.410572 and reproduced the `wl1` runtime error among its three failures. Submission 107723 for delivered tree `ec97ebfd70aa751dd428d0fe4ccaa7e8a5e0f86d` is pending. The public leader is 1.0, and a full-coverage campaign score is pending.
- **Existing local coverage** — [MEASURED, GB300 job 1795820483 and `student/status.jsonl`] The delivered D0.1 tree passed all 29 workloads. [MEASURED, GB300 job 1795820042] The earlier `wl26` seed memcheck reported zero errors. The separate synchronized route smoke records are required for M0 closure.
- **Compiled evidence** — [MEASURED, Triton SM100 offline compile and disassembly, `/tmp/rsi-fb006-d01-sm100-j41i6y8v/compile.jsonl` and adjacent cubins] The capture follows exact card dispatch and the synthetic stride guard on source SHA-256 `a666cb6da609e1bbaee16c5c6f7c062d30247129fe5e521d9f22aa8b1572f648`. It records distinct main, tail and GEMV specializations. The main lowers to TMA and FP16 `tcgen05.mma` with FP32 TMEM accumulation. The tail lowers to FP16 `mma.sync` with FP32 register accumulation. GEMV lowers to FP32 arithmetic and a CTA reduction. No packed INT4, native INT4 or NVFP4 path is selected. Each captured cubin reports zero local and stack bytes. The following grid, block, shared-memory and TMEM values describe the measured compile. Register counts are observations for the ledger.

| Route | Card case | Grid × threads per CTA | Dynamic shared bytes | TMEM columns per CTA | Regs/thread |
|---|---|---:|---:|---:|---:|
| Complete-tile main | wl26, `_matmul` | 148 × 256 | 204,900 | 512 | 255 |
| Masked tail | wl26, `_strided_gemm` | (4,32) × 128 | 24,576 | 0 | 56 |
| GEMV | wl1, `_gemv` | 512 × 256 | 128 | 0 | 36 |
| Reused-weight vector | wl15 | 1,024 × 128 | 32 | 0 | 90 |
| Split-K, weights first | wl0 | (1,128) × 128 | 131,072 | 0 | 150 |
| Split-K, activations first | wl9 | (1,128) × 256 | 196,608 | 0 | 140 |
| Descriptor-fed, per tile | wl2 | 32 × 256 | 172,156 | 64 | 255 |
| Descriptor-fed, persistent | wl18 | 96 × 256 | 213,092 | 128 | 255 |
| Descriptor-fed, wider persistent | wl3 | 128 × 256 | 229,508 | 256 | 255 |
| Stride guard | Synthetic strided A at wl2 shape | (2,32) × 128 | 20,480 | 0 | 96 |

- **Budget** — [ESTIMATE, compiled footprints above and B200 hardware policy] Shared memory restricts each descriptor-fed CTA to one per SM, and the complete-tile main also consumes the full SM TMEM allocation. The tail and GEMV have zero TMEM and use less than default per-CTA shared memory. Verify actual static shared use, opt-in and rounded residency against `prior/HARDWARE.md`. The SM100 compile establishes compatibility evidence for the captured configurations. The timing-only B200 baseline and the pending official submission leave official execution and SOL to the grader.
