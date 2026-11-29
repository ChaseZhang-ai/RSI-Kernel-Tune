# rsi-fb-006 milestone

## 0. Problem statement and target

- **Operator and scope** — Destination-passing dense FP16 GEMM over the frozen SOL-ExecBench workload group in `eval/leaderboard/problem.json`. The card supplies the exact inputs, layout, dtype and correctness judge.
- **Reference** — [MEASURED, `arch_baseline.json`] Official B200 scoring reference \(T_b\), device-window geometric mean 0.026853391085167714 ms. Use the card's board rows by workload UUID for individual timings. The eager definition supplies the output reference.
- **Target** — [MEASURED, `student/governor_ledger.jsonl`] The run's configured device-window threshold is 0.0084020424 ms. Evaluate the same workload group using the same CUPTI kernel-span window. Official B200 SOL and full timing coverage determine campaign results.

target_ms: 0.0084020424

target_window: device

- **Hardware** — Grade on B200 SM100/SM100a. Use the locked GB300 runner for execution and correctness evidence. Apply the B200 ceilings in `prior/HARDWARE.md` to both targets, including rounded shared-memory, register and TMEM allocations for concurrent CTAs, clusters, and total live HBM including the harness. Cap persistent workers by the available output tiles and the queried SM count clamped by `FK_TARGET_SMS` when set.

## 1. Problem contract (Math Spec)

- `run(A, B, C)` writes the supplied destination. For \(A[M,K]\) and \(B[N,K]\), each valid output is \(C_{ij} = \sum_k A_{ik} B_{jk}\) in FP16 storage. Preserve strides, destination ownership, and input immutability. The empty-row case has no output work.

## 2. Decision DAG + phase order

- **M0** — D0.1 → D0.2 → M0-gate. Preserve the delivered D0.1 checkpoint. D0.2 certifies its resource topology on that tree before the separate gate row.
- **Reference evidence** — `arch_baseline.json` and the exact card UUIDs in Worked Example supply B200 timing. `prior/B200_CAMPAIGN.json` supplies official coverage and failure history by source. The B200 archive contains no kernel signatures, instruction footprints, or live-range captures. For the topology predicates use SM100 compiled evidence and route-scoped GB300 execution. Record these as evidence about the delivered implementation. Require a same-UUID B200 reference capture before claiming a reference resource or schedule match.

## 3. Decision details

### D0.1 Deliver the runnable foundation

- **Action** — Use the delivered destination-passing tree, with vector reductions, CTA-local split-K dot, warp-specialized descriptor-fed dot and compiler-managed persistent descriptor-fed dot dispatched by the card's layout and row regime.
- **Purpose** — Preserve full workload coverage and isolate the large-row dispatch that changed following the official launch failure listed in Worked Example.
- **Trigger condition** — M0 foundation delivery. The current run's D0.1 KEEP identifies the tree to certify.
- **Cost** — The dot routes spend on-chip storage on staged inputs, reduction state or writeback according to the route. The persistent paths share the B200 worker budget.
- **Depends on** — None.
- **Verification** — [VERIFY: correctness] Use the card's complete destination-passing judge.

### D0.2 Certify the delivered resource topology by route

- **Action** — Freeze the D0.1 buffer, consumer, issue order and live-set contract at M0 closure using the UUID-matched evidence rows in Worked Example.
- **Purpose** — Detect an incorrect dispatch, unexpected staging or exhausted residency that full-workload numerical correctness can miss. Preserve the evidence needed to attribute the previous official failure to its actual route.
- **Trigger condition** — After D0.1 KEEP and before M0-gate. Begin with the workload that returned a runtime error on the previous official source. Then check every distinct official dispatch variant and the guarded stride route separately.
- **Cost** — One compiled-resource and execution record per route. The inventory below accounts for storage that can coexist within a CTA. Account for allocator rounding, compiler padding, local stack and spills at the corresponding segment. The most constrained of shared memory, registers, TMEM, threads and resident CTAs determines occupancy.
- **Depends on** — ⇐ D0.1.
- **Verification** — [VERIFY: correctness] A route-scoped GPU probe checks launch identity, output and handoff/resource predicates. Include the SM100 compiler report and, where available, route-scoped NCU evidence. Keep the instruction transcription as supporting evidence.

**Architecture predicates** — [ESTIMATE] The checked-in seed and the delivered D0.1 tree give the following inventory. The compiled large-row evidence is in Worked Example. Each nonempty dispatch uses one result kernel, with no inter-kernel workspace. Keep each row or tile's whole reduction within its CTA and convert the FP32 reduction result at FP16 writeback. The intermediate MMA consumption-path ledger is **none**. An accumulator feeds further accumulation or the epilogue without becoming a later MMA input. [GATHER: none] Addressing is affine. [PHASE: none] There are no alternating same-role MMA consumers.

| Route | Buffer ownership, access and residency | Wait, issue and live-set contract |
|---|---|---|
| Vector reductions | CTA-local FP32 reduction with compiler-managed cross-thread scratch if required. Inspect compiled load, reduction and output-store paths. | Operands and partial sums are live during reduction. Only the merged result and store addresses survive to conversion and writeback. |
| CTA-local split-K and stride guard | CTA-private compiler-managed operand staging and reduction scratch. Local partials merge in FP32 before output. Record both instruction families for each allocated exchange buffer and the actual dot accumulator placement from the binary. | Pair each operand-ready wait with its consumed reduction slice. Keep shared storage until its last reader, and release partials after the local merge. Record the compiler's prologue and live-set segments for each variant. |
| Explicit warp-specialized dot [SYNC: mbarrier-pipeline] | CTA-owned A/B rings use TMA writes and MMA shared-descriptor reads. Paired ready/free barrier state lives with the slots. The FP32 tile stays in CTA-owned TMEM until epilogue readout. Register-to-shared writeback staging feeds shared-to-global TMA, with no further MMA consumer. | Producer may fill initially free input slots ahead of the first consumer wait. The consumer waits for both operands of its current slice, and MMA retirement frees that generation before the producer can overwrite it. The consumer waits for the prior output tile in a reused TMEM slot to be released. The epilogue waits for the final MMA of its current output tile, drains the previous store before overwriting staging, and releases the tile after the final TMEM readout. Free accumulator slots allow overlap with subsequent tile work. |
| Compiler-managed persistent dot | CTA-owned A/B stages use TMA writes and MMA shared-descriptor reads. FP32 reduction lives in TMEM. Epilogue reads TMEM into registers, converts and uses masked vector global stores. Confirm shared allocations correspond to operand staging and synchronization state. | Prefill the compiled prologue's input stages. The current slice waits for its own A/B transfers. A later slice can be supplied during earlier MMA work until slot reuse requires retirement of the preceding generation. Read out the current tile after its final MMA. Retire FP32 values at conversion and exclude a carry of the prior tile's values into the next tile's accumulation. |

- **Segmented resource record** — Pair each compiled wait with its tile or slice and slot generation. For supply, record address, descriptor and barrier temporaries coexisting with live shared stages. For MMA, record current slice addressing and handoff state plus the accumulator placement. For merge or epilogue, count overlapping partials or the current FP32 readout, packed FP16, address and store state. Report each segment's peak live non-accumulator words and use the allocation-derived ceiling in Worked Example where available. Verify that retired fragments and prior store generations do not overlap incorrectly. For split-K scratch and any exchange face that lacks direct reference coverage, record write/read atoms from the delivered binary and the matched local shared wavefront counts when applicable.
- **Candidate and falsification** — [ESTIMATE] A different slot count, staging face, or accumulator residency is a candidate only if matched evidence falsifies this contract and a later diagnosis prices reopening. On a live-set miss, check for retention beyond the final pack or store use, then for overlapping address and barrier temporaries. A repeated spill or capacity miss with the intended live ranges falsifies the resource account. Report the failing route and segment.

#### M0 Gate

- [ ] **Whole-machine smoke certificate** — Probe every delivered kernel route at a real card shape where applicable. Require successful lowering and launch, including the previously failing official workload and the guarded-stride launch.
- [ ] **Correctness** [VERIFY: correctness] — Full card judge passes, with the previously failing workload identified by UUID. Preserve the card's inputs, correctness checks, coverage and timing protocol.
- [ ] **Topology mechanism-verification line** [VERIFY: correctness] — Require a PASS from the route-scoped GPU probe paired with the SM100 compiler report. The reported route and output ownership must match, each declared buffer path and generation handoff must be present, and the rounded concurrent allocations must fit the B200 ceilings. The persistent path's worker count must obey the device and tile bounds. A missing route, wrong wait target, premature stage overwrite, extra launch, or spill/capacity miss falsifies the applicable predicate. A different B200 reference route yields a documented contrast in the evidence record only once its actual signature is available.
- [ ] **Tensor mechanism-verification line** [VERIFY: ncu-direct] — On matched MMA sentinels require active tensor instructions and check zero local spill sectors for the staged paths against their compiled live-set account. Use the local split-K sanity floor in Worked Example only for its matched sentinel. For explicit warp-specialized handoff, record `stall_barrier` by route alongside tensor activity as advisory attribution. With a missing B200 counter capture, use the probe's actual ready/free generation and wait-target verification for closure.
- **Rulings** — PASS records the measured job and value or probe verdict in one line. A correctness pass with a mechanism miss leaves the gate open. DEFERRED requires measured same-envelope reference reachability, measured local nonresponse with an explanation, and a named receiving gate and falsification test. Correctness and structural completion are binary. N/A removes only a structurally inapplicable metric discovered at runtime. INFEASIBLE uses §6. Settle every applicable line at the final gate.

## 4. Known dead ends

- [MEASURED, `prior/B200_CAMPAIGN.json`] The seed's official submission had an uncovered runtime-error case under its explicit warp-specialized large-row route. Worked Example records the source identity and workload. The grader supplied no fault detail. The local seed memcheck and the later D0.1 full-card PASS apply to their respective trees and runner.

## 5. Global correctness / performance gate

- **Correctness** — Use the unchanged SOL-ExecBench judge and its configured tolerances from `eval/leaderboard.py`, with full workload coverage and destination-passing semantics.
- **Timing** — Record the unchanged device-window geometric mean. M0 closes on correctness, architecture conformance and mechanism evidence. The global stop threshold is in §0 and official SOL requires a complete correctness-qualified B200 evaluation.

## 6. Rules

- Deliver any dependency-respecting slice or the whole decision. In the build phase, compile, probe and record NEUTRAL for substeps. Gate rows are separate acceptance actions. Once green, measure each changed tree once and reuse the existing reading for evidence-only gate rows.
- Revert independent regressions outside run noise. For a bundle, join the decision IDs with `+` and record the shared resource budget and parameters. Attribute the measured result to the bundle. If the same bundle fails the whole-machine check twice, unbundle before retrying, record any triggered placeholder and its restoration, and clear the placeholder ledger before closure. Smoke each newly mounted high-risk mechanism before mounting another.
- Label observed figures [MEASURED] with the job or artifact and tag derived limits [ESTIMATE] with their basis. Freeze the M0 topology at its gate. Record lever tuning as separate declared decisions and distinguish B200 reference measurements, SM100 compiler evidence and GB300 execution.
- Read the checked-in implementation, card, and licensed local material. Use the prior source for comparison under its recorded license status. Keep oracle, sealed and reference source paths from `loop.toml` off limits to the student. Reject copied online or unlicensed code and kernel bodies in milestone text. Put operator-agnostic hardware-interface examples in the KB with GPU certification.
- **INFEASIBLE** — Compare the failed metric to the reference metric by metric. A same-envelope reference success establishes reachability. Only a meta diagnosis can stop the loop for infeasibility, with BLOCKED reachability and [ESTIMATE] `floor_opt > target × 1.20` under the policy.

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

**Route sentinels** — [MEASURED, `eval/leaderboard/problem.json`, `group[].sol_board`] Join each row by its exact workload UUID. The dispatch and launch columns are [ESTIMATE] source-derived from the delivered D0.1 tree. The frozen card has 29 workloads, with \(N=2048\) and \(K=4096\) [MEASURED, card definition]. Coverage is over the entire group.

| D0.1 route | Sentinel and M | Workload UUID | Official B200 \(T_b\) (ms) | Initial CTA configuration |
|---|---|---|---:|---|
| Single-row vector | wl1, 1 | `ff70a7abf26848aba6424c7571f777d4` | 0.014912 | 4 columns, 8 warps |
| Two-row vector | wl15, 2 | `05961b272663429c878b1d87511f274f` | 0.014912 | 2 columns, 4 warps |
| Local split-K, weights first | wl0, 6 | `bcc2cc41b7464e54b0c4d11e65da96d8` | 0.0151365 | Through M=16, tile 16×16×128, 8 K partitions, 4 warps, 3 stages |
| Local split-K, activations first | wl9, 17 | `f3fc0b3875a240289fa1cee3be00d318` | 0.010880 | M=17–32, tile 32×16×128, 8 K partitions, 8 warps, 3 stages |
| Explicit TMA, per tile | wl2, 34 | `f4513ae887ae4d42946dcf6630671c22` | 0.013216 | M=33–192, tile 64×64×128, 5 input stages, 1 TMEM slot |
| Explicit TMA, persistent | wl18, 289 | `b1b357ea7c98484491f5baed129223e1` | 0.012448 | M=193–512, tile 128×64×128, 4 input stages, 2 TMEM slots |
| Explicit TMA, persistent | wl3, 969 | `e5931dc39ece4669b866483e6e2d6773` | 0.020672 | M=513–1024, tile 128×128×64, 6 input stages, 2 TMEM slots |
| Compiler-managed TMA, persistent | wl26, 11006 | `5ead6f71a44e46e2968fe3da8124b6af` | 0.1343205 | M>1024, tile 128×256×64, 8 warps, 4 stages, grouping 8 |
| Stride/alignment guard | Separate guarded case | — | — | Tile 32×64×64, 4 warps, 3 stages, per-tile grid. Takes precedence on a noncontiguous or insufficiently aligned call. |

- **Failure and coverage** — [MEASURED, official submission 106684, `prior/B200_CAMPAIGN.json`] Source SHA-256 `60b974dd83cc15e8944ab4bedbf6f54d8c88d05e729bd1b21d4d292a23d4e25d` timed 28 of 29 and reported RUNTIME_ERROR at wl26. The leader SOL is 1.0 and no campaign-best full-coverage B200 SOL is recorded. [MEASURED, GB300 job 1795797233] Seed wl26 memcheck had zero errors. [MEASURED, GB300 job 1795797536] Delivered D0.1 tree `d5a049292d64` passed the full card. Official evaluation of that tree remains pending.
- **Split-K evidence** — [MEASURED, GB300 job 1795798364] At wl0, the delivered route runs grid \((1,128,1)\), block \((128,1,1)\), 131,072 dynamic shared bytes, and zero local load/store spill sectors. The ledger summarizes `tensor_pct` as 4.89%. [ESTIMATE] A positive tensor-activity floor checks that tensor work executes on this sentinel and allows ordinary measurement variation. Use the same launch scope when comparing values.
- **Explicit TMA bill** — [ESTIMATE] The three routes request 4 epilogue warps plus a producer and an MMA warp before compiler padding. With stage depth \(S\), TMEM slots \(Q\), and one full-width FP16 shared epilogue tile, the payload is \(2(T_M+T_N)T_K S + 2T_MT_N + 16(S+Q)\) bytes. It gives 172,128, 213,088 and 229,504 bytes before padding. The nominal TMEM column counts before rounding are 64, 128 and 256. Use actual launch metadata for allocation and residency. Prologue starts with an empty ring and permits up to \(S\) supplied slices, with one complete A/B slice needed for the first consumer wait.
- **Largest route bill** — [MEASURED, D0.1 Triton 3.6 compilation] The run's cached SM103 large-route TTIR cross-compiles to SM100a. Kernel metadata reports 196,656 dynamic shared bytes, 256 TMEM columns, 8 warps, and zero global scratch bytes. The cubin reports 170 allocated registers per thread and zero stack/local bytes. The compiler's shared figure consists of [ESTIMATE] 196,608 bytes for four simultaneous A/B slice pairs and 48 bytes of synchronization state. Budget additional static overhead from launch metadata. [ESTIMATE] At most one resident CTA per SM by shared memory alone, even before rounding. The compiled allocation gives a conservative outer bound of 170 live vector register words per thread across all supply, MMA and epilogue segments. Check each segment's actual peak and report uniform register words separately. The epilogue is the peak-risk segment because of the TMEM readout and conversion.
- **Largest route access and order** — [MEASURED, D0.1 SM103 compiler PTX] The compiled mainloop has TMA input transfers into shared memory, shared-descriptor tensor MMA, retirement handoffs, a TMEM readout and masked vector writeback. The prologue issues three A/B pairs before the first operand-ready wait. In steady state the same-slice ready wait precedes MMA, its completion is published for retirement, and later supply slots provide lookahead. The final accumulator wait precedes the current tile's readout. Check the executed generations at wl26 and carry the corresponding SM100 footprint in the probe evidence.
- **Target bounds** — [MEASURED, B200 hardware limits in `prior/HARDWARE.md`] 48 KiB default shared per CTA, 227 KiB opt-in per CTA, 228 KiB per SM, 65,536 registers per SM, 255 registers per thread, 64 resident warps, 2,048 resident threads and 32 resident CTAs per SM, 1,024 threads per CTA, portable clusters up to 8 CTAs, and 512 TMEM columns per SM. [MEASURED, configured B200 profile] The local worker cap is 148 and the HBM budget is 180,000,000,000 bytes including reference, harness and native allocations. Keep headroom and account for allocation granularity.
