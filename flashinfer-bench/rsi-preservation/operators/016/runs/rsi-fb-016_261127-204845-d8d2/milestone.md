# Ragged causal grouped-query attention milestone

## 0. Problem statement and target

target_ms: 0.000109712
target_window: device

- The configured device stop target comes from `student/governor_ledger.jsonl` and the run's `task.toml` [ESTIMATE, configured threshold]. M0 closes on correctness and topology evidence.
- The architecture timing reference is official B200 SOL-ExecBench `T_b`, **0.09891694713202798 ms** geometric mean across the complete workload group in the one-call CUPTI kernel-span window [MEASURED, `arch_baseline.json`]. The eager card definition is the equivalence judge.
- Use the B200 target and `prior/HARDWARE.md` resource ceilings in all configurations. Use locked GB300 for local launch, correctness and mechanism evidence. Build the SM100 export specialization separately. Size any SM-scaled resource by the queried SM count capped by `FK_TARGET_SMS` when set. Official B200 full-coverage SOL is the campaign score.

## 1. Problem contract (Math Spec)

- `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` writes both destinations. The card uses token-major BF16 Q, K, V and output, I32 request offsets and FP32 LSE per query token and head. Each query head uses the associated KV head for its contiguous head group.
- Within a request, query index `i` can see keys `j` with `0 ≤ j < L_kv` and `j ≤ i + L_kv − L_q`. Apply `sm_scale` to each visible QK dot product. Output is the softmax-weighted sum of V. LSE is the base-two logarithm of the sum of the natural exponentials of the scaled scores.
- Preserve the eager card's empty and fully masked cases. Empty KV leaves zero output and negative-infinite LSE. A fully masked row within a nonempty KV request has NaN output and negative-infinite LSE.

## 2. Decision DAG + phase order

| Phase | Decisions in dependency order | Closing gate |
|---|---|---|
| M0 | D0.1 certifies the resource topology of the delivered fused dispatch, then D0.2 bounds its scheduled tensor-route live sets. | M0-gate |

- **Open recon gap** — `arch_baseline.json` has empty `kernels` and `ncu` fields for the official B200 timing reference. Obtain workload-matched B200 reference launch geometry, resource allocations, operand exchange and schedule signatures, and mechanism counters before claiming ref topology parity. The GB300 measurements and the SM100 compile-only checks describe the delivered candidate. The official reference anchors device time and coverage.

## 3. Decision details

### M0 — Runnable dispatch and resource topology

#### D0.1 Certify the fused dispatch resource topology [VERIFY: ncu-direct] [VERIFY: correctness]

- **Action** — Certify the deployed route selection, CTA ownership, resource inventory and operand lifetimes on the delivered tree.
- **Purpose** — Establish what each route uses and which work it overlaps before M0 closes. Each nonempty call has one fused compute launch owning both final outputs. The dispatch has no cross-kernel intermediate ABI or operator workspace.
- **Trigger condition** — At the M0 audit, exercise the singleton, tiny head-pair, single-sequence, packed ragged and descriptor-backed paths through the card entry point. Use the descriptor-ineligible probes to cover both packed tensor-memory regimes. Match the specialization and its launch before attributing counters.
- **Cost** — The singleton uses register and warp reduction resources. Tiny uses CTA-local exchange scratch for the two heads. Single-sequence and short packed use shared operands and layout scratch. The larger packed routes add multistage shared staging and TMEM. The descriptor routes add a TMA ring and completion state. Charge observed spills, scratch, padding and concurrent allocations to the corresponding route. The audit adds probe work outside the timed call.
- **Depends on** — Frozen card ABI and B200 resource envelope.

**Ownership and intermediate consumption ledger** [MEASURED, synchronized candidate probe and matching SM103/SM100 compiled artifacts in Worked Example]

| Route | CTA ownership and consumption ruling | Shared buffers and write → read access atoms |
|---|---|---|
| One key | One query head. FP32 QK warp reduction supplies LSE. The visible V supplies output. MMA-to-MMA intermediates: none. | None observed. |
| Tiny | One query row and a pair of heads sharing the same KV group. FP32 score, normalizer and weighted sum. MMA-to-MMA intermediates: none. | Transient reduction and layout scratch, reused within the CTA. Scalar or vector `STS` → `LDS` for reductions and `STS.128` → `LDSM` for layout exchange. |
| Single-sequence and short packed | Single-sequence owns a query-row tile for one head. Short packed owns a query tile for one KV group. QK produces FP32 register scores with query rows on M and keys on N. PV A takes BF16 probabilities with the same query rows on M and keys on its reduction axis. The lane assignments differ, so the compiled exchange passes through shared memory [SOURCE: smem]. Short packed carries FP32 PV C in registers across the causal stream. | Q and K for QK, `STS.128` → `LDSM`. V for PV, `STS.128` → transposing `LDSM`. Probability for PV A, `STSM` → `LDSM`. Row statistics use scalar `STS` → `LDS`. Output reorder uses `STSM` → `LDS.128`. |
| Larger packed, descriptor-ineligible | Query tile for one request and KV group. QK produces FP32 scores in TMEM. PV A takes BF16 probabilities in TMEM for both full-prefix and masked-boundary consumers. Query rows on M include the associated heads and the key axis becomes PV's reduction axis. Keep FP32 PV C in TMEM across tiles, with register readback during rescale and final writeback. | Q for QK remains shared across the stream, `STS.128` → TCGEN05 shared descriptor. K and V live through their consumers, async global-to-shared `LDGSTS` → TCGEN05 shared descriptors. Charge the completion words and reused reduction and output-layout scratch. Output reorder uses vector `STS` → `LDSM`. Where emitted, LSE reorder uses `STSM` → `LDSM`. |
| Descriptor-backed | Query tile for one request and KV group. TMA supplies the operand faces, the matrix role owns QK and PV, and the softmax role supplies the BF16 probability tile. QK produces FP32 scores in TMEM, with query rows including heads on M and keys on N. PV consumes BF16 TMEM A on the same M rows and the key reduction axis, including the drain. FP32 PV C persists in TMEM across tiles. | Q remains shared for the CTA's stream. K/V ring slots remain shared until PV releases them. Q uses rank-specific TMA bulk writes and K/V use TMA bulk writes, all read as TCGEN05 shared descriptors. Include Q completion, K/V ready and free, score readback, probability and output handoffs, and warp-partition arguments. Shared predicate and argument exchange uses scalar or vector `STS` → `LDS`. |

**Issue sequence and segmented live set** [MEASURED, candidate lowering and binary evidence in Worked Example]

- **One key and tiny** — Finish the current QK reduction before consuming its score. A singleton retires Q/K after the dot. Tiny retains the current head pair's score and row state through normalization and reuses CTA scratch for reductions and exchanges within that row. Its reduction work has no inter-tile waits.
- **Single-sequence and short packed** — The current QK finishes before row max, sum and probability packing. PV consumes the current shared probability face. Keep only the current tile's K/V and row working state alongside the output accumulator. Conversion ends the score live range after normalization uses it. Short packed retires the prior PV before carrying its rescaled accumulator to the current tile. These routes have no explicit cross-role supply pipeline.
- **Larger packed** — Prime the first tile's K operand. Lookahead K staging can run while current QK is in flight. During the steady segment, allow the CTA-resident Q, current and lookahead operand stages and address/mask state, row statistics and one in-progress score-to-probability conversion. Wait for current QK before consuming its score. Before reusing the probability slot and rescaling C, retire the prior PV when one is outstanding. The converted score dies after its row update. Retire outstanding reads before prefix-stage reuse in the boundary and before epilogue readback.
- **Descriptor-backed** — Prime the current Q and first K/V tile. The matrix role waits for current K/V and, after the first trip, the previous score readback before issuing current QK. It waits for the previous trip's probability before issuing that trip's PV. The softmax role waits for current QK before score readback. Its current row update can overlap prior PV. It retains current score/probability, row statistics and address/mask state, with an output fragment only during rescale. Retire prior PV before rescaling C or reusing the probability slot. The producer waits for the previous occupant of a ring slot to finish PV before reuse. Drain the final probability and wait for final PV before output readback. End the FP32 score live range at its row update and release the FP32 probability after row sum and packing.
- The compiler bill in Worked Example gives conservative ceilings for the non-accumulator working set by including all allocated register words and local stack words. Use the named fragment sets for each segment. For excess spills, first shorten address/mask lifetimes, then inspect retention across conversion and rescale. An extra live tile, premature reuse, unidentified exchange or allocation exceeding the B200 envelope falsifies the contract on the affected route.
- `[SYNC: none]` for the direct and compiler-scheduled packed routes, whose warps cooperate within a CTA. `[SYNC: mbarrier-pipeline]` for the descriptor route's dedicated supply and matrix/softmax handoffs. `[GATHER: none]` for the operand streams. The ragged routes resolve request bounds at CTA entry and then load affine spans within the selected request. `[PHASE: none]` applies across routes. The descriptor route has a single softmax consumer group.

#### D0.2 Bound the tensor-route live sets by segment [VERIFY: ncu-direct] [VERIFY: correctness]

- **Action** — Pair each scheduled tensor-route segment with its coexisting fragments and a measured upper bound on non-accumulator live words.
- **Purpose** — Bound register pressure at the point where fragments overlap and identify excess live state on the spill-heavy descriptor route.
- **Trigger condition** — Audit the descriptor specialization with measured spill traffic first, then the spill-free descriptor control and the other tensor routes, including both descriptor-ineligible packed regimes. Match route, specialization and binary to the GPU probe. When a spilling segment retains address or mask state through conversion or rescale, first evaluate shortening those lifetimes without moving the waits or changing the tile, ring or warp roles [ESTIMATE, scoped local spill sectors and candidate live-range bill].
- **Cost** — Shorter address or mask lifetimes can require recomputation. Charge live per-thread working words, any spill-frame words, shared staging and TMEM to their respective resources within the B200 envelope. Retain the peak total register reading for the resource audit.
- **Depends on** — ⇐ D0.1.

**Scheduled fragments and cap keys** — Apply the matching candidate cap in Worked Example to every row. Each row includes the control, address and mask state still needed in that segment.

| Route and segment | Coexisting fragments and release point |
|---|---|
| Descriptor common setup and teardown | Request ownership, bounds, shared and TMEM allocation handles and partition arguments. Retire mapping temporaries by role entry and release the handles after role completion. |
| Descriptor supply, Q prime | Query descriptor and Q completion state. Q lands in shared memory and remains there for the stream. |
| Descriptor supply, K/V issue and recycle | Current supply coordinates, ring slots and ready/free state. Reuse the slot when PV for its previous occupant completes. |
| Descriptor matrix, current QK | Current Q/K descriptors, score destination and completion state, with prior-PV handoff state. Wait for current K/V and for the prior score readback before overwriting the score slot. |
| Descriptor matrix, prior PV | Prior tile's packed probability, V descriptor, PV C and output/free handoffs. Wait for that tile's probability before issuing PV. |
| Descriptor matrix, PV drain | Final probability and V descriptor with PV C and final completion state. Consume the last probability after its producer signals. |
| Descriptor softmax, score read and release | Current score readback and row statistics with the score-ready/read handoff. Release the score slot after all participating reads finish. Prior PV can remain in flight. |
| Descriptor softmax, row update | Current masked score or FP32 probability, row statistics and correction. Score lifetime ends at the row update. Prior PV can remain in flight. |
| Descriptor softmax, prior-PV wait and rescale | Current probability and correction with the prior PV C readback only during rescale. Wait for prior PV before touching C and retire the readback after writing C. |
| Descriptor softmax, BF16 pack and handoff | Current probability, row statistics and probability handoff state. Previous PV has retired before probability-slot reuse. Packing ends the FP32 probability lifetime after the row sum. |
| Descriptor softmax, output and LSE | Final C readback, denominator, row max and destination state. Wait for final PV before readback and retire the fragments after writing both outputs. |
| Packed and single-sequence, setup and teardown | Query or request mapping, offsets and ownership state. Retire the mapping intermediates before operand staging. |
| Packed and single-sequence, operand staging and QK | Shared Q and current K/V, with lookahead K state on the larger packed route. Keep older operands only through their consumers. |
| Packed, loop control and boundary | Bounds, stage ownership and current row state with the carried PV C. Retire outstanding stage reads at the larger packed boundary before reuse. |
| Packed and single-sequence, row update | Current score or FP32 probability and row state. Wait for current QK before reading its score and end its lifetime at the row update. Keep the carried PV C where applicable. |
| Packed and single-sequence, probability and PV | Current BF16 probability and V with row state and PV C. End the FP32 probability lifetime after row sum and packing. On the larger packed route, retire prior PV before rescaling C or reusing the probability slot. |
| Packed and single-sequence, output and LSE | Final PV output fragment, row statistics and destination state. Retire outstanding PV before reading C on the larger packed route. |

- Treat the Worked Example readings as candidate caps pending workload-matched B200 reference liveness. Check segment identity and fragment lifetimes against the compiled artifact and attach a route-matched GPU probe verdict with correctness, route identity and scoped local load/store sectors. An extra coexisting fragment or a cap overrun fails the candidate live-set check. On a spill-reduction trial, unchanged or higher local spill traffic at the matched launch scope falsifies the expected spill reduction. Check official B200 coverage and SOL for payoff.

#### M0 Gate — M0-gate

1. **Entry prerequisite** — Obtain a passing whole-machine smoke certificate on the gate tree. Lower and synchronize the delivered routes on real card inputs and exercise descriptor-ineligible packed dispatch separately. Record route, grid and binary identity, and check SM100 lowering.
2. **Correctness** [VERIFY: correctness] — Both destinations and all integrity checks pass on the unscoped card, with positive finite device timing for every official workload [MEASURED, reference coverage in `arch_baseline.json`]. Record the group time on the separate gate row.
3. **Architecture conformance** [VERIFY: ncu-direct] — Match each measured workload's route, `block_size`, `grid_size`, `smem_static` and `smem_dynamic` at the starting configuration in Worked Example. Verify the applicable B200 bounds against the SM100 resource bill, including TMEM and conservative concurrent CTA limits. Keep spill-free cases spill-free and investigate any increase on the wide descriptor cases using the scoped load/store sectors.
4. **Mechanism-verification line** [VERIFY: ncu-direct] — At the matching GB300 scopes, require zero `tensor_pct` on the scalar routes and at least the Worked Example lower bound on each tensor route. Check descriptor `stall_barrier` against the scoped handoff upper bound there. These local bounds catch loss of the selected compute path or handoff behavior while allowing replay variation. Attribute misses before closing the gate.
5. **Mechanism-verification line** [VERIFY: correctness] — Require a route-matched GPU probe verdict for the launch and exchange contract, including the descriptor-ineligible packed specializations. Compare launched metadata and operand paths with the SM100 export lowering. An unresolved exchange, completion dependency or route identity fails this check.

**Four-state ruling**

- **PASS** — Record one line with the measured job and value.
- **DEFERRED** — Require measured reference reachability in the same resource envelope, measured local non-response with a mechanism explanation, and a named receiving gate with a falsification test. Correctness and structural completion are rigid. Resolve any deferral at the last structural gate.
- **INFEASIBLE** — Apply the metric-by-metric comparison and counter-proof in §6.
- **N/A** — Remove a line only when runtime evidence establishes structural inapplicability.

## 4. Known dead ends

- The most recent official trial missed the tiny and single-sequence cases listed in Worked Example. The grader supplied an empty error detail. The local KEEP and separate route smoke cover these cases. Official coverage for the KEEP export still requires its matching B200 evaluation.

## 5. Global correctness / performance gate

- Use the frozen tolerances, integrity checks and full workload group in the card. Use the device-window boundary in `window.toml` and the B200 timing reference and configured threshold in §0 for performance reporting. Official comparisons require the matching source's B200 evaluation with complete coverage.
- For abnormal shared traffic, diagnose increased bank conflicts through the layout. When wavefronts grow with clean bank conflicts, inspect scalarization, repeated landing and redundant staging. Diagnose lower tensor activity through the matched route's operand feeds and waits.

## 6. Rules

- Choose delivery granularity within the DAG, with the gate on its own row. Before first green, delivery rows use compilation and GPU probe self-checks and are NEUTRAL. Mount each new high-risk mechanism with separate smoke coverage. If the same bundle fails whole-machine twice in a row, unbundle and follow the triggered placeholder and restoration ledger in POLICY §3.
- After green, attach one whole-machine reading per code delivery. A notes-only gate row can reuse that tree's KEEP reading. Record shared budgets and joined IDs for multi-decision deliveries. Settle coupled performance at the closing gate. Freeze the signature and topology on M0 acceptance.
- Cite each measurement with its job, probe, submission or baseline and mark [MEASURED]. Mark expectations [ESTIMATE] with their basis. Read supplied card and workspace sources, licensed prior materials and certified hardware KB. Keep hidden optimized sources sealed, reject copied online code, and preserve harness and official integrity checks.
- For INFEASIBLE, provide a metric-by-metric reference comparison and reachability counter-proof in the diagnosis. The driver stops on an INFEASIBLE diagnosis with BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, template A.6 margin].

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

- The card fixes 32 Q heads, 4 KV heads and head dimension 128 [MEASURED, `eval/leaderboard/problem.json`]. The numerical comparison uses `0.01 + 0.01 × abs(reference)` and a per-output matched ratio of `0.99`, with the card's nonfinite rules [ESTIMATE, frozen judge configuration].
- The measured tree is KEEP `bb451e8b413a34bb5b082128b663d192a973d48f`. The unchanged card passed and timed all 15 workloads at **0.0088 ms** local device geomean [MEASURED, job 1795813898 and `student/status.jsonl`]. Trial 107465 timed 13 of 15, with runtime errors on wl0 (`ebf7188b-4b31-4746-b57b-fa25b53f5e3e`) and wl8 (`1cf13773-8521-47d9-a8e6-5652c5b77d47`). Its 0.794619 reported SOL is partial. The recorded official leader is 0.965848 [MEASURED, `prior/B200_CAMPAIGN.json` and card UUIDs].
- The dispatch order for nonempty Q is eligible descriptor route first, then singleton, tiny, single-sequence and packed. Descriptor eligibility includes Q ≥ 512, positive KV, contiguous arrays, aligned Q/K/V bases and runtime architecture/shared-memory support. Tiny takes one request with Q ≤ 64 and 0 < KV ≤ 8. Single-sequence extends the remaining one-request regime to KV ≤ 64. Q = 0 has no launch [MEASURED, KEEP entry point and route probe for exercised conditions].

**Scoped GB300 observations** [MEASURED, job 1795814606 for wl0, `/tmp/rsi-m0-topology.djDo30UY/wl*.log` for the other profiles and `sm103.log` for all route selections]. Each NCU scope has eight launches from eight calls. Values are medians.

| Official workloads | Requests / Q / KV | Kernel | Threads / CTA and grid | Static / dynamic shared B | TMEM columns | Local load / store sectors | Tensor % | Barrier stalls per issue |
|---|---:|---|---|---:|---:|---:|---:|---:|
| wl0, wl6, wl10 | 1 / 6 / 6 | `_tiny` | 64 and 6 × 16 | 0 / 2,048 | 0 | 0 / 0 | 0 | 0.515 |
| wl1, wl7, wl11 | 1 / 1 / 1 | `_one_key` | 32 and 32 | 0 / 0 | 0 | 0 / 0 | 0 | 0 |
| wl2, wl8, wl9, wl12, wl13 | 1 / 34 / 34 | `_single_sequence` | 128 and 3 × 32 | 0 / 20,480 | 0 | 0 / 0 | 1.285 | 0.460 |
| wl3 | 3 / 172 / 172 | `_packed` | 128 and 87 × 4 | 0 / 22,528 | 0 | 0 / 0 | 3.370 | 0.505 |
| wl4 | 33 / 16,294 / 16,294 | `_gluon_long` | 256 and 4,196 | 0 / 164,156 | 512 | 7,393,792 / 6,103,944 | 24.475 | 2.005 |
| wl5 | 27 / 12,251 / 12,251 | `_gluon_long` | 256 and 3,164 | 0 / 164,156 | 512 | 5,102,720 / 4,228,368 | 24.225 | 1.990 |
| wl14 | 15 / 969 / 969 | `_gluon_long` | 256 and 296 | 0 / 98,620 | 256 | 0 / 0 | 5.050 | 4.835 |

- Use `tensor_pct` lower bounds of 1.028, 2.696, 19.580, 19.380 and 4.040 percent on wl2, wl3, wl4, wl5 and wl14 respectively [ESTIMATE, 80% of each matched candidate reading]. Use `stall_barrier` upper bounds of 2.507, 2.488 and 6.044 on wl4, wl5 and wl14 respectively [ESTIMATE, 1.25× the matched descriptor reading, rounded up]. Other official workloads in each grouped row share the observed binary and route. The NCU reading comes from the first workload in that row.
- Starting values [MEASURED, launch probe and KEEP source] are one warp for singleton, two warps per tiny head pair with padded key tiles of 2, 4 or 8 and one compiler stage, and 16 query rows by 64 keys with four warps and one stage for the sampled single-sequence. Packed starts with 2, 8 or 16 query tokens per group, 64 keys, four warps and respective compiler stage counts of 1, 3 or 3. The descriptor route uses 16 query tokens per group, 64 or 128 keys, two ring slots, four softmax warps and one logical warp each for supply and MMA within the eight-warp compiled CTA.

**Compiled resource bill** [MEASURED, `/tmp/rsi-m0-topology.djDo30UY/{sm100.log,sm103.log,sm100-*.resources,sm103-*.resources}`]. Both compile targets reported one CTA per cluster and zero per-launch global scratch. The GB300 probe synchronized one launch for every official workload and both descriptor-ineligible cases. The latter use a stride-altered, value-identical Q view for diagnosis.

| Representative | Grid for descriptor-ineligible probe | Triton dynamic shared B / CTA | TMEM columns / CTA | Cubin regs / thread | Cubin stack B / thread |
|---|---|---:|---:|---:|---:|
| wl1 | — | 0 | 0 | 20 | 0 |
| wl0 | — | 2,048 | 0 | 45 | 0 |
| wl2 | — | 20,480 | 0 | 64 | 0 |
| wl3 | — | 22,528 | 0 | 146 | 0 |
| wl4, wl5 | — | 164,156 | 512 | 255 | 64 |
| wl14 | — | 98,620 | 256 | 255 | 0 |
| wl14 with strided Q | 134 × 4 | 115,712 | 256 | 240 | 0 |
| wl5 with strided Q | 791 × 4 | 132,096 | 256 | 255 | 136 |

- Conservatively include the extra 1,024 B of cubin-reported shared allocation on all rows except singleton, separately from the application's NCU static column [MEASURED, cubin resources]. [ESTIMATE, compiled bill and B200 envelope] The aggregate per-SM resource ceilings give upper bounds of 32 / 21 / 8 / 3 / 1 / 1 / 2 / 1 concurrent CTAs in compiled table order, rounding registers to full warp allocation units and charging the cubin register allocation across all launch warps. Apply any tighter effective occupancy limit. Registers plus stack give upper bounds of 20 / 45 / 64 / 146 / 271 / 255 / 240 / 289 words per thread in the same order, counting accumulator words and spill slots toward the non-accumulator ceiling. Use the segmented fragment ledger to assign lifetimes within that capacity.
- [ESTIMATE, `prior/HARDWARE.md`] B200 has 148 SMs. Enforce 48 KiB default or static and 227 KiB opt-in shared per CTA, 228 KiB total shared and 512 TMEM columns per SM. Enforce 255 registers per thread and 65,536 per SM, 1,024 threads per CTA and 2,048 threads, 64 warps and 32 CTAs per SM. Apply the portable eight-CTA cluster limit with its documented opt-in exception, and retain runtime headroom in the 180,000,000,000-byte HBM budget.

**D0.2 candidate live-set caps** [MEASURED, KEEP `bb451e8b413a34bb5b082128b663d192a973d48f`, `/tmp/rsi-m0-topology.djDo30UY/segmented-live/summary.txt` and matching SM100/SM103 cubins]. Values are conservative peaks across the matched binaries in 32-bit general-register words per thread, with separately charged stack words below. Source-correlated disassembly locates the segments. Subtract only positively identified PV accumulator values. Count score readback, converted fragments and unresolved provenance as working state. Uniform registers and shared and TMEM fragments are accounted for in their own resources. For cubins whose register count made the disassembler's liveness mode fail, the audit used an analysis-only metadata copy, verified identical instruction sections and charged one extra word to cover the omitted register index. The synchronized GB300 route probe identifies the launched specializations. B200 reference segment data is pending.

| Descriptor segment | wl4 / wl5, 128 keys | wl14, 64 keys |
|---|---:|---:|
| Common setup and teardown | 135 | 128 |
| Supply, Q prime | 7 | 7 |
| Supply, K/V issue and recycle | 5 | 6 |
| Matrix, current QK | 6 | 7 |
| Matrix, prior PV | 3 | 4 |
| Matrix, PV drain | 3 | 4 |
| Softmax, score read and release | 152 | 97 |
| Softmax, row update | 155 | 98 |
| Softmax, prior-PV wait and rescale | 136 | 84 |
| Softmax, BF16 pack and handoff | 137 | 82 |
| Softmax, output and LSE | 135 | 139 |

| Other tensor-route segment | wl5 strided Q, larger packed | wl14 strided Q, larger packed | wl3, short packed | wl2, single-sequence |
|---|---:|---:|---:|---:|
| Setup and teardown | 179 | 122 | 46 | 3 |
| Operand staging and QK | 189 | 194 | 132 | 61 |
| Loop control and boundary | 157 | 193 | 113 | — |
| Row update | 173 | 167 | 83 | 29 |
| Probability and PV | 171 | 165 | 106 | 50 |
| Output and LSE | 197 | 106 | 46 | 50 |

- Add the full frame as a conservative cap on spill words per thread [MEASURED, compiled resource bill and source-correlated local-memory accesses]. Charge 16 additional words to wide descriptor common and softmax segments, where local-memory instructions were observed, and 34 to each segment of wl5 strided Q. The remaining measured frames have zero words. Wide descriptor softmax has a total general-register peak bound of 253 words per thread at the prior-PV rescale, including the accumulator readback. Its largest non-accumulator bound is 155 register words plus 16 frame words per thread during the row update [MEASURED, segmented live-set bill].
