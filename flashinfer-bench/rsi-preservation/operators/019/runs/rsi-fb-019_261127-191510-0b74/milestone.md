# rsi-fb-019 milestone

## 0. Problem statement and target

- **Operator** — Causal paged multi-head latent attention prefill for ragged query and KV sequences. The destination-passing entry fills both outputs supplied by the caller. The frozen workload group and judge are in `eval/leaderboard/problem.json` and `eval/leaderboard.py`. The card's eager FP32 definition supplies the correctness reference.
- **Timing reference** — [MEASURED, archived B200 board data in `arch_baseline.json`] SOL-ExecBench `T_b` is 1.9569179874062397 ms, the geometric mean in the CUPTI kernel-span device window. The archive supplies timing. Job evidence in Worked Example supplies the matched local launch and resource profile for D0.1.
- **Run target** — The existing device-window stop threshold comes from `task/task.toml` and the run governor. Use `eval/bench.py` for the frozen group and `eval/ncu_run.py` for a scoped local profile.
- **Hardware** — B200 SM100/SM100a is the grading target. GB300 SM103 is the local development target. [MEASURED, job 1795803591] The local profile used locked 1500 MHz SM and 3996 MHz memory clocks. Use the runtime device architecture and clamp `FK_TARGET_SMS` to the queried SM count when present. Use the queried count when absent.
- **Resource envelope** — [ESTIMATE, ceilings specified in `prior/HARDWARE.md`] Use 148 target SMs locally. Respect 48 KiB default and 227 KiB opt-in shared memory per CTA, 228 KiB total per SM, 65,536 32-bit registers per SM, 255 per thread, 64 warps and 2,048 threads per SM, 32 CTAs per SM and 1,024 threads per CTA. Respect 512 TMEM columns per SM with allocation granularity and concurrent allocations accounted for. Use the portable cluster bound of 8 CTAs. The HBM budget is 180,000,000,000 bytes including inputs, outputs, reference, native workspaces and runtime headroom.

target_ms: 0.0011783232
target_window: device

## 1. Problem contract (Math Spec)

Entry `run(q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)` writes the supplied destinations in place.

| Tensor | Shape and type |
| --- | --- |
| `q_nope`, `q_pe` | `[total_q, heads, ckv_dim]`, `[total_q, heads, kpe_dim]`, BF16 |
| `ckv_cache`, `kpe_cache` | `[num_pages, page_size, ckv_dim]`, `[num_pages, page_size, kpe_dim]`, BF16 |
| `qo_indptr`, `kv_indptr` | `[batch + 1]`, int32 query and KV sequence offsets |
| `kv_indices` | `[num_kv_indices]`, int32 page IDs in logical KV order |
| `sm_scale` | FP32 scalar |
| `output`, `lse` | `[total_q, heads, ckv_dim]` BF16 and `[total_q, heads]` FP32 |

- For sequence-local query `i` in a sequence with query length `Q` and KV length `K`, use logical positions `j` satisfying `0 ≤ j < K` and `j ≤ K − Q + i`. Resolve physical pages via the sequence's KV offset and page table.
- Each visible score is `sm_scale × (dot(q_nope, ckv_j) + dot(q_pe, kpe_j))` for the query and head. The output is the softmax-weighted sum of the visible CKV vectors, stored in BF16. LSE is the base-2 logarithm of the sum of exponentials of the visible scores, stored in FP32.
- Empty query sequences write no rows. A sequence with no KV entries produces zero output and negative-infinity LSE.

## 2. Decision DAG + phase order

| Phase | Construction decision | Closing row |
| --- | --- | --- |
| M0 — Qualified runnable topology | D0.1 → (D0.2, D0.3) | M0-gate |

- M0 delivers the dispatch, causal data flow, partial-state ABI and accumulator orientation together. The staged tree that passed the frozen group is the build input for D0.1. Use the matched profile from that same source for mechanism conformance.

## 3. Decision details

### D0.1 Qualify the paged-prefill topology

- **Action** — Qualify the staged Triton topology with a direct query/head route, a sequence-local tiled route with a feature-major value accumulator in its wide form, and a KV-partitioned route with a merge.
- **Purpose** — Establish a runnable foundation for full workload coverage, KV reuse across heads, and sufficient parallel work for short-query, long-prefix cases.
- **Trigger condition** — Apply at M0 entry where the staged source passes the frozen group and the board archive supplies the timing anchor. Bind the topology using the same-source local GPU evidence and the SM100 resource envelope.
- **Cost** — The tiled route keeps query operands and online FP32 row state live while it streams paged keys. The wide form uses SMEM staging and a TMEM value accumulator with a resource envelope of one resident CTA in the matched local specialization. Splitting adds a workspace proportional to query rows × partitions × (CKV width + one statistic) and a merge launch.
- **Depends on** — Root decision. Inputs are the frozen card, staged tree and matched launch profile.

**Topology contract** [VERIFY: correctness]

| Item | D0.1 ruling and falsification |
| --- | --- |
| Dispatch and ownership | The direct route owns a query/head. Tiled CTAs own query tiles within one sequence, with heads packed along the row axis. The partitioned route uses tiled producers with disjoint KV ranges and one merge program per query/head. Coverage of every query row and each visible key, including a ragged tile tail, is checked by the frozen judge. |
| Precision and liveness | Use BF16 query and cache operands, FP32 score/row statistics and output accumulation, and BF16 probabilities for the tiled value dot. Maintain the base-2 statistics domain through the split ABI. The wide route accumulates positional and content scores into a common FP32 score state and keeps its FP32 value accumulator feature-major until the epilogue. The other tiled routes use query/head-major value accumulation. |
| Producer/merge continuity | The host allocates two global FP32 partials in query/head/partition order. The producer writes a normalized CKV vector and a base-2 LSE for every slot it owns. Empty partitions write zero and negative infinity respectively. The merge reads both tensors by ordinary loads after the producer completes on the same stream and combines them by relative LSE weight. A missing slot write, uncovered key range or wrong LSE domain falsifies the handoff. |
| Supply and phase | [SYNC: none] Cooperative CTAs have compiler-managed async copies and barriers within the same CTA and the partition handoff is kernel-ordered. [GATHER: serial] Each tile resolves page IDs before dependent CKV/KPE issue. The wide route overlaps the next tile's address and copy work with current value accumulation. [PHASE: none] There are no separately scheduled peer consumer warpgroups. |

**Intermediate consumption-path ledger**

| Producer → consumer | Orientation and storage | Basis and falsification |
| --- | --- | --- |
| Tiled score → tiled value dot | The score fragment owns query/head rows × key columns. The operand is the separately generated BF16 probability tile. [SOURCE: smem] Use a shared exchange for the transformed probability tile. The narrow routes consume it as the first dot operand. The wide route consumes its transpose as the second, descriptor-fed operand of the feature-major value dot. | [MEASURED, job 1795799774 compiled artifacts] Check producer and consumer faces, stage lifetime and operand orientation in the launched specialization. A route using the wrong orientation or allocating another probability exchange fails the check. |
| Wide positional score → content score | The positional score seeds the content score's output accumulator in the same logical orientation. The compiled local form moves the seed through a register fragment between TMEM accumulators. | [MEASURED, job 1795799774 compiled artifacts] The compiler's score-accumulator handoff has no MMA operand alias or extra SMEM exchange. Verify the content dot uses the positional result as its accumulation seed. |

**Exchange inventory and schedule**

- [MEASURED, job 1795799774 compiled artifacts] The probability ledger endorses the BF16 exchange. The store uses matrix stores. Narrow routes read with matrix loads and the wide route reads through the MMA SMEM descriptor. Query staging runs from vector stores to narrow matrix loads or wide MMA descriptors. The wide CKV/KPE supply lands through asynchronous global-to-shared copies and feeds the matrix descriptors, reusing CKV for both scores and values. Compiler-owned row reduction, layout exchange and barrier storage count toward the shared allocation. Direct programs have no MMA-to-MMA exchange. Keep architectural predicates on buffer ownership and data flow, and check compiler-owned access families against the matching GPU binary in the probe.
- [MEASURED, job 1795799774 wide-route compiled Triton GPU IR] The prologue fills the first KV tile. The following trip's score waits for the copies issued by the previous trip, or by the prologue for the first loop-body tile. Each positional/content score waits for its own tile before the dependent score transfer or row statistics. The previous value MMA can remain in flight during the current score and normalization work. Wait for that previous value MMA before overwriting the probability face or rescaling the value accumulator. After issuing the current value MMA, resolve and fill the next KV tile. The epilogue drains the final outstanding value MMA before normalization and stores. The starting stage values are in Worked Example.
- **Segmented live set** [ESTIMATE, logical accounting from the same compiled artifacts] Retain the stationary query operands in their compiler-owned staging and keep the value and score accumulators in the locations recorded for the route. In score/softmax, budget the current FP32 score face, prior and current row statistics and current address/mask state. At the probability conversion boundary allow one score/probability pair during the conversion, then end the upstream FP32 tile's live range before the new value accumulation. In the value/supply segment retain one BF16 probability face, row scaling state and one next tile's address/mask state alongside the in-flight value accumulator. Budget the staged CKV/KPE separately from register fragments. If compiler allocation or spill is outside the envelope, inspect retained FP32 probability fragments, duplicate resident operands and premature next-tile state in that order. The worked resource bill sets the initial specialization bounds.

### D0.2 Qualify the exported source for SM100 coverage

- **Action** [VERIFY: correctness] — Attach a source-matched SM100 dispatch and outcome record for the previously failing workloads listed in Worked Example to the D0.1 delivery. Record the candidate revision and SHA-256 of the exact exported source. For each workload UUID, capture the selected kernel and specialization (tile, batch specialization, grid, warps and stages), the compile target, and the synchronized launch or frozen-judge outcome with its evidence ID. Obtain the dispatch from a scoped runner probe or from the exported dispatch and SM100 compilation. Mark the basis of each observation and check available compiled resource metadata against §0.
- **Purpose** — Identify the specialization behind each coverage failure and establish whether the same source is eligible to become the official performance seed.
- **Trigger condition** — Apply when assembling the D0.1 candidate after the source-matched local pass and incomplete official evaluation documented in Worked Example. Use the frozen workload inputs for the focused cases.
- **Cost** — A focused out-of-band dispatch check and the existing whole-group official evaluation. Preserve the timed entry and frozen harness. A local launch or cross-compile is local evidence. Record an empty official error detail as unresolved and continue focused diagnosis and independent candidate work while official results are pending.
- **Depends on** — ⇐ D0.1.

### D0.3 Record the wide-route issue-order live-set budget

- **Action** [VERIFY: correctness] — Pair D0.1's wide-route issue order with the segment live sets below and deliver a per-segment non-accumulator GPR bill with the existing wide-route mechanism probe.
- **Purpose** — Bound the register cost of the scheduled overlap and identify where fragments remain live long enough to cause spills.
- **Trigger condition** — Apply after the D0.1 wide specialization launches and synchronizes. Match the bill to the delivered source hash, GPU job, compiled target, launch specialization and cubin hash.
- **Cost** — The bill uses an out-of-band disassembly of the launched binary. Charge staged operands and resident TMEM state to their own resource budgets. Count all live or newly written per-thread GPRs except values proved to carry only the accumulator. Count ambiguous register fragments in the bound and keep uniform registers and predicates in their separate register files.
- **Depends on** — ⇐ D0.1.

| Issue segment | Fragments allowed to coexist |
| --- | --- |
| Prologue | Query load fragments, sequence bounds, row indices and masks, and the first tile's page IDs and copy addresses. Stationary query operands land in SMEM and the TMEM value state is initialized. |
| Score and softmax | Current-tile CKV/KPE in SMEM, the positional-to-content seed fragment and then the current FP32 score working set, online row statistics, and carried address, mask and stage state. In steady state the previous value MMA may still own its probability face and value accumulator while the current tile's scores and statistics are computed. |
| Probability pack and exchange | Current FP32 probability working fragments and their packed BF16 successors may overlap through conversion, with the row update and exchange addressing state. End the upstream FP32 probability live range by the BF16 landing and retire the previous value MMA before overwriting its exchange face. |
| Value rescale and issue | BF16 probabilities in the exchange, row scale and statistics, live address and stage state, and the transient value-accumulator fragment during its TMEM read, rescale and writeback. Issue the current value MMA against the current CKV stage and BF16 probability face. |
| Next-tile supply | The current value MMA may still own its inputs and TMEM value state while the next tile's page IDs, addresses, masks and copy state become live. Carry the updated row statistics into the next score segment. |
| Epilogue | After the final value wait, the value readback and output-conversion fragments coexist with row statistics, normalization state and ragged-store indices and masks. |

- **Caps and falsification** — The Worked Example bills both the peeled and repeating paths of the measured specialization. [ESTIMATE, candidate transfer of the measured caps] For another specialization, use those caps as candidates and remeasure the segment PCs on its own binary before claiming conformance. Report any live set above its cap, FP32 probability surviving into value rescale, or observed spill to the wide-route probe. On a miss, check retained FP32 probabilities first, duplicate operand fragments second, and excessive lookahead address state third. If the miss persists, return the failing segment and its new bill for a contract review while preserving the issue and wait relations.

#### M0 Gate — M0-gate

- [ ] **Entry prerequisite** — Obtain a whole-machine smoke certificate on the delivered tree. Launch and synchronize the real card shapes covering every route in Worked Example, including the split producer and merge and the wide ragged-tail case. Use the driver's `PROBE_REQUEST` and emit the launch-only verdict. Record the job and tree used.
- [ ] **Correctness and continuity** [VERIFY: correctness] — Require the frozen judge to pass both destinations over the full workload group. On the split route, a visible-page perturbation must change the corresponding output, while an out-of-frontier page perturbation must preserve the row. Attribute a constant-output flag or identical failed-eval differences to the partial-state handoff before troubleshooting arithmetic.
- [ ] **Launch mechanism-verification line** [VERIFY: ncu-direct] — [MEASURED, job 1795803591] On the same representative short-tiled case, require one compute launch per call with the block/grid in Worked Example. [ESTIMATE, staged dispatch graph] A scoped GPU launch trace must show one compute launch for a direct or unsplit tiled call and a tiled producer followed by one merge for a split call. A missing stage or extra materialization launch fails the line.
- [ ] **Wide-route mechanism-verification line** [VERIFY: correctness] — On the wide ragged case, require a GPU probe PASS for launch/memcheck and the compiled orientation, copy/wait targets and reuse predicates in D0.1. Report the relevant lowering evidence alongside the verdict and check compiled resources against the B200 ceilings. [MEASURED, jobs 1795798643 and 1795799774] The transposed specialization passes local memcheck and the wide route passes the real full-group judge. A misaligned access or absent wait/transpose relation fails the probe.
- [ ] **Indirect-feed mechanism-verification line** [VERIFY: ncu-direct] — [MEASURED, job 1795803591] The representative short-tiled profile reads `stall_long_sb = 3.17` and `tensor_pct = 1.16`. [ESTIMATE, same-workload local sanity band using 1.25× the stall anchor and 1/1.25× the tensor anchor] Require `stall_long_sb ≤ 3.9625` and `tensor_pct ≥ 0.928` on the locked GB300 with the same profile scope. The band catches an elongated address chain or a loss of the short-route tensor mechanism and allows local profile variation. Also record local spill load/store sectors against the measured zero/zero reference. Use the wide-route probe for its separate schedule check.
- [ ] **Official SM100 coverage mechanism-verification line** [VERIFY: correctness] — Pass the locally correct candidate and the D0.2 dispatch record to the coordinator. Match official per-workload outcomes to the dispatch record by workload UUID and exact exported source SHA-256. Require a successful launch or correctness outcome for every focused case and successful official B200 timings for every frozen workload before promoting that source to performance seed. The official reference count and the prior shortfall are in Worked Example. Pending, partial or source-mismatched evidence leaves seed qualification open. File the local gate on its own evidence so it can hand off candidates for official evaluation.

File the gate as its own row. M0 closes on smoke, correctness and applicable mechanism checks. Record device timing for diagnosis. The global stop threshold is in §0.

| Gate ruling | Record or action |
| --- | --- |
| PASS | Record one line with the mechanism, value and [MEASURED, job N]. |
| DEFERRED | Require same-envelope reference reachability, measured local nonresponse with its mechanism explanation, and a named later gate with a falsifiable receiving mechanism. Reissue all three conditions at each hop. |
| INFEASIBLE | Give the Rules-section counter-proof, including a metric-by-metric reference comparison. Resolve applicable lines at the final gate with PASS or this counter-proof. |
| N/A | Remove a line when the workload reveals structural inapplicability at runtime. |

## 4. Known dead ends

- [MEASURED, jobs 1795797651 and 1795798095] The first wide-prefill attempt hit a misaligned address at the value projection on the ragged long case. [MEASURED, jobs 1795798643 and 1795799774] The feature-major accumulator and matching value-dot orientation cleared the local repro and the frozen group. This rules on the two attempted forms at the observed shape and toolchain.

## 5. Global correctness / performance gate

- **Correctness** — Use the complete workload group, required seeds and both destinations through the frozen judge. [ESTIMATE, configured card tolerance] The finite comparisons use `|actual − reference| ≤ 0.01 + 0.01 × |reference|` with a matched ratio of at least 0.99 for each output. The judge applies the card's matching-negative-infinity allowance and sanity checks.
- **Performance** — Record the geometric mean of the per-workload device medians in the §0 window. Judge competition progress by full-coverage official B200 SOL. [MEASURED, `prior/B200_CAMPAIGN.json`] The archived leader is 0.998735 SOL. The campaign has no full-coverage B200 result. Trial 106603 timed 36 of 38 workloads and reported 0.886778. Its campaign record supplies no failed-workload IDs. Request the missing per-workload verdicts before attributing those omissions. The corrected local tree still needs official B200 coverage and scoring.
- **Health** — Check ordered launch roles for unintended dispatch or materialization. Check the page-index dependency for a long-scoreboard miss, and the value layout and copy/consumer waits for a wide-route mechanism miss. For a numerical miss check sequence and causal bounds, then partial ownership and the LSE domain.

## 6. Rules

- **Delivery** — A commit may carry any dependency-ready decisions. Join bundled IDs with `+` and log shared resource budgets and knobs. Attribute measured results and reverts to the bundle. Use local build probes and NEUTRAL checkpoints before first full correctness PASS. After green measure each changed code tree once, using a same-tree reading for an eligible gate-only row. File each gate separately. Freeze the signature and resource topology at M0 closure.
- **Build failure path** — Smoke newly mounted high-risk runtime mechanisms one at a time. If the same bundle FAILs twice in a row, unbundle it before retrying. If a conservative form is needed after that trigger, record `[PLACEHOLDER: <decision> → <real form>]` and clear it with `[RESTORED: <decision>]` before submitting the gate.
- **Evidence** — Use [MEASURED, job N] for job readings or identify the board archive. Use [ESTIMATE] with a derivation or configuration source for predicted bounds. Local GB300 readings qualify mechanisms and correctness. Official B200 readings decide the competition ranking.
- **Provenance and L0** — Read the frozen card and harness, current student tree, permitted `prior/` inputs, this milestone and allowed hardware KB entries. Keep sealed reference implementations, recon source and upstream kernel bodies out of student inputs. Reject deliveries that copy prohibited content or prior code without a permitting license. Use public material only for independently described mechanisms and certify reusable hardware entries on GPU. This milestone specifies decisions, parameters and interfaces.
- **INFEASIBLE** — Give a sourced metric-by-metric reference comparison and reachability counter-proof before requesting the driver's INFEASIBLE diagnosis. A reference that reaches the line in the same envelope defeats the counter-proof. [ESTIMATE, policy threshold] The driver requires BLOCKED reachability and a floor above 1.20× the target. Apply retry limits and bring unresolved lines to the final ruling.

**Tightness rules for performance metric lines**

Performance metric lines may appear in early milestones in a relaxed form as health checks, but
**the comment must state what exactly is being caught and what is let through**. The tightened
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

- **Frozen shapes** — [ESTIMATE, dimensions fixed by the card] All 38 cases use 16 query heads, CKV width 512, KPE width 64, and page size 1. Vary query count, sequence count, allocated pages and logical KV index count according to the complete card group. Representative smoke cases are listed below.
- **Launch parameters** — [ESTIMATE, transcribed from the staged source qualified by job 1795799774] Let Q be the total query count and K the total supplied KV index count. Take the first matching route. Stage values are starting points for the reported lowering.

| Route | Dispatch | Query/head rows × KV tile | Warps / starting stages | Card smoke cases |
| --- | --- | --- | --- | --- |
| Direct | K ≤ 16 | 1 × next power of two of K, minimum 4 | 4 / 1 | wl9 (Q=3, K=5), wl8 (Q=10, K=12) |
| Short tiled | Q ≤ 128 and K ≤ 256 | 16 × 32, 64 or 128, selected by the corresponding K bands and capped at 128 | 4 / 1 for 32, 8 / 1 for 64 and 128 | wl2 (17, 19), wl0 (33, 34), wl30 (123, 185) |
| Partitioned | Q ≤ 128 and K > 256 | 16 × 32 | 4 / 1, merge 4 / 1 | wl16 (22, 17759) |
| Medium tiled | Q < 512 | 32 × 32 | 4 / 2 | wl4 (376, 381) |
| Wide tiled | Q ≥ 512 | 64 × 64 | 8 / 2 | wl7 (1187, 1205), 3 sequences |

- **Grid and scratch** — [ESTIMATE, staged dispatch and FP32 tensor sizes] Direct and merge use one CTA per query/head. Short tiled uses one CTA per query. Medium and wide tiled launch `ceil(Q / queries_per_tile) + batch − 1` CTAs with sequence-local tail guards. The partitioned grid uses Q × S producer CTAs, where S is the next power of two of `max(2, ceil(4 × target_sms / Q))`, capped at 32. For wl16 this gives S=32 and 23,113,728 bytes of FP32 partial vectors and statistics.
- **Matched profile** — [MEASURED, job 1795803591, same kernel source as job 1795799774] On wl0, one `_prefill` launch per call with grid 33 and block 256, 149,504 dynamic SMEM bytes, zero static SMEM, and zero spill load/store sectors. The profile covers this specialization. Its stall and tensor readings are in the M0 Gate.
- **Wide resource bill** — [MEASURED, job 1795799774 cached SM103 lowering and job 1795798643 focused repro] The wide specialization uses 221,736 shared bytes and 512 TMEM columns. The focused repro also reported 255 registers per thread. [ESTIMATE, B200 capacity and compiled footprint] This footprint permits one resident CTA by both SMEM and TMEM. The SMEM tile payload consists of 65,536 + 8,192 bytes of stationary query operands, 131,072 bytes of CKV staging, 8,192 bytes of KPE staging and 8,192 bytes of the BF16 probability exchange. The compiled total includes an additional 552 bytes for layout, reduction and barrier storage. The logical score/probability conversion seam budgets 16,384 + 8,192 bytes, plus row scalars and masks. Check the actual SM100 compilation for allocated SMEM, TMEM, registers and scratch under §0.
- **Existing GPU checks** — [MEASURED, job 1795799420] The staged route family passed launch smoke at every frozen shape using synthetic ragged metadata. [MEASURED, job 1795799774] The same source passed the judge on the card's real inputs across all 38 workloads, including wl7. Its 0.0439 ms device geomean is a local reading.

**Wide issue-order live-range bill**

- [MEASURED, job 1795807589, wl7 passed the frozen judge] The matching specialization is `_prefill` on GB300, with compiled target `sm_103a`, query/head rows × KV tile 64 × 64, batch 3, batch tile 4, split 1, grid 299, 8 warps and 2 stages. Source revision `667560c4ce311035b8c4fe424d5be36fc0546b83`, source SHA-256 `c18c0fe162bb24f1da478c2b351a623b9fe3983f6514824e119b34804eeed0c0`, cached cubin SHA-256 `1c4b33d991779c8beb8776be6f2ff90bc5c43bce7eb5ce5355d6a27c808199cb`. The cache entry was created during the job and resolves from the same source and specialization.
- [MEASURED, SASS live-range bill for the job 1795807589 specialization] The counts are 32-bit GPR words per thread. The value segment excludes the proven 128-word accumulator read/scale/writeback span. Other segments conservatively charge their full GPR peak, including transient accumulator copies where present. CUDA 13.1 `nvdisasm` rejected the original register-count metadata in live-range mode. Two offline metadata-only reads preserved the instruction and relocation bytes and the disassembly. The analysis takes the union of their per-PC live sets. Use the total live peak for simultaneous pressure because the total and non-accumulator maxima can occur at different PCs.

| Segment | Total live GPR peak | Non-accumulator cap | Cap PC |
| --- | ---: | ---: | ---: |
| Prologue | 128 | 128 | `0x0310` |
| Score and softmax | 166 | 166 | `0x7b80` |
| Probability pack and exchange | 139 | 139 | `0x9100` |
| Value rescale and issue | 251 | 138 | `0xa190` |
| Next-tile supply | 172 | 172 | `0xaff0` |
| Epilogue | 240 | 240 | `0xe460` |

**Official SM100 coverage checkpoint**

- [MEASURED, archived B300 job 1795799774 and B200 submission 107436 in `prior/B200_CAMPAIGN.json`] Source SHA-256 `6bc5e0946eaff017cc0dc6854e3f8932110cc5c5edbfbb88a198bae7a9f6cb61` passed the local judge on 38/38 workloads. The official B200 result timed 34/38, with `RUNTIME_ERROR` and empty detail for the four single-sequence cases below. The official failure stage is unresolved.
- [ESTIMATE, route and launch parameters transcribed from the archived source, workload IDs from the frozen card] Use these configurations to identify the archived routes. Record the actual selection anew for each candidate.

| Workload | Official UUID | Q / K | Archived specialization | Query/head rows × KV tile | Warps / stages |
| --- | --- | --- | --- | --- | --- |
| wl17 | `cb60b649-f5da-49a7-b21e-0b9022bf9ff1` | 15 / 18 | Short | 16 × 32 | 4 / 1 |
| wl0 | `55b51e96-eecc-4dc9-814a-0f1301b2951e` | 33 / 34 | Short wide | 16 × 64 | 8 / 1 |
| wl23 | `9722a8a5-542e-4b96-b962-7ae93eb259ac` | 96 / 98 | Short extra wide | 16 × 128 | 8 / 1 |
| wl21 | `4eeb9b51-ce9b-40a3-9f8f-2604fed79629` | 199 / 203 | Medium | 32 × 32 | 4 / 2 |

- **Seed acceptance** — [ESTIMATE, frozen workload count and board reference coverage in `arch_baseline.json`] Require 38/38 successful official B200 timings for the candidate's exported hash, recovering all four omissions from submission 107436. Use the full-coverage official SOL for the §5 comparison.
