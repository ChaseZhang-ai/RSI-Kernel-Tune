# rsi-fb-019 milestone

## 0. Problem statement and target

- **Operator** — Destination-passing causal paged multi-head latent attention for incremental prefill. Return the attention output and base-2 log-sum-exp for every query token and head. The frozen workload axes, dispatch bands, and route coverage are in Worked Example.
- **Reference** — The card's PyTorch definition in `eval/leaderboard/problem.json` is the numerical oracle. The timed reference is the card's SOL-ExecBench board baseline in [arch_baseline.json](arch_baseline.json). Use the card's `gpu_entry.sh`, `eval/bench.py`, and `eval/ncu_run.py` for the existing correctness, timing, and profiling paths.
- **Reference timing** — [MEASURED, SOL-ExecBench board] B200 geomean `T_b = 1.9569179874062397 ms` over the complete card, using `cupti_kernel_span`. The board reference travels as archived timing. The in-job PyTorch run supplies the numerical reference.
- **Architecture seed** — [MEASURED, official submission 107558] Full B200 coverage at 0.970082 SOL. [B200 campaign](prior/B200_CAMPAIGN.json) identifies the exact seed hash, which matches both the committed starting kernel and `prior/submission.py`. The public leader is 0.998735 SOL [MEASURED, official submission 104795]. Compare each independent candidate with submission 107558 and use official full-card B200 results for ranking and promotion. The objective is to meet or exceed the leader across the full card.
- **Device-time stop** — [MEASURED, SOL-ExecBench board] Geomean of per-workload `T_SOL`, rounded to the value configured in `task/task.toml`. This is the matching-window board baseline divided by the implied equivalence ratio of about 1660.765 [ESTIMATE, board `T_b` divided by the configured target].
target_ms: 0.0011783232
target_window: device
- **Hardware** — [MEASURED, supplied B200 profile and job 1795816019] Grade on NVIDIA B200, SM100/SM100a, 148 SMs. Develop locally on GB300, SM103, with the card's locked runner. [ESTIMATE, supplied B200 specifications] Dense BF16 peak is 2.25 PFLOP/s and HBM bandwidth is 8 TB/s. Normalize capacity for each operation, dtype, and instruction path to the stricter of the validated local capacity and B200 = 1.0 [ESTIMATE, supplied hardware policy]. Use GB300 for correctness, compatibility and diagnosis.
- **Resource ceilings** — [ESTIMATE, supplied B200 limits] Shared memory is 48 KiB static/default per CTA, 227 KiB per opt-in CTA, and 228 KiB per SM, including dynamic buffers and padding. Limit use to 255 registers per thread and 65,536 32-bit registers per SM, 1,024 threads per CTA, and 64 resident warps, 2,048 resident threads, and 32 resident CTAs per SM. Keep clusters within 8 CTAs unless the target explicitly supports and opts in to a larger size, up to 16. Count allocated TMEM including granularity and simultaneous CTA residency against 512 columns (256 KiB) per SM. Total HBM including input, output, reference, harness, and native and PyTorch scratch must fit 180,000,000,000 bytes with runtime headroom. Use the strictest occupancy constraint with the actual compiled allocations. Use the queried SM count capped by the valid `FK_TARGET_SMS` override when present and use the queried count when absent. The local value is 148 [ESTIMATE, B200 scheduling contract]. Derive the build architecture from the device at runtime and cross-compile all official routes for SM100.

## 1. Problem contract (Math Spec)

Let `Q` be total query tokens, `H` the query head count, `D_c` and `D_p` the latent and positional widths, `P` the page count, `S` the page size, `B` the batch size, and `K` the length of the page-index array. Tensor axes follow the frozen card order.

| Argument | Shape | Dtype and role |
|---|---|---|
| `q_nope`, `q_pe` | `[Q,H,D_c]`, `[Q,H,D_p]` | BF16, token-major query components |
| `ckv_cache`, `kpe_cache` | `[P,S,D_c]`, `[P,S,D_p]` | BF16, page-major cache components |
| `qo_indptr`, `kv_indptr`, `kv_indices` | `[B+1]`, `[B+1]`, `[K]` | INT32 query offsets, page-list offsets, and page IDs |
| `sm_scale` | scalar | FP32 logit multiplier supplied by the card |
| `output`, `lse` | `[Q,H,D_c]`, `[Q,H]` | BF16 output and FP32 base-2 LSE in caller-owned destinations |

- For query offset `i` in a sequence of length `q` with `k` cached tokens, gather its sequence's page list in order. Allow key position `j` exactly when `0 ≤ j < k` and `j ≤ k - q + i`. Use the same compressed-cache vector both for the latent score and as the value.
- For each allowed key, the logit is `sm_scale × (⟨q_nope, ckv_j⟩ + ⟨q_pe, kpe_j⟩)`. Weight the values by the softmax of these logits. Return `logsumexp(logits) / ln(2)` with masked positions contributing zero exponential mass. The card reference evaluates the math in FP32 before the BF16 output conversion.
- Match the card's empty-range behavior. A sequence with no queries writes no rows. A sequence with no KV has zero output and negative-infinite LSE. Keep all writes inside the assigned sequence and the caller's destination shapes.

## 2. Decision DAG + phase order

| Phase | Goal | Decision and close |
|---|---|---|
| M0 | Establish the full-coverage seed dispatch, cross-kernel contract, and legal B200 launch resources. | D0.1 → standalone M0-gate |
| M1 | Test the one-tile fast path inside the established unsplit route. | D1.1 ⇐ D0.1, after M0-gate → standalone M1-gate |
| M2 | Test lower next-tile address pressure within the wide seed schedule and live-set budget. | D2.1 ⇐ D0.1, after local M1-gate → standalone M2-gate |
| M3 | Complete the evidence for D0.1's MMA consumption paths. | D3.1 ⇐ D0.1, after local M2-gate → standalone M3-gate |

Build each experiment as its own candidate from the verified D0.1 seed. Priority follows the phase order. File the local gates in order and start M2 once the local M1 gate is ruled, including while its official trial is pending.

## 3. Decision details

### M0 — Verified seed dispatch

#### D0.1 Shape dispatch and B200 resource contract

- **Action** — Use the verified seed's ordered direct, split-and-merge, and unsplit tiled routes with the destination-passing ABI and B200 resource envelope. [VERIFY: correctness] [VERIFY: ncu-direct]
- **Purpose** — Give tiny KV lists a direct reduction, expose enough CTAs when the query grid is small and the KV list long, and reuse each gathered KV tile across the query/head rows of the tiled regimes.
- **Trigger condition** — Route from host-visible total query count, batch size, and page-list length using Worked Example. Use per-sequence offsets on device for ownership, active tile limits, and the per-row causal mask.
- **Cost** — The split route adds a producer/merge launch boundary and FP32 scratch. The wide tiled route trades a larger CTA live set for KV reuse. Account for all compiled resource allocations and scratch against §0 before launch.
- **Depends on** — The frozen card ABI and verified seed. ⇒ D1.1, D2.1

**Seed topology** [ESTIMATE, source-derived from the hash-matched seed]

- Direct CTAs own a token/head row and reduce the masked page list directly in FP32. Tiled CTAs own a sequence-local block of packed token/head rows, keep the query and FP32 row statistics and value accumulator live across the KV stream, and reuse the CKV tile across score and value products. The score and value reductions accumulate in FP32, with BF16 probabilities at the value multiply. The wide regime uses a feature-major, single-buffered FP32 value accumulator. Its lane distribution and compiler-managed operand staging are checked from compiled artifacts.
- [SYNC: none] [PHASE: none] Use the seed's CTA-wide Triton computation with compiler-managed staging. The source declares a single cooperative computation per CTA. The split-route handoff is an ordered global-memory boundary between kernel launches.
- [GATHER: serial] Index issue order is tile-dependent. Load the active slice of page IDs as a tile, then gather CKV and positional rows for those IDs. There is no separately scheduled index lookahead. Tile reuse amortizes index work across the packed query/head rows. Retain the CKV operand through its score and value consumers, release current-tile logits after probability formation, and carry only the query and online state to the next iteration. The staging depth starts at the seed values in Worked Example.
- **Operand and staging inventory** — Query operands are CTA-local and live for the CTA's scan. CKV and positional key operands are compiler-staged on the tiled path. CKV serves both score and value products, and the positional key serves scores only. Logits, probabilities, and accumulator conversion layouts are CTA-local compiler allocations. Treat the compiler's SMEM, TMEM and register report as the allocation bill. The source and archived launch profile establish the logical operands and aggregate SMEM, with per-operand instruction encodings left to the compiled report.
- **Cross-kernel ledger** — Split producer writes normalized partial values in `[Q,H,partitions,D_c]` and partial base-2 LSE in `[Q,H,partitions]` to FP32 buffers allocated by the wrapper. The producer writes every active row/partition, including a zero value and negative-infinite LSE for an empty partition. The same-stream merge reads both buffers after the producer, weights each partial by its relative LSE mass, and writes both caller destinations. The buffers need no separate clearing.

**Wide-route schedule and live-set contract** [MEASURED, archived SM100 seed probe in Worked Example]

| Segment | Observed wide seed issue order and wait target | Coexisting fragments budgeted at that boundary |
|---|---|---|
| Prologue fill | Stage stationary queries and commit the first tile's CKV and KPE copies before the score path consumes them. | Query operands, initialized FP32 online state, first-tile page IDs, masks and copy addresses, and the initialized value accumulator. |
| Score and softmax | Drain the current tile's copy groups before score issue. Issue positional MMA and wait for its completion before transferring its result as the content MMA seed. Issue content MMA and wait for its completion before reading the combined score. The previous value MMA can remain in flight through the row statistics. | Stationary queries, current CKV and KPE, the positional-to-content score handoff followed by the combined score, row max and sum state, current-row masks, and the prior value accumulator and its consuming operands. |
| Probability conversion and exchange | The previous value MMA completion is the steady-state reuse wait for the probability exchange and value accumulator. Its first check in the sampled SASS is after row reduction and before BF16 packing and shared exchange overwrite. | FP32 probabilities and their BF16 conversion transiently coexist with row scaling state. Conversion ends the FP32 probability live range before value issue. |
| Value rescale and issue | After the reuse wait, rescale the resident value accumulator, write it back, then issue and commit the value MMA against the current CKV and BF16 probability face. | Current CKV, shared BF16 probabilities, rescale factors and online row state, and the transient lane-register window of the value accumulator. |
| Next-tile supply | Issue the next page-ID loads and dependent CKV and KPE copy groups after the current value commit. The next score consumes that tile after its copy wait. | Current CKV and probability face held for the in-flight value MMA, its resident accumulator, online row state, and only the next tile's pending page IDs, masks, and copy addresses. |
| Drain and output | Wait for final value completion and drain remaining copy groups before retiring staging and normalizing the output. | Final value fragment and its normalization and output conversion, row statistics, and destination addresses and masks. |

Use the segment caps in Worked Example as upper bounds. In the wide score-to-value chain, the score tile has query/head-row by key ownership and the value multiply consumes its converted probability tile in key by row orientation. [SOURCE: smem] The observed probability exchange stages the BF16 face for the value consumer after the prior value reuse wait. Its compiler-selected store and MMA operand read are checked in the compiled report. The exchange lifetime ends when that value consumer retires. The wide FP32 value accumulator resides in TMEM between iterations. A probe that shows a different exchange orientation, reuse target, or residency falsifies the contract.

#### M0-gate — Gate

- [ ] **Entry prerequisite** — A whole-machine smoke probe on the seed tree compiles and launches all selected kernels at their real workload shapes, including the split producer and merge. Synchronize each workload to catch launch errors. Record the passing job before filing the gate.
- [ ] **Correctness and split continuity** [VERIFY: correctness] — Submit M0-gate on its own with full-card correctness PASS for both outputs. On the split route, confirm the result follows changed inputs on successive card rounds. Check the earlier runtime-error cases in Worked Example explicitly.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Record a dispatch probe with the observed kernel sequence, CTA grid and block, and selected specialization per workload. The expected count is one launch per direct/unsplit call and two launches in producer-to-merge order per split call [ESTIMATE, derived from the seed routing contract]. Match every route in Worked Example. Compile those selected configurations for SM100, validate legal launch resources from compiled metadata against §0, and record the SM100 compilation and local launch as separate readings. A missing route, wrong sequence, or broken resource bound falsifies D0.1.
- [ ] **Wide topology** — Record a compiled SM100 probe verdict for the wide reference sample that checks the linked copy and MMA wait targets, probability exchange, accumulator residency, and segment live-set bounds in Worked Example. Record the tiled BF16 MMA operand path and FP32 accumulation from the SM100 lowering. Keep the disassembly as report evidence.
- [ ] **Feed mechanism** [VERIFY: ncu-direct] — For the reference sample and route in Worked Example, check `stall_long_sb` against the seed diagnostic band from that section. Use the same GB300 card profiling path and locked clocks. The reading tests the local feed mechanism.
- **Advisory NCU analysis** — Use launch resource counts and spill sectors to explain a route or resource mismatch. Job 1795816019 profiles the local seed sample. The board baseline supplies timing and has an empty NCU record.

### M1 — Single-KV-tile specialization

#### D1.1 Static trip count for an eligible unsplit tile

- **Action** — Specialize the existing unsplit tiled route to a compile-time single KV iteration when the full page-index array fits its selected KV tile.
- **Purpose** — [ESTIMATE] Remove runtime trip-count control and loop-carried scheduling overhead where the work fits in one tile. The full-card B200 gap from submission 107558 to 104795 justifies testing the latency hypothesis independently. [MEASURED, official submissions 107558 and 104795] See §0 for the scores.
- **Trigger condition** — M0-gate has passed and dispatch has selected an unsplit tiled route with `K ≤ B_N`, where `B_N` is its KV tile width. Preserve each sequence's actual page bounds, the per-row causal mask, and empty-row outputs. Worked Example identifies the selected workloads and an over-limit control.
- **Cost** — Another compiled specialization and possible allocation changes from static scheduling. Preserve tile geometry, warps, partitioning, intermediate ABI, and the §0 B200 ceilings. [ESTIMATE] The fast path removes dynamic iteration control only if the compiler had retained it in the seed. A paired compile probe can falsify that hypothesis, and official full-card B200 A/B determines its score impact.
- **Depends on** — ⇐ D0.1

- [SYNC: none] [PHASE: none] Inherit CTA-wide staging. [GATHER: serial] The tile's page IDs feed the dependent CKV and KPE loads. Tile reuse amortizes this dependency across packed query/head rows.

#### M1-gate — Gate

- [ ] **Correctness** [VERIFY: correctness] — Full-card PASS under the unchanged §5 check. Record the eligible routes, the over-limit control, and the earlier runtime-error cases. Validate the compiled SM100 resource limits and synchronize the local calls.
- [ ] **Mechanism-verification line** — Use a paired compiler and launch probe on the seed and candidate. The eligible unsplit variant selects a static trip count of one [ESTIMATE, its KV coverage fits in one tile] and has no KV loop control driven by a runtime trip count. Check control-flow or specialization evidence from compiled Triton IR or PTX together with the real launch record. The over-limit control keeps the general loop. Record the probe verdict and job; equivalent seed and candidate control flow falsifies the expected removal of runtime control.
- [ ] **Performance** — Report the full-card device geomean in §0's window relative to the measured board reference `T_b` and the configured stop. Hand off the correctness-qualified candidate as a separate commit for official B200 evaluation. Record the full-card comparison with submission 107558 when it returns. The local reading diagnoses the mechanism and the official reading determines promotion.
- **Advisory NCU analysis** — Compare launch resources and spill sectors for eligible cases and the control. Use the official B200 comparison for the latency and score hypothesis.

### M2 — Wide tiled issue order and live-set budget

#### D2.1 Qualify a narrower next-tile live set on the D0.1 wide route

- **Action** [ESTIMATE] — Test shortening the lifetime of lane-local next-tile address and mask fragments at their page-load and copy consumers within D0.1's wide seed schedule.
- **Purpose** — [ESTIMATE] Reduce supply-phase register pressure and local-memory spill traffic on B200 while preserving the overlap between the value MMA, next-tile copies, and following score work. The observed wide seed spill instructions motivate a distinct test against submission 107558 to address the official gap in §0.
- **Trigger condition** — After the local M1 gate is ruled, start from the D0.1 seed and test the wide unsplit specialization with a multi-tile KV span. The paired comparison uses the seed sample in Worked Example.
- **Cost** — Rematerializing cheap address components can add integer instructions or lengthen the copy dependency chain. Preserve the tile, accumulator residency, staging topology, wait targets, and §0 limits. If the probe exceeds a segment cap, first shorten duplicate address and predicate lifetimes, then test rematerializing cheap offsets at their consumers. A persistent cap miss or increased spill traffic falsifies the candidate.
- **Depends on** — ⇐ D0.1

- [SYNC: none] [PHASE: none] The reading covers compiler-managed CTA staging. [GATHER: serial] For each tile, dependent CKV and KPE copies follow the page-ID loads. The next tile's supply issues after the current value MMA commit and can run while that MMA is in flight.
- [EXPR: A=none(tl.dot(input, other, acc=None, input_precision=None, allow_tf32=None, max_num_imprecise_acc=None, out_dtype=triton.language.float32, _semantic=None)); B=cp.async.wait_group 0, mbarrier.try_wait.parity.shared.b64; C=-] Record the installed Triton API and the compiled scheduling settings. Verify the copy depth, barrier producer-to-consumer targets, and the placement of each wait in the compiled probe.

#### M2-gate — Gate

- [ ] **Correctness** [VERIFY: correctness] — Full-card PASS for both destinations with the existing §5 judge, including the previously failing workloads and a wide ragged multi-trip case. Validate the compiled SM100 resource limits and synchronize local launches.
- [ ] **Mechanism-verification line** — Obtain a paired seed and candidate probe verdict for the same wide specialization in Worked Example. Trace copy-to-score, positional-to-content, content-to-softmax, prior-value-to-reuse and final-value-to-drain in the SM100 artifacts, and attach the SASS transcription as report evidence. PASS requires the measured wait targets and order, all segment peaks within their seed caps, and a strictly lower next-tile supply peak. An ordering violation, an FP32 probability fragment live at value issue, or a supply peak at or above the seed falsifies the corresponding mechanism. Use a GB300 launch as a separate compatibility reading.
- [ ] **Performance** — Report the full-card device geomean in §0's window relative to the measured board reference `T_b` and the configured stop. Hand off the correctness-qualified candidate as a separate commit for official B200 evaluation. Record its full-card comparison with submission 107558 even if a different seed has since taken the lead. Promotion requires improved full-card official B200 SOL over the current leader of the campaign.
- **Advisory NCU analysis** — On the paired wide sample, compare local spill load and store sectors and long-scoreboard stalls. Attribute any added traffic or longer copy dependency chain before using the official B200 score to assess the tradeoff.

### M3 — Seed MMA consumption-path evidence

#### D3.1 Complete the D0.1 per-consumer ledger

- **Action** — Record the per-consumer probability exchange and accumulator handoffs from the hash-matched SM100 seed, beginning with the wide BF16 exchange.
- **Purpose** — Identify which fragments and buffers feed each MMA and where each can be reused. [MEASURED, official B200 submission 107558] Use the seed that scored 0.970082 SOL with 38/38 workloads as the architecture evidence for this diagnostic.
- **Trigger condition** — After the local M2 gate is ruled, trace the tiled routes from the D0.1 seed. Match the seed source digest to the campaign record and use the compiled samples in Worked Example.
- **Cost** — A cross-compile and disassembly check. Keep the exchange in D0.1's existing shared-memory budget and account for the BF16 register fragments through their consuming MMA where applicable.
- **Depends on** — ⇐ D0.1

**Intermediate consumption-path ledger** [MEASURED, seed SM100 disassembly and compiled layout trace in Worked Example]

| Consumer | Producer fragment ownership | Consuming operand | Storage ruling and lifetime | Write family | Read family |
|---|---|---|---|---|---|
| Wide unsplit value MMA | Score M owns packed query/head rows and N owns keys. The score TMEM load maps row positions across lanes and key positions within lane registers, with warps covering the remaining row and key positions. Softmax and BF16 packing preserve that ownership to the shared store. | B owns key by packed query/head row. The value MMA assigns M to latent features and N to packed query/head rows, with CKV on A. | [SOURCE: smem] The CTA-local BF16 exchange supplies the orientation change through its B descriptor. Each tile writes after the previous value completion releases the buffer. The face stays live through the current value completion, including the final drain. | Vector shared store `STS.128`. | Direct shared-descriptor read by `UTCHMMA`. |
| Short unsplit value MMA | Warp score accumulators own packed query/head rows by keys, with warps distributed along the score N axis. BF16 packing retains the score fragment ownership before staging. | A owns packed query/head rows by keys. Value warps are distributed along the output-feature axis and read the probability fragments for their key reductions. | [SOURCE: smem] The logical orientation agrees. The shared exchange redistributes fragments from the score warp ownership to the value A layout. It is live through the final matrix load of the tile. Each loaded register fragment stays live through its last value MMA use. | Matrix store `STSM`. | Matrix load `LDSM` into A registers for BF16 `HMMA`. |
| Medium unsplit value MMA | Warp score accumulators own packed query/head rows by keys, with warps distributed along the score N axis. BF16 packing retains the score fragment ownership before staging. | A owns packed query/head rows by keys. Value warps own output-feature fragments. | [SOURCE: smem] The logical orientation agrees and the exchange redistributes fragments to value warps. Shared storage lasts through the final matrix load. The downloaded fragments remain live through their last value MMA use. | Matrix store `STSM`. | Matrix load `LDSM` into A registers for BF16 `HMMA`. |
| Split producer value MMA | Each partition CTA's warp score accumulators own packed query/head rows by that tile's keys. BF16 packing retains the score fragment ownership before staging. | A owns packed query/head rows by keys. Value warps own output-feature fragments within the same partition CTA. | [SOURCE: smem] The logical orientation agrees and the exchange redistributes fragments to value warps. Shared storage lasts through the final matrix load. The downloaded fragments remain live through their last value MMA use. | Matrix store `STSM`. | Matrix load `LDSM` into A registers for BF16 `HMMA`. |

- **Accumulator inputs** — In the wide score chain, positional MMA produces a row-by-key FP32 fragment in TMEM. After positional completion, `LDTM` and `STTM` transfer it to the content MMA's TMEM accumulator with the same ownership. The content MMA consumes it as the initial accumulator and its completion releases the combined score to softmax. The wide value loop carries a feature-by-row TMEM accumulator, with a completion wait before rescale and writeback for the next value issue. The other tiled routes carry row-by-key warp registers from content to positional score accumulation and row-by-feature warp registers across value updates. Direct and split merge have no MMA consumption rows.
- **Falsification** — Fail the affected row if the shared write and consuming descriptor or register load do not trace to the same exchange, the producer or consumer fragment ownership differs, or the exchange is overwritten while its consumer can still read it.
- **Candidate for D0.1** [ESTIMATE] — Fold the verified rows into the foundation's topology contract when a measured reopen price supports reopening D0.1.

#### M3-gate — Gate

- [ ] **Mechanism-verification line** — Record a probe verdict against the seed signatures in Worked Example. Match each exchange's producer ownership, consuming operand, write and read families, and last use. For the wide route, trace the B descriptor back to the probability store and check reuse against value completion. Attach SM100 disassembly and layout evidence to the verdict.
- [ ] **Correctness and performance record** [VERIFY: correctness] — Record the evaluated tree's full-card §5 correctness and its device-window geomean relative to §0's measured board reference and configured stop. Reuse the same-tree reading under §6 for this evidence-only delivery.

**Gate rulings** — Record a clean `PASS` in one line with [MEASURED, job] evidence. `N/A` removes a line only when structural inapplicability surfaces at runtime. Admit `DEFERRED` only with a measured ref pass in the same resource envelope, measured local non-response and its mechanism, and a named later gate with a receiving lever and a falsification test. Re-establish those conditions at every hop. Correctness, structural completion and metrics owned by the current milestone are rigid. Resolve all deferred lines at the final gate by PASS or the §6 INFEASIBLE route. A performance pass requires its mechanism line to close as well.

## 4. Known dead ends

The current student's ledger has no measured dead ends. Earlier official coverage failures are recorded in Worked Example for regression checking.

## 5. Global correctness / performance gate

- Require the frozen SOL-ExecBench card to pass every required workload and both destination tensors, including its shape, dtype, sanity and integrity checks. [ESTIMATE, card acceptance specification] Default element bound is `0.01 + 0.01 × |ref|`, with matched fraction at least `0.99`; apply the card workload tolerance and its matching-negative-infinity rule.
- Preserve the card's timing protocol and complete workload geomean in the device window. Inspect selected launches, shared memory, register/TMEM occupancy, and scratch headroom before interpreting timings. Route a launch error to the selected specialization and its resource bill, and a numerical failure to sequence ownership, mask boundaries, destination writes, or the split handoff. Inspect both bank conflicts and sharing/staging volume when diagnosing excess SMEM traffic.

## 6. Rules

- Preserve the card, benchmark integrity and M0 topology and signature after green. Deliver decisions singly or in declared bundles. Gate rows stand alone. Build-phase checkpoints use compile and local-probe self-checks and are NEUTRAL before first whole-machine PASS. After green, use one whole-machine reading per delivery and attribute the reading to its exact tree and job. A post-green gate may use that tree's existing reading. Record shared resources and all decision IDs joined with `+` for a bundle. A bundle's verdict applies to the combination.
- Introduce each new high-risk runtime mechanism with its own whole-machine smoke. If the same bundle fails whole-machine twice, unbundle and use the conservative form temporarily to get green, then reintroduce each mechanism separately with a measured reading. Record each temporary downgrade and restoration in the driver's ledger.
- Mark measured facts with [MEASURED] and the source or job. Mark analytic expectations and source-derived launch predictions with [ESTIMATE] and their basis. Preserve the best confirmed official B200 seed as official comparisons arrive.
- Use the supplied `prior/` and committed workspace seed, the frozen `eval/` card, the assigned `hw_kb/triton/sm100/` tree, and public mechanism references. Reuse prior code only where its license permits. Exclude private oracle code and code copied from online sources from the milestone, KB, and probes. Keep implementation bodies out of milestone text. Reject copied code and harness edits when reviewing a delivery.
- **INFEASIBLE** — Provide metric-by-metric reference comparison before asking meta to stop. [ESTIMATE, policy criterion] The stop requires a BLOCKED reachability counter-proof with `floor_opt > target × 1.20`. Use meta diagnosis `cause_class: INFEASIBLE` with that evidence for a final stop.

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

- [MEASURED, frozen card metadata] The 38 workloads `wl0`–`wl37` use `H=16`, `D_c=512`, `D_p=64`, `S=1`, and `P=989669`. The fixed workload table is `eval/leaderboard/problem.json` under `group`, with each row's complete axes and input files. Across that table `B=1…56`, `Q=1…16384`, and `K=5…17759`.
- [ESTIMATE, dispatch table transcribed from the hash-matched seed and evaluated on the frozen axes] Apply the rows below from top to bottom for `Q>0`. Empty `Q` returns without a launch. Tiles are packed query/head rows × KV positions. Stages are starting values.

| Route | Ordered selection and tile | Warps / stages | Expected card workloads |
|---|---|---|---|
| Direct | `K≤16`; one token/head row × `max(4,next_pow2(K))` | 4 / 1 | wl6, wl8, wl9, wl10, wl36 |
| Split-KV | `Q≤128` and `K>256`; 16 × 32 producer, then row-wise merge | 4 / 1 each | wl16 |
| Short unsplit | `Q≤128`; 16 × `clamp(next_pow2(K),32,128)` | 4 / 1 at width 32, 8 / 1 at 64 or 128 | wl0, wl1, wl2, wl3, wl11, wl13, wl14, wl17, wl18, wl23, wl26, wl27, wl29, wl30, wl31 |
| Medium unsplit | `Q<512`; 32 × 32 | 4 / 2 | wl4, wl5, wl21, wl22, wl35 |
| Wide unsplit | Remaining queries; 64 × 64 | 8 / 2 | wl7, wl12, wl15, wl19, wl20, wl24, wl25, wl28, wl32, wl33, wl34, wl37 |

- [ESTIMATE, seed launch arithmetic] Direct and merge use a `(Q,H)` grid. Split uses `(Q,partitions)`, with `partitions = min(32,next_pow2(max(2,ceil(4 × effective_SMs / Q))))`. Divide each active KV tile range among those partitions. The split case `wl16` uses 32 partitions at 148 effective SMs and `4 × 22 × 16 × 32 × (512+1) = 23,113,728` bytes of FP32 scratch. Short unsplit uses `Q` CTAs. Medium and wide use `ceil(Q / (B_M/H)) + B - 1` CTAs with sequence-local ownership and guarded excess CTAs, where `B_M` is the packed row tile size.
- [MEASURED, GB300 job 1795816019] On `wl0`, the seed profiled one `_prefill` kernel per call at grid `(33,1,1)` and block `(256,1,1)`, with 149,504 bytes dynamic SMEM and zero static SMEM. The median of the eight `stall_long_sb` readings was 3.135 stalled warps per issue-active instruction. [ESTIMATE, template band ×1.25] Use an upper median of 3.91875 for the M0 same-route feed diagnostic. [ESTIMATE, B200 SMEM limits and this launch footprint] A matching SM100 footprint would require CTA opt-in and cap residency at one CTA per SM on shared memory alone. Use compiled SM100 metadata for the actual B200 limit.
- [MEASURED, official submission 107436 and frozen card] The incomplete trial scored 0.868409 SOL with 34 of 38 workloads timed. Verify the exact frozen inputs for each runtime-error case in the table. The grader details are empty. [MEASURED, official submission 107558] The matched seed timed all four and all 38 workloads.

| Case | UUID | Q / K | Seed route |
|---|---|---|---|
| wl0 | `55b51e96-eecc-4dc9-814a-0f1301b2951e` | 33 / 34 | Short unsplit |
| wl17 | `cb60b649-f5da-49a7-b21e-0b9022bf9ff1` | 15 / 18 | Short unsplit |
| wl21 | `4eeb9b51-ce9b-40a3-9f8f-2604fed79629` | 199 / 203 | Medium unsplit |
| wl23 | `9722a8a5-542e-4b96-b962-7ae93eb259ac` | 96 / 98 | Short unsplit |

- [ESTIMATE, D1.1 predicate applied to the card and seed table] Eligible workloads are `wl0, wl1, wl2, wl3, wl11, wl13, wl14, wl17, wl18, wl23, wl26, wl27, wl29, wl31`. The 14 workloads map to eight affected compile specializations. Use `wl30 (K=185, B_N=128)` as the short unsplit over-limit control. [MEASURED, prior generation run log] All eight affected specializations were reported to cross-compile for SM100. Local execution, correctness, and official B200 performance of D1.1 await gate evidence.

- [MEASURED, Triton 3.6.0 API and hash-matched seed SM100 cross-compile] The D2.1 starting point is `wl7` (`Q=1187, K=1205, B=3`) at `64 × 64`, eight warps and two stages. The printed `tl.dot` signature has no explicit wait argument. The compiled loop uses `tl.range` with `disallow_acc_multi_buffer=True`. The compiled allocation is 221,736 bytes of shared memory and 512 TMEM columns. [ESTIMATE, B200 SMEM and TMEM ceilings] Either allocation independently limits this specialization to one CTA per SM at those settings.
- [MEASURED, same SM100 compile and disassembly] The prologue, steady-state and exit copy waits all use `cp.async.wait_group 0`, emitted as `DEPBAR.LE SB0, 0x0`. The positional, content and value completion waits target the parity of the corresponding MMA barrier, with the previous value's barrier checked at reuse and the last value's barrier checked at drain. `PROBE PASS` for `SM100_seed_copy_wait_and_MMA_barrier_targets_static` on `_prefill` text SHA-256 `527c8ea0b7a2fba834404cfadd98906adb90c27906db90545115f3237690619a`. [MEASURED, GB300 job 1795817389 and focused seed probe] The same seed route launched and synchronized at the card shape. The focused launch's SM100 cross-compile reproduced the exact cubin used for the liveness reading.
- [MEASURED, same SM100 cubin, nvdisasm register liveness plus checked rescale fragment] Peak non-accumulator GPR working-set caps in 32-bit words per lane are **128** for prologue fill, **166** for score and softmax, **139** for probability conversion and exchange, **138** for value rescale and issue, **172** for next-tile supply, and **240** for drain and output. Count live or written lane GPRs at each instruction. Exclude the identified 128-word FP32 value fragment only in its TMEM load-to-writeback rescale window. Retain transient score and epilogue fragments in the count as a conservative upper bound. Account for SMEM and TMEM separately. Local-memory instructions are present in this baseline, so collect paired spill readings at this wide shape.

- [MEASURED, archived SM100 artifact associated with job 1795817389] In the `wl7` cubin identified above, the BF16 probability stores at PCs `0x4650` and `0x4660` use `STS.128` at the exchange base `0x32000`. The value `UTCHMMA` at `0x5340` reads that base through its B descriptor. The nearby `STSM` at `0x4680` and corresponding vector loads use the rescale scratch region at `0x36000`. The positional-to-content transfer is visible as `LDTM` at `0x2a90` and `STTM` at `0x2b00`.
- [MEASURED, Triton 3.6.0 SM100 cross-compile and nvdisasm] The D3.1 samples below use the submission 107558 source SHA-256 `c18c0fe162bb24f1da478c2b351a623b9fe3983f6514824e119b34804eeed0c0`. The compiled layout traces the matrix-load result to the value MMA's A operand in each sample. PCs identify representative instructions in the sampled `_prefill` text.

| Sample | Exchange write | Exchange read |
|---|---|---|
| Short width 32, wl2 | `STSM.16.M88.2` at `0x3380` | `LDSM.16.M88.4` at `0x33c0` |
| Short width 64, wl0 | `STSM.16.M88.2` at `0x2ac0` | `LDSM.16.M88.4` at `0x2b00` |
| Short width 128, wl23 | `STSM.16.M88.4` at `0x3df0` | `LDSM.16.M88.4` at `0x3e60` |
| Medium, wl4 | `STSM.16.M88.4` at `0x49f0` | `LDSM.16.M88.4` at `0x4ab0` |
| Split producer, wl16 | `STSM.16.M88.2` at `0x2fc0` | `LDSM.16.M88.4` at `0x3020` |
