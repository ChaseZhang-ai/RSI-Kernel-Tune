# rsi-fb-012 milestone

## 0. Problem statement and target

- Batched grouped-query decode over a paged KV cache. The destination-passing interface is `run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse)`. The frozen inputs and shapes are in `eval/leaderboard/problem.json` and summarized in Worked Example.
- The SOL-ExecBench board reference `T_b` has a full-group B200 device-span geometric mean of 0.16180530406483898 ms [MEASURED, `arch_baseline.json`]. The configured equivalence threshold is the geometric mean of the board's modeled per-workload `T_SOL` [ESTIMATE, card and governor ledger]. The card's FP32 definition supplies the numerical judge. The board timing archive contains no NCU signature. The local seed measurements in Worked Example supply the launch and resource comparisons for M0.
- NVIDIA B200 is the official target. The locked local GB300 runner supplies compile, correctness and mechanism evidence. Apply the B200 envelope in Worked Example to both. The official coverage and SOL objective is in Worked Example.

target_ms: 0.0008217786
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Contract |
|---|---|---|
| `q` | `[B,Hq,D]` | BF16 queries |
| `k_cache, v_cache` | `[P,S,Hkv,D]` | BF16 paged K and V, contiguous features |
| `kv_indptr, kv_indices` | `[B+1]`, `[T]` | INT32 row offsets and page IDs, with `T = kv_indptr[B]` |
| `sm_scale` | scalar | FP32 logit scale |
| `output, lse` | `[B,Hq,D]`, `[B,Hq]` | BF16 output and FP32 base-two log-sum-exp |

Query head `h` uses KV head `floor(h / (Hq/Hkv))`. For row `b`, use the page IDs in `kv_indices[kv_indptr[b]:kv_indptr[b+1]]` in sequence order. With logit `s_j = sm_scale · dot(Q, K_j)`, the output is `Σ_j exp(s_j)V_j / Σ_j exp(s_j)` and LSE is `log₂(Σ_j exp(s_j))`. An empty row yields zero output and negative-infinite LSE. Preserve the card's output shapes, dtypes and tolerances.

## 2. Decision DAG + phase order

| Phase | Delivery order | Goal |
|---|---|---|
| M0 | D0.1, D0.2, D0.3, then M0-gate | Build and smoke the two independently executable resource changes and verify the split producer's schedule before closing full-group correctness. |

D0.1 and D0.2 start from the supplied seed. Prioritize the direct path on the evidence of two official failures in that specialization, then take the large-batch producer and merge. Deliver each resource change in its own commit with a scoped smoke probe, so the failed regime can be attributed to the specific change. Their dispatch predicates are disjoint. Complete D0.3 on the half-width producer. Preserve the separate source identities for official evaluation and keep the pending recovery artifact available as a distinct candidate.

## 3. Decision details

### M0 — Runnable B200-safe decode

#### D0.1 — Bound shared memory for the widest single-row direct specialization

- **Action** — Extend the seed's per-head direct path to the affected single-row bucket with one CTA per query head, a single launch and no split scratch. Preserve the seed dispatch for the other single-row buckets.
- **Purpose** — Test whether removing grouped-head MMA staging and value-slice cooperation brings the affected launch under the B200 default shared-memory budget.
- **Trigger condition** — The seed selects its widest grouped direct tile for a single row. The failed cases and the passing same-specialization control are in Worked Example. Select by the seed's shape predicate.
- **Cost** — Per-head ownership repeats some KV fetch work within each group and uses more CTAs. Keep the query and FP32 reduction state CTA-local. Limit the live set to the current token tile, score/reduction state and a weighted-output accumulator. Reuse storage after the score reduction where possible. The scalar direct form has no MMA-to-MMA probability exchange.
- **Depends on** — Root, supplied seed and card contract.
- **Verification** — [VERIFY: ncu-direct] Compile the exported specialization for SM100 and smoke the affected cases and passing control on GB300. Check launch count, per-head grid and compiled static plus dynamic shared memory. A launch failure or a footprint above the default limit falsifies this configuration. Official retiming of those cases decides coverage.
- [SYNC: none] CTA-local reductions carry the score and normalization state. [GATHER: serial] The current tile's page IDs supply its masked KV fetches. Independent lanes and head CTAs provide latency cover. [PHASE: none] Each CTA owns one query head.

#### D0.2 — Halve the large-batch split token tile

- **Action** — Use a half-width token tile in the seed's large-batch split producer and its matching merge. Derive slot ownership, scratch size, live-record count and terminal-tail bounds from the same tile and SM-derived cap.
- **Purpose** — Test whether a smaller per-CTA working set relieves register or shared-memory residency pressure on the large-batch path that failed officially.
- **Trigger condition** — The seed selects its large-batch split regime. The failed case and the passing adjacent cases are in Worked Example. The failing row lengths are within the seed split cap.
- **Cost** — Shorter tiles increase scheduled slots, FP32 partial-record traffic and merge work. Allocate bounded scratch before the launches and keep only current-tile operands and the FP32 numerator, peak and normalizer live across a terminal continuation. Count resource allocation rounding and all resident CTAs. The merge still follows the same ordered kernel boundary.
- **Depends on** — Root, supplied seed split/merge contract.
- **Verification** — [VERIFY: ncu-direct] Compile the exported split and merge specializations for SM100 and smoke the large-batch cases in Worked Example. Confirm the actual grid, resource-limited residency, scratch allocation and terminal-tail coverage. A launch failure, a lost tail, a residency regression or a scratch overrun falsifies the choice. Official results decide coverage and whether the extra merge work is worth the smaller tile.
- [SYNC: none] The split/merge handoff is a global record. [GATHER: serial] Read current-tile page IDs before dependent KV fetches. The merge reads row offsets before fetching that row's records. Independent lanes and CTAs cover these dependencies. [PHASE: none] The producer uses CTA-cooperative warp MMA.

**Split/merge contract and intermediate consumption-path ledger**

| Intermediate | Ownership and lifetime | Ruling and check |
|---|---|---|
| Score → probability → value MMA | The split producer owns a disjoint row interval. Preserve head-by-token probability ownership and consume one packed BF16 probability tile per current V tile. End the FP32 score live range at packing and release the packed face after consumption. | [SOURCE: smem] Use the seed's CTA-local probability exchange. Matrix store and matrix load are the observed access families in the prior scoped audit [MEASURED, Worked Example]. The new tile must fit the compiled resource bounds. A verified lane bijection with spill-free register residency could falsify the exchange ruling. |
| Q, gathered K and gathered V → their MMA operands | Carry Q through the owned split. Page IDs supply current K and V addresses. Release K after the score and V after the value product. In the terminal continuation, hold one tile's working set alongside the carried FP32 state. | Use the seed's CTA-local operand staging and reductions. Q and V feed their respective MMA operand reads. Where the compiler stages a K layout conversion, the score MMA consumes it within that tile. No role-separated async supply is introduced. |
| Split records → merge | One valid record per live split and query head contains the FP32 weighted-value numerator, base-two peak and FP32 normalizer. The final permitted split owns every remaining token in its row. | The merge reads only valid records for its row, rebases numerator and normalizer to a common maximum and emits both outputs. Check disjoint row ownership, output sensitivity and empty rows in the tail probe. |

#### D0.3 — Bind split-producer issue order to the live-set budget

- **Action** — Realize the measured current-tile issue and wait schedule within the per-segment live-set caps below.
- **Purpose** — Cover part of the current V fetch with probability packing while bounding residency through terminal continuation.
- **Trigger condition** — D0.2 selects the half-width split producer. Check the straight-line specialization and the continuation-enabled specialization, including a CTA that actually crosses the terminal split boundary.
- **Cost** — Early V issue can temporarily coexist with unpacked probabilities and the carried FP32 state. Keep the permitted fragments and release points paired with their issue order. Use the numeric non-accumulator caps in Worked Example.
- **Depends on** — ⇐ D0.2.
- **Verification** — [VERIFY: correctness] Require a scoped GPU probe to verify the order and per-segment caps from compiled artifacts and compare both outputs for an ordinary split and a terminal continuation against the card definition. Check the exported SM100 artifact as well as the launched local specialization.
- [SYNC: none] Operand staging uses CTA-local publication and consumption. [GATHER: serial] A tile's page IDs precede its dependent K and V fetches. [PHASE: none] The schedule is within one CTA-cooperative consumer.

**Issue and wait schedule with the permitted live fragments** [MEASURED, SM100 and SM103 compiled artifacts in Worked Example]

| Segment | Issue, overlap and wait target | Fragments allowed to coexist |
|---|---|---|
| Entry | Resolve row ownership before its Q fetch. The first K gather depends on the first tile's page IDs. There are zero lookahead beats [MEASURED] and no earlier tile to wait for. | Row-selection and addressing state, resident Q, initialized FP32 numerator and row statistics on the continuation path. |
| Page and K supply | Issue page IDs for the current tile before its dependent K fetch. K staging reads wait for current-tile publication. Q reads consume the Q published at entry and reuse it on continuation. K operand reads can interleave with score MMA as fragments become ready. | Resident Q and its operand fragments, current page IDs, addresses and masks, current K staging and fragments, plus carried numerator and row statistics when continuing. Release consumed K fragments after the score product. |
| Score and peak | The peak reduction consumes the current tile's finished score fragments. On continuation, the merged peak also depends on the previous tile's carried peak. The score and value MMA chains serialize through the probability dependency. | Resident Q, current score fragments, row reduction state and live addressing data for V. The previous numerator, peak and normalizer remain available for rebasing. |
| V issue, pack and publication | Start current-tile V fetch before probability packing completes. Outstanding V fetches can overlap the pack. The probability and V operand reads wait for their respective current-tile shared writes. | Resident Q where reused, current V addresses and fragments, and probability fragments during conversion, with the FP32 carried state and row scalars. End the upstream FP32 fragment's live range at conversion and retain only the packed probability face and row scalars from that path. |
| Value product | Issue current-tile value MMA as its packed probability and V fragments become ready. The continuation numerator is rebased before it feeds value MMA. The remaining carried-normalizer update can issue during the value MMA sequence. | Current packed probability and V fragments, the FP32 numerator and row statistics, and resident Q when continuing. Release V and packed probabilities at their last uses. |
| Terminal continuation | The next tile's page gather issues after the current value MMA sequence and the loop backedge. The next tile consumes the previous tile's FP32 state through register dependencies at rebasing. There is no separate previous-tile wait at loop entry and no lookahead fetch during the previous tile. | Resident Q, FP32 numerator, peak and normalizer, and scalar loop and addressing state. The next iteration opens a fresh tile working set. |
| Record publication | The store waits for the current value result and completed row statistics, after the final tile of the split. The merge consumes the resulting record across its existing kernel boundary. | Final FP32 numerator and row statistics, record addressing and store-layout temporaries. |

- **Spill response** — On a cap or spill miss, first shorten the live ranges of page offsets and masks at their last use. Next remove retained unpacked score or probability copies and retire packed operands after their consumers. If the miss persists, report the failing segment and its launch footprint to meta.

### M0 Gate

- [ ] **Entry prerequisite** [VERIFY: correctness] — Obtain a passing whole-machine smoke certificate on the delivered tree. Every kernel in the delivery list must lower and finish its launch at its real shape. The focused probes precede this certificate.
- [ ] **Standalone `M0-gate`** [VERIFY: correctness] — File the gate separately on the smoke-certified tree. Run the unmodified card's full workload-group correctness check for both `output` and `lse`. Verify split/merge continuity with the tail probe in Worked Example. Record the device-window timing on the full group.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — For D0.1, observe the direct grid and single launch in Worked Example and verify that the compiled `smem_static + smem_dynamic` fits the default B200 ceiling [ESTIMATE, B200 limit]. The seed used 53,256 B on both failed direct inputs [MEASURED, scoped seed audit]. Inspect the actual candidate launch on GB300 and the exported SM100 resource metadata.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — For D0.2, observe the producer and merge launch grids implied by the selected tile, confirm the scratch bound and retain at least the seed's effective producer residency on the matched failing workload after B200 resource accounting [MEASURED, scoped seed audit in Worked Example]. Record local load/store sectors alongside residency so any smaller CTA footprint paid for by spill is visible.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Verify the preserved indirect-feed path on the unchanged grouped-direct control in Worked Example. Require median `stall_long_sb` within its local seed band [ESTIMATE, 1.25× the matching job's median]. Collect scoreboard readings on the changed paths for attribution, where head ownership or tile size differs from the seed.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — Require the D0.3 scoped probe to pass on the delivered tree. Check the current-tile V/pack overlap in the compiled issue order and the live-set caps through the terminal backedge. Check that perturbing the continuation changes both outputs as predicted by the definition.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Require zero producer local load and store sectors on the ordinary and terminal fixtures [MEASURED, D0.3 audit in Worked Example]. Require the matched official workload's local producer `tensor_pct` to meet the Worked Example floor [ESTIMATE]. This catches severe tensor underfill while allowing for a shorter tile and a different launch grid.

M0 closes on correctness, resource bounds and mechanism evidence. Device time is recorded against the board reference and configured target for the campaign. A mechanism miss keeps M0 open even if measured time improves.

## 4. Known dead ends

| Evidence | Retry precondition |
|---|---|
| The previous topology-only and handoff-only decisions produced no new candidate reading and were rolled back [MEASURED, diagnosis trajectory]. | Deliver and smoke an executable source change under each decision ID. |
| The official seed returned runtime errors with empty details on the cases in Worked Example [MEASURED, submission 106717]. | Probe the changed dispatch and resources on the real cases and their passing neighbors. Confirm coverage with official results. |

## 5. Global correctness / performance gate

- Use the card's frozen DPS boundary, workloads, harness checks and SOL-ExecBench tolerance. The per-output match ratio applies to the elementwise bound `atol + rtol·abs(ref)`. The card also checks shapes, dtypes and finite values with its declared paired negative-infinity allowance. Exact tolerances are in Worked Example.
- Use the full official workload group and the authentic B200 SOL score for campaign progress. Keep the original timing protocol and device-window aggregation. Use local compiled resource readings, launches and correctness for mechanism checks.
- A direct-path launch error calls for checking compiled static plus dynamic shared memory and the selected specialization. A split-path launch error calls for checking grid and scratch ownership, the SM cap and effective residency. A tail-only mismatch calls for checking final-split coverage and record rebasing. If scoreboard stalls increase on an unchanged path, check the page-ID dependency and actual launch selection.

## 6. Rules

- Mount one launch risk at a time and use a compile and GPU contract smoke per decision. Build-phase commits are NEUTRAL. After the first whole-machine correctness PASS, each delivery receives one measurement. Record joined IDs and shared knobs or budgets for any later multi-decision delivery. A bundled verdict applies to the composite. Resolve member attribution through separate measurements. Keep gate rows standalone.
- If the same multi-decision delivery FAILs twice in a row, unbundle it for retry. Any temporary conservative form requires a `[PLACEHOLDER: <decision> → <real form>]` entry and a matching `[RESTORED: <decision>]` on restoration. Gate closure requires all such entries to be resolved. Freeze the accepted interface and resource topology after M0.
- Use [MEASURED] for readings with their job or artifact source and [ESTIMATE] for proposed values and derivations.
- Apply the four-state ruling to each applicable gate line. PASS records its measured result in one line. N/A removes a line when structural inapplicability is discovered at runtime. DEFERRED requires a measured same-envelope reference meeting the line, measured local nonresponse with an explanation, and a named later gate that can test that explanation. Correctness and structural completion are binary. Resolve any deferral by the final structural gate. INFEASIBLE requires a metric-by-metric reference comparison and the driver's BLOCKED reachability proof via the meta diagnosis.
- Read the card, supplied seed, prior provenance and licensed prior materials, and certified Triton SM100 KB entries. Private oracle and competitor implementation bodies are outside the allowed student read scope. Reject copied implementation or probe text from the web or sources lacking reuse permission. Preserve the evaluation harness, integrity checks and L0 implementation-body boundary.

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

- [MEASURED, card manifest] The group has 48 workloads, 32 query heads, 4 KV heads, head width 128 and page size 1.

| Workloads | Batch | Total KV indices | Cache pages |
|---|---:|---:|---:|
| wl0–wl15 | 1 | 2–546 | 8–9,347 |
| wl16–wl31 | 64 | 28,815–61,519 | 28,831–61,535 |
| wl32–wl47 | 16 | 1,020–23,079 | 1,070–32,348 |

- [MEASURED, official submission 106717 and `prior/B200_CAMPAIGN.json`] The seed timed 45/48 and reported partial SOL 0.841698. The archived leader is 0.992633. The objective is at least 0.992633 SOL with 48/48 timed. The preceding head-major direct and split overflow restructuring recovery passed 48/48 locally and is queued as submission 107409 [MEASURED, diagnosis and campaign record]. The per-head direct path and smaller large-batch tile test different changes.

| Decision | Smoke inputs and seed outcome [MEASURED, submission 106717 and card] | Candidate values [ESTIMATE] |
|---|---|---|
| D0.1 | `wl10` (72 indices, failed), `wl13` (87, failed), `wl9` (102, passed). All used the seed's 128-token grouped-direct tile. | For `B=1, 64<T≤128`, use a direct 128-token tile and grid `(Hq,)`, with 4 warps as the starting point. The CTA handles the complete output vector and LSE for its head. Require compiled static plus dynamic shared memory ≤48 KiB (49,152 B). |
| D0.2 | `wl19` (35,343 indices, failed), `wl18` (33,167, passed), `wl20` (37,519, passed) | For the seed regime `B>16`, use `N=64` tokens, down from 128, with seed starting values of 4 warps and 1 stage. Producer grid `(floor(T/N)+B,Hkv)`, merge grid `(B,Hq)`. |

- [ESTIMATE, D0.2 allocation from seed ABI] With `N` the selected tile, the first slot of a row is its start offset divided by `N` with floor rounding, plus its row index. The live record count is the row length divided by `N` with ceiling rounding, capped by the SM-derived split cap. With seed stride 136 FP32 words per record, scratch is `(floor(T/N)+B) × Hq × 136 × 4` bytes. On `wl19`, the longest row has 3,250 tokens [MEASURED, card offsets]. It needs 26 seed tiles or 51 candidate tiles. The grids grow from 340 to 616 slots per KV head and scratch from 5,918,720 to 10,723,328 B. The largest candidate allocation across the group is 17,843,200 B on `wl31`. Use the positive `FK_TARGET_SMS` override clamped to the queried SM count, or the queried count when the override is absent. With the local split cap of 148, `wl19` does not exercise terminal continuation. Probe a legal large-batch row of at least `148 × 64 + 1` tokens, followed by an unaligned nonempty row and an empty row. Perturb a tail-only value input and compare both outputs with the definition to check final-split ownership and handoff.
- [MEASURED, scoped seed audit `rsi-m0-topology.k7GbUS`] On `wl10` and `wl13` the seed grouped-direct kernel used 53,256 B dynamic shared memory and zero static. On `wl19` the seed producer used 40,960 B dynamic shared memory and zero static. The launch reported limits of 3 CTAs per SM from registers and 3 from shared memory. The audit observed CTA-local matrix store/load for the packed probability exchange. These GB300 observations describe the seed resources and identify what to check on the candidate. Official errors did not identify a cause.
- **D0.3 schedule and live-set audit** [MEASURED, `/tmp/rsi-split-schedule.6efNj2`] The seed's 64-token, 4-warp, 1-stage producer was specialized for both SM100 and SM103. Both artifacts put the first current-tile V load ahead of the final probability pack and issue the next page gather after the value sequence and loop backedge. The warp MMA paths use data dependencies and local staging barriers, with no async MMA-group wait. Issue order establishes the overlap opportunity. The disassembly provides no cycle-resolved overlap duration.

| Segment | Peak live 32-bit GPR + uniform words per thread, ordinary / continuation-enabled [MEASURED, maximum across both compiled targets] | Non-accumulator cap, ordinary / continuation-enabled [ESTIMATE, same units] |
|---|---:|---:|
| Entry | 30 / 53 | 30 / 53 |
| Page and K supply | 59 / 108 | 59 / 92 |
| Score and peak | 61 / 103 | 61 / 87 |
| V issue, pack and publication | 56 / 108 | 56 / 92 |
| Value product | 56 / 94 | 56 / 78 |
| Terminal continuation | N/A / 56 | N/A / 40 |
| Record publication | 33 / 36 | 33 / 36 |

- [ESTIMATE, derived from D0.3 compiled live ranges] Use the measured live-word peak as a conservative cap where accumulator fragments are partially live. In the continuation loop subtract the 16 independently live FP32 numerator words per thread, traced through the rebasing and value MMA. Count score fragments and row scalars conservatively in the caps. Shared backing is accounted separately. [MEASURED, compiled metadata] Dynamic shared memory is 18,432 B for the straight-line producer and 22,528 B for the continuation-enabled producer, with zero TMEM for both.
- [MEASURED, D0.3 locked GB300 probe] `wl18`, `wl19` and `wl20` each passed the card's 10 rounds with a matched ratio of 1.0. The ordinary and terminal synthetic rows contained 101 and 9,573 tokens, respectively. The final permitted split in the terminal case covered two full tiles and a 37-token remainder. A tail-only K/V perturbation changed both outputs as predicted by the definition. The following unaligned row and empty rows also matched. NCU recorded zero local load and store sectors on both fixtures and `wl19`. On `wl19`, NCU reported 7.73% `tensor_pct` and residency limits of 4 CTAs from registers and 5 from shared memory. The profiled SM103 binaries matched the inspected artifacts.
- [MEASURED, scoped seed audit `seed-wl19.csv`] The seed producer's local `tensor_pct` on `wl19` is 8.71%. [ESTIMATE, local mechanism floor] Require at least 6.53% on `wl19` for the half-width producer, using 75% of the matched seed reading rounded to two decimal places.
- [MEASURED, GB300 job 1795803675] The current seed's unchanged grouped-direct control `wl0` has median `stall_long_sb` of 6.95. [ESTIMATE, local seed band] Its M0 upper bound is `6.95 × 1.25 = 8.6875`. This checks for increased scoreboard stalls on the matched, unchanged route.
- [ESTIMATE, B200 hardware envelope from `prior/HARDWARE.md`] B200 SM100 has 148 SMs. Budget 48 KiB default and 227 KiB opt-in shared memory per CTA, and 228 KiB per SM. Apply the strictest residency limit after allocation rounding across 65,536 registers per SM, 255 registers per thread, 64 warps, 2,048 threads and 32 CTAs per SM, and 1,024 threads per CTA. Use ordinary CTAs with no cluster or TMEM allocation for these choices. Count all staging and padding. Total HBM use including inputs, outputs, harness, scratch and native allocations must stay below 180,000,000,000 B with runtime headroom. Check candidate metadata on SM100 and use SM103 for locked GB300 runs.
- [MEASURED, card judge configuration] Each workload has 10 correctness rounds, absolute and relative tolerances of 0.01 and a required matched ratio of 0.99. The paired negative-infinity allowance applies to the definition's empty-row LSE.
