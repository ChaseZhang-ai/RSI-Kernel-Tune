# rsi-fb-018 milestone

## 0. Problem statement and target

- **Operator** — Batched paged multi-head latent attention decode. Each sequence contributes one query per head. The destination-passing `kernel.py:run` accepts the definition's inputs and writes `output` and `lse` in place.
- **Scope** — The fixed workload group in `eval/leaderboard/problem.json`. See Worked Example for dimensions and the complete dispatch partition.
- **References** — The eager definition in the card is the correctness reference. `eval/bench.py` runs the card judge and timer. `eval/ncu_run.py` is the card's profiler entry point. The archived SOL-ExecBench B200 scoring baseline is `0.3967456894 ms` device geometric mean [MEASURED, `arch_baseline.json`]. The architecture reference for dispatch is the checked-in seed identified by `prior/B200_CAMPAIGN.json` and `prior/SOURCES.json`.
- **Hardware** — NVIDIA B200 SM100/SM100a is the official target. Apply the B200 ceilings and scheduling cap in `prior/HARDWARE.md` on all builds. Use GB300/SM103 to check compilation, correctness, and the launch mechanism. Official B200 evidence governs performance comparisons.
- **Judges** — Official B200 SOL must reach `0.994987` (the [MEASURED] public leader in `prior/B200_CAMPAIGN.json`) with complete coverage. The RSI loop uses the configured device geometric-mean stop threshold below [ESTIMATE, configured target, equivalent to about `464.2×` the archived reference throughput over the same window]. The card's per-call CUPTI kernel-span protocol includes the split merge when present.

target_ms: 0.0008546855
target_window: device

## 1. Problem contract (Math Spec)

Let B be the batch size, H the query-head count, C the content width, R the positional width, P the allocated page count, S the page size and T the length of the page-index list. The card supplies contiguous tensors with the following logical axes.

| Argument | Shape | Type |
| --- | --- | --- |
| `q_nope`, `q_pe` | [B, H, C], [B, H, R] | BF16 |
| `ckv_cache`, `kpe_cache` | [P, S, C], [P, S, R] | BF16 |
| `kv_indptr`, `kv_indices` | [B + 1], [T] | INT32 |
| `sm_scale` | scalar | FP32 |
| `output`, `lse` | [B, H, C], [B, H] | BF16, FP32 |

The offsets describe half-open CSR ranges whose terminal offset is T. For sequence b, let J be its index range and let pⱼ be the page named at index j. For head h, define the scaled score

```text
sⱼ = sm_scale × (dot(q_nope[b,h], ckv_cache[pⱼ]) + dot(q_pe[b,h], kpe_cache[pⱼ]))
output[b,h] = Σⱼ∈J softmax(s)ⱼ × ckv_cache[pⱼ]
lse[b,h] = log₂(Σⱼ∈J exp(sⱼ))
```

Cache terms denote the sole token in the card's page format. The content cache supplies both the content score operand and the value. For an empty CSR range, the output is zero and the LSE is negative infinity, per the card definition.

## 2. Decision DAG + phase order

| Phase | Decision root | Closing row |
| --- | --- | --- |
| M0 — workload dispatch and first runnable foundation | Workload dispatch | M0-gate |

- **Baseline evidence** — The workspace kernel matches the official seed in `prior/SOURCES.json`. Seed SOL and coverage are [MEASURED] in `prior/B200_CAMPAIGN.json`. The reference archive supplies the device baseline and contains no per-kernel NCU signature. The launch expectations are [ESTIMATE] from the seed's host dispatch and card shapes. Verify them on the candidate tree.

## 3. Decision details

### D0.1 Workload dispatch

- **Action** — Preserve the seed's dispatch from batch size and total index count to a direct per-head path, a direct all-head path, or a partial-decode launch followed by merge. The direct paths write both final destinations. The split producer covers disjoint CSR chunks and passes a partial value numerator and FP32 normalization statistics (peak and sum) per live slot and head to the merge. The merge consumes only the owning row's live slots and writes both final destinations. [VERIFY: ncu-direct] Launch sequence and grids.
- **Purpose** — Avoid merge and scratch on short single-sequence calls. Expose parallel work across the KV span on longer or batched calls and preserve row/head ownership at the producer-to-merge handoff.
- **Trigger condition** — Resolve the ordered regimes from B and T using Worked Example. Both direct predicates require a single sequence. Select the split chunk size by the indicated regime and always run merge after split decode.
- **Cost** — Direct per-head work repeats cache reads across heads. The split path adds a launch and global partial/statistics traffic. Partial and statistic storage types, launch dimensions and the scratch estimate are in Worked Example. Check compiled resources against `prior/HARDWARE.md`.
- **Depends on** — None. This is the foundation decision.

- **Topology rulings** — [SYNC: none] The producer-to-merge dependency is between kernels on the same stream. [PHASE: none] No same-role consumer warpgroup phase is part of this contract. [GATHER: serial] The seed's source has an index-to-address-to-cache dependency within the current tile. Index and cache operations are vectorized across page rows, exposing independent work across lanes and CTAs. The source specifies no ahead-of-tile index prefetch.

### D0.2 Resource topology by dispatch path

- **Action** — Certify the intermediate handoffs, CTA-local shared exchanges, and segment live sets below for each dispatch class under D0.1. [VERIFY: ncu-direct] Shared-memory footprint, tensor activity and local spill sectors.
- **Purpose** — Preserve reuse of the content cache across the score and value consumers, and preserve the compiler's cross-iteration gather schedule while bounding fragment coexistence.
- **Trigger condition** — Apply the row selected by the D0.1 dispatch and, on split calls, the corresponding merge row. Use the seed's compiled schedule for the all-head gather even though the source expresses an in-tile dependency. An isolated mismatch makes restoring just that seed handoff or wait relation a candidate for a same-tree pricing probe [ESTIMATE].
- **Cost** — Query and cache feed occupy shared memory in the all-head CTA. The weighted-value numerator and FP32 statistics stay live across tiles in registers. CTA exchange storage can be recycled after its last consumer. The split handoff costs global numerator and statistics traffic. Worked Example gives the measured budget and the B200 residency estimate.
- **Depends on** — ⇐ D0.1.

**Intermediate consumption ledger** [MEASURED, seed GPU cubins and lowered layouts in Worked Example].

| Dispatch | Producer → consumer | Physical orientation and ruling | Falsification |
| --- | --- | --- | --- |
| Direct per-head | FP32 content and positional reductions → scalar score and softmax → FP32 weighted-value reduction | MMA-to-MMA ledger: none. The content fragment feeds both reductions from its compute layout after the BF16 layout exchange. | Reloading content for the weighted reduction or introducing a second kernel breaks the seed path. |
| Direct all-head and every split producer | FP32 content score → positional score MMA | Head × token in the same accumulator layout. It feeds the positional dot's accumulator operand directly in registers. | A shared round trip or layout exchange between the two score chains breaks accumulator continuity. |
| Direct all-head and every split producer | FP32 combined score → FP32 softmax statistics and BF16 weights → value MMA A operand | Head × token throughout. Accumulator lane ownership differs from the BF16 A-fragment layout in the seed. [SOURCE: smem] Stage the packed weights for the matrix reload. | A spill-free, lane-by-lane accumulator-to-A bijection with matching outputs would falsify the need for the exchange. |
| Direct all-head and every split producer | Gathered content cache → score B and value B, positional cache → score B | Cache storage is token × feature. Score reads feature × token and value reads token × feature through their respective matrix loads. The content cache is landed once per tile and stays available through the value consume. | A second global content fetch for the value dot or overwriting the tile before its value read breaks reuse. |
| Every split producer → merge | FP32 normalization state and partial numerator → owning row/head live-slot reduction | Global scratch carries slot × head × feature numerators and slot × head statistics. The merge has no MMA-to-MMA intermediate. Its FP32 reduction state consumes the stored numerators and statistics. | A cross-row or masked-slot read, missing statistic, or failed split correctness check falsifies the handoff. |

**CTA shared-memory exchanges** [MEASURED, seed GPU cubins in Worked Example]. Each row gives the producer, consumer and lifetime for the named exchange.

| Dispatch and exchange | Shared write atom | Shared read atom | Lifetime |
| --- | --- | --- | --- |
| Direct per-head, content cache layout | `STS.64` | `LDS.64` | Gather layout → BF16 compute layout, before FP32 conversion. |
| Direct per-head, content query layout | `STSM.16.M88.2` | `LDSM.16.M88.4` | Query load layout → broadcast compute layout. |
| Direct per-head, inter-warp partial reductions | `STS` | `LDS` | Partial score or normalization/value reduction → participating warps at each exchange. |
| Direct per-head, output layout | `STSM.16.M88.4` | `LDSM.16.M88.2` | Packed output → coalesced final store layout. |
| All-head decode, content and positional queries | `STS.128` for each query | `LDSM.16.M88.4` for each query | CTA-resident across tiles, reloaded into score fragments as needed. |
| All-head decode, page IDs for content and positional layouts | `LDGSTS.E` into each index view | `LDS` for each view | Landing → cache-address formation for the corresponding tile, then reusable. |
| All-head decode, content cache tile | `LDGSTS.E.BYPASS.128` | Score `LDSM.16.M88.4`, value `LDSM.16.MT88.4` | Landing → both consumers finish their reads → next tile can reuse the buffer. |
| All-head decode, positional cache tile | `LDGSTS.E.BYPASS.128` | `LDSM.16.M88.4` | Landing → positional score operand read. |
| All-head decode, cross-warp reductions where needed | `STS` | `LDS` | Warp partials of peak/sum or batched slot ownership → CTA result. |
| All-head decode, BF16 weights | `STSM.16.M88.2` | `LDSM.16.M88.4` | Pack from score ownership → read by the value MMA. |
| All-head decode, numerator/output layout | `STS.128` | `LDS.128` for FP32 partials, `LDSM.16.MT88.4` for BF16 partials or direct BF16 output | Final conversion/layout exchange → global scratch or destination. |
| Merge, cross-warp reduction partials | `STS` | `LDS` | Warp partials → CTA result for the live slot group. |
| Merge, packed output layout | `STS.U16` on the single-sequence width, `STS.64` on the batched width | `LDS.U16` on the single-sequence width, `LDS.64` on the batched width | Final BF16 conversion → coalesced destination store. |

**Issue order and segmented live sets** [MEASURED, seed GPU cubins and lowered schedule in Worked Example]. Each segment uses its corresponding non-accumulator cap in Worked Example.

| Path and segment | Issue, wait target and latency hiding | Live fragments |
| --- | --- | --- |
| Per-head, gather/score | Load page IDs before forming cache addresses. Issue independent query and cache loads and interleave their consumption with score reductions. The local exchanges use warp/CTA synchronization. | Page IDs, masks and addresses until consumed, current content and positional operands, FP32 score/reduction partials. |
| Per-head, weights/value | Finish score peak before exponentiation. Reduce the weight sum and weighted content using the resident content fragment. | Content fragment, FP32 weights and denominator, value reduction partials. Release query, positional and score operands after their consumers. |
| Per-head, output | Normalize, convert and exchange for coalesced stores. No carried tile or async wait. | FP32 result and row statistics, then packed result and destination addresses. |
| All-head, prologue | Stage queries. Issue and wait for the first tile's page IDs in the prologue, then issue its cache copies and the next tile's page IDs before the loop. | Query tiles in shared memory, page-ID views, addresses/masks and copy state. The FP32 numerator and statistics are initialized. |
| All-head, score | At tile i's entry the copy wait covers cache for i and IDs for i+1. For the first tile both were issued in the prologue. For later tiles both were issued in the previous round. Interleave matrix loads with the content HMMA chain and extend the same accumulator with the positional HMMA chain. | Current query/cache fragments as consumed, FP32 score and resident FP32 numerator/statistics, next-tile predicates and address state. |
| All-head, normalization/pack | Start after the last score dependency. Interleave peak, exponentiation and reduction with rebasing the numerator and preparing the next gather. Finish the FP32 weight reduction and end the FP32 weight live range at the BF16 handoff. | Score/weight fragment through its last FP32 use, FP32 peak/sum and decay, packed BF16 weights, running numerator and next-tile address state. |
| All-head, value | Feed register-operand HMMAs from packed weights and the same shared content tile. Prepare the next addresses while current value fragments are consumed. In split producers the next cache copies begin among the final value HMMAs after the relevant shared reads. In direct all-head they begin after the last value HMMA issue. | Packed weight and content value fragments, rebased FP32 numerator/statistics, next-tile addresses/masks. Retire the consumed weight/value operands once the value chain completes. |
| All-head, loop tail | Finish issuing cache for i+1 and issue page IDs for i+2. Carry both to the next round's entry wait. The first in-loop consume needs the prologue warm-up described above. Tail predicates mask absent tiles. The exit copy drain precedes shared storage reuse. | FP32 numerator/statistics, outstanding copy groups, live addresses/masks and the single cache landing per stream. |
| All-head, output | Direct output uses final FP32 normalization. Split output publishes the FP32 statistics and converts the numerator only where required by the partial ABI. | Final numerator/statistics, output fragments and addresses. End the FP32 numerator live range as the partial or output representation is committed. |
| Merge, slots/statistics | Resolve row/head slots, issue masked maxima/sum and numerator loads from global scratch. Numerator loads can issue while the peak and scale are being resolved. | Live slot masks/addresses, FP32 maxima/sums and partial numerator fragments, running merge state for the grouped seed path. |
| Merge, weighted reduction | Use the group or row peak to weight the live partials and reduce numerator and denominator in FP32. Grouped merge retains FP32 peak/sum/numerator across groups. The existing single-pass merge combines these handoffs in one group. Neither path carries an async wait. | FP32 weights, numerator fragments, running or final FP32 normalization state. Release each partial group after its contribution. |
| Merge, output | Normalize and pack the value output and write LSE from the owning part. | Final FP32 numerator/statistics, packed result and destinations. End FP32 result lifetime at the BF16 output exchange. |

- **Spill response** — Shorten dead address/mask and conversion lifetimes first. If spills persist, rebuild cheap address expressions at use and load operand fragments only for their current consumer. If local sectors remain nonzero after both steps, report the failed segment to meta for re-pricing of the contract.

### M0 Gate (M0-gate)

- [ ] **Entry: whole-machine smoke certificate.** Record a passing GPU smoke on the delivery tree. Exercise every dispatch regime at real card shapes, including both split chunk sizes and both merge widths. Each delivered kernel must lower and finish its launch.
- [ ] **Correctness and continuity.** [VERIFY: correctness] The unchanged card judge must pass both `output` and `lse` on every official workload. On split cases both destinations must respond to the input through the live partials. Repeated bit-identical per-tensor errors on failed evals trigger a check of slot ownership, masked reads, and producer/merge order.
- [ ] **Mechanism-verification line.** [VERIFY: ncu-direct] On each card workload compare the warmed, single-call GPU kernel activity sequence with the seed-derived launch table in Worked Example. Require the exact launch order and count, with the table's grids where launch metadata is observable. Use a CUPTI activity probe for launch sequence and count in this run, where the automated NCU collection is disabled. Count kernels within the operator call only, excluding setup and warm-up. A missing merge, an extra launch or a wrong path fails the line regardless of elapsed time.
- [ ] **Resource-topology mechanism.** [VERIFY: ncu-direct] On the same-tree, same-clock GB300 witnesses in Worked Example, use the card's workload-scoped manual NCU window. Require total per-CTA shared memory within the per-kernel seed footprint and zero local spill load/store sectors [MEASURED, seed witness profiles]. Require `tensor_pct` on each all-head decode witness to reach at least `0.75×` its same-witness seed reading [ESTIMATE, lower bound to catch a lost overlap window while allowing scheduling variance]. Attach the per-exchange and wait-target transcription from the delivery build as report evidence. For a tensor miss check the first-tile warm-up and the cross-round copy dependency before adjusting the live set.
- [ ] **Indirect feed diagnostic.** [VERIFY: ncu-direct] When a same-workload, same-device NCU profile of the seed is available, compare the corresponding gather kernel's `stall_long_sb` with the seed reading [MEASURED] and use `1.25×` that reading as the upper band [ESTIMATE, policy default]. An over-band reading points first to serialization of the index/address chain. The current archive has no stall value and automated NCU is disabled. The activity-trace topology check is the operative mechanism check for this run.
- [ ] **Gate ruling.** Record PASS per line with same-tree GPU evidence and job ID. Use N/A only if a line proves structurally inapplicable at runtime. DEFERRED requires measured reference reachability within the same resource envelope, measured local nonresponse with an explanation, and a named later structural receiver. Correctness and dispatch conformance are binary. With M0 as the final scheduled phase, close every applicable line or document INFEASIBLE under §6. A correctness PASS with an unverified dispatch does not close M0.

## 4. Known dead ends

No student results. Iteration 0 stopped at the missing milestone before any correctness or performance measurement (`run.log`).

## 5. Global correctness / performance gate

| Signal | Requirement | If it misses |
| --- | --- | --- |
| Result values | The frozen SOL-ExecBench judge must pass both tensors for every workload. See Worked Example for the card's tolerance settings. | On direct and split paths check CSR bounds and page IDs, supplied scale, and base of LSE. On split cases also check the live-slot mask and merge ownership. |
| Launch topology | Match the M0 mechanism-verification line. | Check ordered dispatch and the launch path selected for the affected workload, then inspect grids or additional launches. |
| Hardware limits | Apply `prior/HARDWARE.md` to compiled configurations and aggregate scratch. Honor `FK_TARGET_SMS` for SM-sized scheduling resources. | Check compiled shared memory and registers, resident CTAs and TMEM, as well as allocations against the B200 device budget. |
| Device performance | Retain the configured §0 stop target and the unchanged card timer. Report the geometric mean and its timing-window basis. M0 closes on correctness and mechanism evidence. | Inspect per-workload readings and window basis. Official B200 evaluation decides SOL and full coverage. |

## 6. Rules

- **Delivery** — Deliver the decision before its separate closing gate row. Build-phase commits are NEUTRAL with a compile and probe self-check. A closing row always carries whole-machine verification, reusing a qualifying same-tree reading when the driver supports it. The gate freezes the DPS signature and dispatch topology.
- **Failure path** — Smoke after mounting each new high-risk mechanism. If a multi-decision bundle FAILs whole-machine twice in a row, unbundle it before another attempt. Record any temporary conservative substitution using the driver's placeholder marker and record restoration before submitting the gate.
- **Measurement discipline** — Measure each eligible commit once and mark the source of every reported quantity. Keep performance monotone outside measurement noise. A bundle records its joined decision IDs and shared budgets. Attribute its reading and any REVERT to the composite until individual retries supply evidence.
- **Evidence discipline** — Use [MEASURED] for archived and job readings with their provenance, and [ESTIMATE] for analytic or source-derived expectations with their basis.
- **Source boundary** — Use the editable workspace, the published card contract and judge, authorized `prior/` inputs, and `hw_kb/`. The harness's configured reference source paths, source URLs, and teacher-only trees remain forbidden to the student. Respect source licenses and keep public code out of the milestone, KB and probes. The milestone contains only decisions, parameters and interface contracts. The harness rejects source-boundary violations and changes to the frozen runner or judge.
- **INFEASIBLE** — Give a metric-by-metric reference comparison and the reachability counter-proof required by POLICY §3 and template A.6 before requesting a stop. The meta diagnosis is the stop channel.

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

- **Fixed card scope** [ESTIMATE, transcription of `eval/leaderboard/problem.json`] — 47 workloads, B in {1, 16, 64}, H = 16, C = 512, R = 64, S = 1 and P = 989,669. T spans 8 through 75,145 total indices. The card's `group` is the exact list of shape tuples and inputs.
- **Correctness settings** [ESTIMATE, transcription of the frozen judge and card] — Per tensor, at least 99% of compared elements must satisfy `abs(error) ≤ 0.01 + 0.01 × abs(reference)`. The card allows matching negative infinities. Preserve the sanity and integrity checks of the judge.
- **Official seed** [MEASURED, submission 106586, `prior/B200_CAMPAIGN.json`] — SOL 0.941304, 47 of 47 workloads timed, zero failures.

The following counts and grids are [ESTIMATE] by applying the seed's `run` dispatch to the card's full group. Grids are in CTAs. K is the split chunk size in KV indices and W is the merge output width.

| Ordered regime | Card workloads | Expected ordered launch activity |
| --- | --- | --- |
| B = 1 and T ≤ 16 | wl0 (T = 8) | One direct per-head launch, grid (H). |
| B = 1 and 16 < T ≤ 128 | wl1 (T = 108) | One direct all-head decode launch, grid (B). |
| Otherwise, B = 1 or T < 9,000 | wl2–wl21, wl23, wl25, wl27, wl30 | Split decode with K = 64, grid (B + floor(T/K)), then merge, grid (B, H, C/W). |
| Otherwise | wl22, wl24, wl26, wl28–wl29, wl31–wl46 | Split decode with K = 128, grid (B + floor(T/K)), then merge, grid (B, H, C/W). |

- **Seed launch parameters** [ESTIMATE, seed source] — Direct all-head and split decode use a 32-index tile and four warps. The split path uses W = 128 and FP32 partial numerators for B = 1, and W = 512 and BF16 partial numerators for B > 1. Each slot has H × C numerator elements and two FP32 statistics per head. The largest split workspace in the card is 10,749,312 bytes [ESTIMATE, wl41, 651 slots × H × (C × 2 + 2 × 4) bytes], excluding inputs, outputs and harness allocations.
- **Smoke witnesses** [ESTIMATE, selected from the card] — wl0, wl1, wl2, wl15 and wl41 exercise all dispatch branches, both chunks and both merge widths. The closing correctness and topology checks cover the full group.

**D0.2 topology evidence.** [MEASURED, locked GB300 runner] The seed source hash matches submission 106586. Local probe logs, CSVs, per-kernel GPU cubins, disassembly and live-range reports are in `/tmp/rsi-seed-topology.TmJScDar`. The `job.log` and `job-wl22.log` profiles use the card's real workload inputs at 1500/3996 MHz. The `*-sm100` cubins are offline cross-compiles that confirm the exchange families and wait relations on the official architecture. They provide compile evidence for B200.

| Witness | Decode kind | Decode shared B / CTA | Decode tensor_pct | Merge shared B / CTA |
| --- | --- | ---: | ---: | ---: |
| wl0 | Direct per-head | 8192 | 0 | — |
| wl1 | Direct all-head | 56576 | 0.05% | — |
| wl2 | Single-row split, K = 64 | 56576 | 0.12% | 2048 |
| wl15 | Batched split, K = 64 | 56576 | 1.54% | 4096 |
| wl22 | Batched split, K = 128 | 56576 | 3.82% | 4096 |
| wl41 | Batched split, K = 128 | 56576 | 12.66% | 4096 |

- **Shared and residency accounting** — All witness kernels launch with 128 threads, zero static shared memory and zero local spill sectors [MEASURED, NCU]. Compiled TMEM use is zero on both targets [MEASURED, compile metadata]. All-head logical payloads are 16384 B for content query, 2048 B for positional query, 32768 B for content cache, 4096 B for positional cache, 128 B per page-ID view, and 1024 B for BF16 weights [ESTIMATE, tile extents and storage types]. Each cache has one shared landing. The exit drain releases the feed storage for the epilogue. The all-head footprint uses opt-in shared memory. At the observed 204–206 registers per thread [MEASURED, seed NCU], the register file limits B200 to at most two such CTAs per SM [ESTIMATE, B200 register and shared ceilings].
- **Copy waits** [MEASURED, seed SASS and lowered schedule] — `DEPBAR.LE SB0, 0x0` occurs at the prologue wait for tile 0 IDs, at loop entry for cache i and IDs i+1, and at exit for the masked tail's outstanding copy groups. The prologue primes one cache tile and page IDs one tile ahead. No async MMA wait is present. The per-head and merge cubins have neither HMMAs nor copy-group waits.

**Non-accumulator working-set caps** [ESTIMATE, conservative upper bounds]. Entries are live 32-bit GPR words per thread in the segment order above. Each comes from the segment's measured peak total live GPR count [MEASURED, `nvdisasm` live-range reports], taking the larger of the GB300 cubin and SM100 offline cross-check where both are available. The bound includes any live accumulator words in the measured count so it remains valid when their exact allocation varies. These numbers describe working sets in the decision body.

| Kernel and variant | Segment caps, in order |
| --- | --- |
| Direct per-head | 52 / 53 / 33 |
| Direct all-head | 151 / 151 / 160 / 186 / 153 / 95 |
| Single-row split decode | 133 / 133 / 141 / 181 / 125 / 76 |
| Batch 16 split decode, either chunk | 134 / 134 / 156 / 177 / 138 / 79 |
| Batch 64 split decode | 131 / 131 / 143 / 183 / 124 / 72 |
| Seed grouped merge, single-sequence width | 28 / 30 / 15 |
| Seed grouped merge, batched width | 50 / 53 / 16 |
| Retained single-pass merge, slot tiles 8 / 16 / 32 / 64 | 25 / 25 / 18, 28 / 29 / 19, 36 / 36 / 20, 94 / 94 / 18 |

- **Retained delivery evidence** [MEASURED, same locked runner, `delivery/job.log` and `delivery/job-gate.log`] — The D0.1 KEEP tree clears the shared-memory, spill and tensor-activity bounds on the listed witnesses. On wl2, wl7, wl14 and wl9 the single-pass merge preserves the single-sequence exchange families and uses 2048 B shared per CTA. Offline SM100 compilation reproduces those exchange families and the shared footprint for all four slot tiles.
