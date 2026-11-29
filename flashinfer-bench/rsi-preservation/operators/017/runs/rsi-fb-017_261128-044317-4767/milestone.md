# Ragged causal grouped-query attention milestone

## 0. Problem statement and target

target_ms: 0.0001624965
target_window: device

- The frozen workloads, eager numerical reference and destination-passing entry are defined in `eval/leaderboard/problem.json`. The full-group device gate uses the geometric mean of per-call CUPTI kernel spans.
- [MEASURED, `arch_baseline.json`] The official B200 timing baseline T_b is 0.09606493986770405 ms in that window. [ESTIMATE, configured task target] The machine-read stop threshold is specified above. The exact B200 seed in Worked Example is the architecture reference for route comparisons.
- Apply the B200 resource limits in `prior/HARDWARE.md` on both targets, including the B200-normalized capacity ceiling and the runtime `FK_TARGET_SMS` clamp for per-SM sizing. Use GB300 for diagnostic execution and the SM100 build for export compatibility. Official B200 results determine coverage, ranking and promotion.

## 1. Problem contract (Math Spec)

- `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` writes token-major BF16 attention output and FP32 base-two log-sum-exp. Q, K and V are token-major BF16. The INT32 offset arrays delimit each request. Each query head attends to its corresponding KV head group.
- For request lengths `Lq` and `Lkv`, query row `i` can attend to key `j` if `0 ≤ j < Lkv` and `j < i + 1 + Lkv - Lq`. A logit is the Q–K inner product scaled by `sm_scale`. Output is the softmax-weighted sum of V. LSE is the base-two logarithm of the sum of exponentiated logits. The frozen checker defines the empty-span and fully masked cases.

## 2. Decision DAG + phase order

| Phase | Decisions | Closing gate |
|---|---|---|
| M0 — Seeded dispatch and resource topology | D0.1 → D0.2 | `M0-gate` |

D0.1 records the delivered KEEP. D0.2 appends the architecture certificate to the retained tree.

## 3. Decision details

### M0 — Seeded dispatch and resource topology

#### D0.1 Keep the short-route epilogue on live rows [VERIFY: correctness]

- **Action** — Restrict reciprocal normalization and both destination writes to the live MMA rows of the delivered single-request short specialization.
- **Purpose** — Reduce the epilogue's exposure to padded-row state on the highest scoring incomplete B200 seed's failing route.
- **Trigger condition** — Use the retained short specialization identified in Worked Example. Select it by input properties and preserve the partial query-tile mask.
- **Cost** — [MEASURED, scoped SM100 compilation in Worked Example] The compact epilogue reduces drain liveness and retains the CTA's shared allocation. The compiled register allocation still determines the B200 residency bound.
- **Depends on** — Seed dispatch and frozen destination-passing contract.

#### D0.2 Certify the M0 resource topology of D0.1 [VERIFY: ncu-direct]

- **Action** — Record a source- and workload-matched topology certificate for the retained tree against the exact seed, beginning with the failing single-request short specialization and checking the additional dispatch routes in Worked Example.
- **Purpose** — Verify CTA ownership, accumulator precision, exchange paths and operand completion before freezing the topology. A local pass narrows the investigation to the remaining official B200 execution gap.
- **Trigger condition** — D0.1 has a full local correctness KEEP and the official failures identify the routes in Worked Example. Replay the frozen card's UUIDs, saved offsets, seed, scale, dtypes, strides and aligned allocations. Record the reached stage for each exact-source replay.
- **Cost** — [ESTIMATE] Scoped synchronized replay, NCU and SM100 disassembly. The short route reserves CTA-local exchange scratch and keeps score and value accumulators in registers through their respective consumers. Streaming reserves shared tiles and TMEM concurrently. Check both limits and register residency at actual compiler allocation granularity.
- **Depends on** — ⇐ D0.1.

[SYNC: none] [GATHER: none] [PHASE: none] for the scoped routes. The exchange uses CTA-local synchronization or completion of the CTA's own MMA. The ragged boundary lookup selects a contiguous request span, with affine operand loads inside the span. Each CTA owns its output rows through drain.

**Intermediate consumption-path ledger** — [MEASURED, matched SM100 compiler IR and SASS in Worked Example]

| Intermediate and consumer | Accumulator ownership → consumer A ownership | Ruling and falsification |
|---|---|---|
| Short scores → BF16 weights → value MMA | Query/head row × score key → query/head row × value reduction key. The matching logical axes have different lane layouts. | [SOURCE: smem] The BF16 face uses shared publication and matrix reload. A missing publication/reload or an unexplained thread-ownership change falsifies the exchange. A proposed register alias requires evidence of a lane-preserving bijection. |
| Streaming prefix scores → prefix value MMA | FP32 score tile in TMEM → BF16 weights in the value MMA's A layout in TMEM. | Read back the current score tile after completion and publish converted weights to TMEM. A descriptor using different storage or a wait on a different tile falsifies the ruling. |
| Streaming boundary scores → boundary value MMA | FP32 boundary score tile in TMEM → BF16 masked weights in the value MMA's A layout in TMEM. | Use the boundary tile's own completion and weight publication. An early readback or live-slot overwrite falsifies the ruling. |
| Tiny SIMT | No MMA-to-MMA intermediate. | Each CTA reduces one query/head in FP32 using warp exchange. Any shared exchange or tensor instruction falsifies this route's ruling. |

**Shared-memory inventory** — [MEASURED, matched SM100 SASS and IR in Worked Example]. Inventory rows identify their consuming path. Falsify a row if the named consumer reads another storage path or a buffer is reused before its last consumer.

| Storage and consumer | Write atom | Read atom and lifetime |
|---|---|---|
| Short Q/K layout exchange feeding score MMA | Vector `STS.128` | Matrix `LDSM` into operand registers. Release after the last operand reload. |
| Short V tile feeding value MMA | Vector `STS.128` | Transposing matrix `LDSM` into operand registers. Retain through the value operand reload. |
| Short BF16 weight exchange feeding value MMA | Matrix `STSM` | Matrix `LDSM` after CTA publication. Retire after operand reload. |
| Short row partials and output-layout exchange | Scalar `STS` for row partials and matrix `STSM` for packed output | Scalar `LDS` and warp shuffles finish FP32 reductions. Vector `LDS.128` drains the output layout. Reuse each region after its consumer. |
| Streaming Q and K/V stages feeding score and value MMAs | Vector `STS.128` | Score MMA reads Q/K via shared descriptors. Value MMA's B descriptor reads V. Keep Q across the request tile and release each K/V stage after its own consumer completes. |
| Streaming MMA completion and CTA-local layout scratch | Barrier initialization/completion and scalar or matrix shared stores | Completion waits precede TMEM readback or stage reuse. Scalar or matrix shared reloads serve CTA-local reduction and layout consumers. |

**Issue order and live-set budget** — [MEASURED, matched SM100 SASS and compiler IR in Worked Example]

| Segment | Issue order and wait target | Live state and retirement |
|---|---|---|
| Short supply and score | Stage the current tile with V supply ahead of the weight consumer. Issue the warp-level score MMA chain. Its FP32 result feeds the current tile's row reductions via instruction dependencies. The publication barriers are CTA-local, with no prior-tile wait or prologue lookahead. | Q/K operand registers live through their last score issue. V staging, masks and addresses may coexist with the FP32 score accumulator. |
| Short reduction and value issue | Reduce the current score rows in FP32, publish BF16 weights, reload weights and V, then issue the current value chain. | Retire FP32 score fragments at their last reduction or conversion. Keep the BF16 weight face and required row statistics through their consumers. Retire V registers after the last value issue. |
| Short drain | Normalize the current value result and drain both destinations under the live-row mask. | The FP32 value result survives through normalization. Converted BF16 output and remaining row statistics survive through their own stores. Padding rows have no destination ownership. |
| Streaming prefix and boundary | Stage the current tile, wait for its score completion before TMEM readback, publish BF16 weights and rescale resident output, then wait for this tile's value MMA before advancing or reusing its stage. The prologue primes the current tile. Finish the prefix before boundary reuse. | Shared Q and FP32 TMEM output persist across both loops. Current K/V, score readback or packed weights, and FP32 row state coexist as required. Temporary output readback is live through rescale only. Retire packed weights after the value completion. |

- **Budget and yield** — Use the scope-specific conservative GPR caps in Worked Example. If the live set exceeds its cap, shorten address and predicate lifetimes, then release conversion scratch at last use. Persistent excess or local spill falsifies the budget. Leave stage count as a starting setting and report the observed waits in the certificate.
- **Build self-check** — Attach an independent scoped probe verdict and the launch, resource and instruction evidence. Verify both destinations after synchronization. For a failed replay, record the first compile, launch, synchronization, memory-check or numerical failure for that source and workload. Mark unavailable SM100 runtime NCU evidence as pending and retain the GB300 diagnostic and SM100 static results with separate labels.

#### M0-gate — Closing checklist

1. **Whole-machine smoke certificate** — The gate tree holds a passing smoke probe that lowers and synchronizes every real card dispatch specialization, including the scoped cases in Worked Example.
2. **Correctness [VERIFY: correctness]** — The full frozen card passes both destinations. Scoped replays on the gate tree pass both destinations and the certificate records the archived-source replay outcomes. Treat official coverage as established by the exact source's official result.
3. **Architecture [VERIFY: ncu-direct]** — Match per-call `kernel_count`, `block_size_dims`, `grid_size_dims`, `smem_static` and `smem_dynamic` to the matched GB300 reference rows in Worked Example at the starting configuration. Verify the source-matched SM100 export precision and resource envelope with the scoped probe. An incorrect dispatch, invalid tail ownership or resource overflow blocks closure.
4. **Mechanism-verification line [VERIFY: ncu-direct]** — Require `spill_ld_sectors == 0` and `spill_st_sectors == 0` per scoped kernel to match the seed [MEASURED, matched GB300 NCU in Worked Example]. For the primary short scope, total shared load-plus-store wavefronts per launch must be at most 1.5× the matched seed [ESTIMATE, backstop for extra exchange traffic]. Require the scoped probe verdict for the BF16-weight exchange and drain topology. Use SM100 disassembly as supporting evidence. A gate miss requires attribution even when correctness passes.

Record PASS with its [MEASURED] source. DEFERRED requires measured same-envelope reachability, measured nonresponse within the phase and a named receiving gate with a falsification clause. Resolve each deferral at the final gate as PASS or INFEASIBLE. N/A removes structurally inapplicable rows. Correctness and structural completion are binary.

## 4. Known dead ends

- [MEASURED, official receipts in Worked Example] The incomplete submissions reported runtime errors without an actionable error detail. The local replay establishes dispatch and launch behavior on GB300. The cause of the official errors remains open.

## 5. Global correctness / performance gate

- Apply the frozen checker independently to both destinations with the tolerances in Worked Example. Preserve the complete workload set, input generation, integrity checks and timing protocol.
- Compare the full device geomean with §0 in the same CUPTI window. M0 closes on correctness and topology. Compare full-coverage official B200 SOL with the public leader for ranking.
- If shared bank conflicts rise in a matched replay, inspect layout and swizzle within the chosen exchange family. If wavefront volume rises with clean conflicts, inspect scalarization, repeated landing and redundant staging. Use local sectors and live ranges to attribute spills.

## 6. Rules

- Follow the DAG and file the closing gate as a separate row. During build, compile and probe each sub-step and smoke-test one new high-risk mechanism at a time.
- Record each measured delivery with its source. Revert clear regressions beyond noise. Declare any coupled package and shared resource account in its ledger. After the same bundle fails twice in a row, unbundle it and track any temporary form with the placeholder and restoration ledger.
- Label measurements [MEASURED] with source and scope and derived quantities [ESTIMATE] with their basis. Freeze the signature and resource topology at M0 closure.
- Read the frozen card, licensed starting sources and certified Triton KB material. Reject copied optimized implementation bodies, online code in the milestone or probes, and deliveries that modify protected card inputs, checks or timing.
- Submit an INFEASIBLE ruling through meta diagnosis with a metric-by-metric comparison. An applicable line met by the reference within the same resource envelope remains reachable.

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

- [MEASURED, frozen `eval/leaderboard/problem.json` and scoped replay] The card has 21 workloads, 32 Q heads, 8 KV heads and head dimension 128. Both destinations use a matched ratio of at least 0.99 with max absolute and relative tolerances of 0.01 and the workload's nonfinite rules. Use the saved offsets, card seed 200 and measured allocation alignment of 256 bytes. The Q/output, K/V, LSE and offset strides are (4096, 128, 1), (1024, 128, 1), (32, 1) and (1), respectively.
- [MEASURED, official B200 receipts and `prior/B200_CAMPAIGN.json`] The architecture seed `prior/submission.py` matches submission 107655, SHA-256 `f973ea978cc8228785aff56aab95a97b29151d66462a854ecec7907b623d688d`, which reported 0.852834 SOL and timed 20/21. The latest completed submission 107808 reported 0.770464 SOL and timed 18/21. Its archived source has SHA-256 `9f3b7c742cbf1d0486cebebaac42684f053eb33be70ee3edaba20dccfb1eb5d6`. The retained D0.1 checkpoint `7b85e3825f3cb65033fe9b2ea6e5729c7bba1a9a`, source SHA-256 `76bc90291698ec405fcdf17c011ac8b6a0ee03fe5e3f4e157c03a4c8a934d633`, passed the full local card [MEASURED, job 1795841374] and was submitted as 107940, pending at patch time. The public B200 leader is 0.95986 SOL and the inputs show no full campaign score.
- [MEASURED, frozen workload card and official B200 receipts] Prioritize the single-request short failure. Use the other failures to exercise the tiny SIMT, long streaming and multi-request short paths.

| Workload | UUID | Requests / Q tokens / KV tokens | Scale | Official runtime error |
|---|---|---:|---:|---:|
| `wl2` | `bad384fa-037d-474f-9a09-0e9f1bb8f43e` | 1 / 35 / 35 | 0.0883883461356163 | 107655 |
| `wl12` | `b8f94163-51d0-4a6f-8af1-6721221cfd67` | 1 / 7 / 7 | 0.08838834764831843 | 107808 |
| `wl19` | `7a08a0f6-7dd4-4de9-bb5b-847c51969faa` | 10 / 12571 / 12571 | 0.08838834764831843 | 107808 |
| `wl20` | `dc8c1d18-3976-48c0-bdf1-f9bcb999cdd4` | 5 / 92 / 92 | 0.08838834764831843 | 107808 |

- [MEASURED, source dispatch and SM100 specialization metadata] The `wl2` match has 16 MMA rows, 64 padded keys, two query tokens per CTA, four Q heads per KV head, eight live MMA rows per full tile and four writable rows at the one-token query tail. The full 128-channel V tile stays within its CTA. The compact epilogue applies to single-request 64-key specializations with half the MMA rows live. `wl12` uses one warp for each query/head. `wl19` uses 16 query tokens per CTA, 128-key prefix and 64-key boundary tiles. `wl20` uses four query tokens per CTA and a 128-key padded short tile with ragged ownership. Each scoped specialization starts at one stage.

| Scope / tree [MEASURED, GB300 NCU and SM100 build] | Route | Launches per call / block / grid | GB300 static / dynamic shared bytes per CTA | SM100 TMEM columns per CTA |
|---|---|---|---:|---:|
| `wl2` seed and retained | `_short` | 1 / 64×1×1 / 18×8×1 | 0 / 20,480 | 0 |
| `wl12` seed, retained and 107808 archive | `_simt_short` | 1 / 32×1×1 / 7×32×1 | 0 / 0 | 0 |
| `wl19` seed, retained and 107808 archive | `_ragged` | 1 / 128×1×1 / 6360×1×1 | 0 / 81,928 | 256 |
| `wl20` seed, retained and 107808 archive | `_short` | 1 / 128×1×1 / 26×8×1 | 0 / 36,864 | 0 |

- [MEASURED, matched GB300 NCU] At `wl2`, shared load/store wavefronts are 76,896/51,552 on the seed and 76,910/49,248 on the retained tree. Local load/store sectors are zero on the measured routes. The observed short tensor-active readings are 4.80% and 3.68% respectively. The warp-level synchronous short chains have no separately pipelined MMA completion window. Treat these tensor readings as diagnostic.
- [MEASURED, SM100a disassembly and Triton IR] At `wl2`, both trees use BF16 `HMMA.16816.F32.BF16` for score and value with 32 static sites in each chain. The BF16 weight face uses `STSM.16.MT88.4` and `LDSM.16.MT88.4` with CTA publication between them. The scoped `wl20` specialization likewise uses BF16 HMMA and FP32 accumulators. `wl19` uses BF16 `UTCHMMA` with shared Q/K/V descriptors and TMEM scores, weights and output as specified in the ledger. `wl12` uses FP32 SIMT math and warp shuffles. Packed INT4, native INT4 and NVFP4 are absent from the scoped paths.

| SM100 static live GPR peaks per thread [MEASURED, `nvdisasm -plr`] | Staging | Score chain | Reduction and publication | Value chain | Drain |
|---|---:|---:|---:|---:|---:|
| `wl2` seed | 112 | 97 | 54 | 80 | 49 |
| `wl2` retained | 113 | 103 | 55 | 83 | 37 |
| `wl19` seed and retained, max across prefix and boundary | 175 | 111 | 189 | 94 | 97 |
| `wl20` seed and retained | 148 | 108 | 71 | 81 | 43 |

- [MEASURED, `nvdisasm -plr`] The `wl12` SIMT control peaks at 47 live GPRs/thread. [ESTIMATE, conservative cap from retained static live GPR totals] Use the retained segment peaks and the SIMT peak as upper bounds in 32-bit words per thread for non-accumulator state. The observed peaks also count active accumulator registers.
- [MEASURED, scoped SM100 cubin resources] The retained `wl2` allocation is 122 GPRs/thread with 20,480 bytes Triton dynamic shared and a 1,024-byte cubin shared report. The seed controls allocate 52, 196 and 154 GPRs/thread for `wl12`, `wl19` and `wl20`; the measured cubins use zero stack and local storage. [ESTIMATE, B200 limits and compiled allocations] The retained short path fits the 48 KiB default shared tier and at most eight CTAs/SM from registers before a stricter limit. The long path uses the 227 KiB opt-in tier. Two long CTAs use 512 TMEM columns and at most 165,904 reported shared bytes and 50,176 registers before rounding. Check rounded allocations against 228 KiB shared, 65,536 registers and 512 TMEM columns per SM, plus the applicable thread, warp and CTA limits. Apply the 180,000,000,000-byte HBM limit and local 148-SM scheduling cap in `prior/HARDWARE.md`.
- [MEASURED, local replay artifacts in `/tmp/rsi-017-m0-044317.dhJR4wk2/`] The seed and retained tree passed both destinations on each listed case on GB300. The exact 107808 archive passed its three failed scopes locally and matched the seed launch geometry and shared allocations. Each replay passed 20 destination checks. GB300 NCU captures the runtime footprint. SM100a SASS comes from cross-compilation of the same workload specializations. The three controls have identical seed and retained SM100 disassembly. On-device SM100 NCU was unavailable on this host.
