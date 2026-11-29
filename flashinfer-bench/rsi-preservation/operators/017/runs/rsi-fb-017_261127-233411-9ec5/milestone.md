# Ragged causal grouped-query attention milestone

## 0. Problem statement and target

target_ms: 0.0001624965
target_window: device

- The frozen workload group is in `eval/leaderboard/problem.json`. The card's eager definition judges both destinations. The unscoped runner reports the full-group geometric mean of the CUPTI kernel span.
- [MEASURED, `arch_baseline.json`] The official B200 timing reference is SOL-ExecBench T_b, 0.09606493986770405 ms in that device window. [ESTIMATE, task configuration] The configured threshold is the `target_ms` above. The **Fixed-width Short architecture reference** in Worked Example supplies launch and instruction evidence for M0.
- Target NVIDIA B200 SM100. Use local GB300 SM103 for diagnostic execution and SM100 compile-only artifacts for export checks. Apply the B200 envelope in `prior/HARDWARE.md` to both targets, with per-SM sizing capped by `FK_TARGET_SMS`.

## 1. Problem contract (Math Spec)

- The destination-passing interface `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` writes token-major BF16 attention output and FP32 base-two log-sum-exp. Q, K and V are token-major BF16. The INT32 offset arrays delimit the corresponding request spans.
- With request lengths `Lq` and `Lkv`, query position `i` attends to keys `j` in that request satisfying `0 ≤ j < Lkv` and `j < i + 1 + Lkv - Lq`. Each query head uses the corresponding contiguous KV head group. The logits are Q–K inner products times `sm_scale`.
- Write the softmax-weighted V sum and the base-two log of the sum of the natural exponentials of the logits. Use the card definition and checker for empty and fully masked rows.

## 2. Decision DAG + phase order

| Phase | Decisions | Closing gate |
|---|---|---|
| M0 — seeded dispatch and topology | D0.1 → D0.2 | `M0-gate` |

D0.1 is the delivered KEEP checkpoint. D0.2 is its additive topology certification on that tree.

## 3. Decision details

### M0 — Seeded dispatch and topology

#### D0.1 Deliver causal-width selection within the packed short route [VERIFY: correctness]

- **Action** — Retain the delivered packed short route, which selects the smallest supported key width covering a CTA's causal window and keeps the FP32 softmax reduction in the score tile's layout.
- **Purpose** — Reduce padded score and value work within a single destination-passing launch.
- **Trigger condition** — Apply the delivered width selection when the short single-request dispatch and width class in Worked Example hold. Preserve the request and row masks and the card's dispatch elsewhere.
- **Cost** — [MEASURED, matched replay and compiler records in Worked Example] The width branch shares one launch geometry and a CTA allocation sized for the widest path. Each CTA owns the output tile within one KV head group and uses warp-level BF16 MMA with FP32 accumulation.
- **Depends on** — Seed entry point and frozen workload definitions.

[SYNC: none] [GATHER: none] [PHASE: none] apply to the short route. All participating warps cooperate within the CTA. Q/K/V addresses are affine within the chosen request and the CTA branch is uniform.

#### D0.2 Certify the D0.1 topology against Fixed-width Short [VERIFY: ncu-direct]

- **Action** — Record matched card launch readings and compiled instruction evidence for the retained D0.1 tree against the named architecture reference, beginning with the reported runtime-error case and its same-dispatch peers in Worked Example.
- **Purpose** — Bind the packed short route to measured ownership, storage, operand exchange, and issue order before M0 closes. The default group profile covers a different dispatch.
- **Trigger condition** — D0.1 has a full local correctness KEEP and its short-route topology lacks a workload-matched ruling. Match each case by UUID and use its original shapes, strides, dtypes, offsets, scale, input seed and alignment class. Match device and profiler settings for both sides.
- **Cost** — [ESTIMATE] Scoped replays, disassembly, and a notes-only certificate. Use measured liveness and compiled allocations in Worked Example to check B200 residency and spill. The branch saves executed work while keeping the worst-path allocation live at launch.
- **Depends on** — ⇐ D0.1.

[SYNC: none] [GATHER: none] [PHASE: none] apply to the certification scope. The packed short CTA uses cooperative CTA-local exchanges. The streaming route also has CTA-local completion waits for its asynchronous supply and consumer MMA, with affine operand addresses within each request and a single consumer phase.

| Route | Ownership and state |
|---|---|
| Singleton | The CTA grid assigns the per-head value copy and independent score reduction to separate CTA groups in the same launch. The only visible value becomes the output. The score reduction uses FP32 and writes base-two LSE. |
| Tiny SIMT | A CTA computes one query/head result. Register fragments and warp exchange carry the masked score and value reductions in FP32. |
| Packed short | A CTA owns a query tile and a KV head group. A CTA-local BF16 weight exchange connects the two FP32-accumulating warp MMA products. Each CTA publishes its own BF16 output and FP32 LSE. |
| Packed streaming | A CTA owns a query tile and a KV head group. Q and FP32 row statistics persist across the fully visible prefix and masked boundary. FP32 output accumulation persists in TMEM. Q/K/V supply, score readback and weight publication are CTA-local. |

**Intermediate consumption-path ledger** — [MEASURED, matched SASS and compiler IR in Worked Example] The direct routes have no MMA-to-MMA operand. The fused routes have no inter-kernel temporary tensor ABI.

| Produced intermediate → consumer | Accumulator ownership → consumer A ownership | Ruling and falsification |
|---|---|---|
| Short scores → softmax weights → value MMA | Query rows × score key columns → query rows × reduction keys. The fragment redistribution changes lane ownership after BF16 conversion. | [SOURCE: smem] The compiled weight path uses matrix stores and matrix reloads. A register-only claim requires a verified lane-preserving mapping. A missing producer store, consumer reload or CTA ordering edge fails the certified exchange. |
| Streaming scores → softmax weights → value MMA | Query rows × score key columns → query rows × reduction keys in the value operand's TMEM layout. | The compiled path reads FP32 scores from TMEM and publishes converted BF16 weights to TMEM for the value MMA. A consumer reading the prior tile's slot or bypassing conversion fails the contract. |

| CTA work or exchange | Access atoms and lifetime [MEASURED, compiled evidence in Worked Example] |
|---|---|
| Short Q/K/V | [SOURCE: smem] Global load and vector shared store followed by matrix load for score operands. K's matrix reload is part of its lowering-time layout conversion. V uses vector shared stores and transposing matrix reload for value MMA. Q and K retire after their final score use. V persists through value operand reads. |
| Short weights | [SOURCE: smem] BF16 pack followed by shared matrix store and non-transposing matrix load in the width-selected path. Keep the published face live through its final value-operand reload. |
| Short row statistics and output | [SOURCE: smem] Warp shuffle and scalar shared stores/loads exchange row partials. Matrix shared stores and vector shared reloads repack output before the final global stores. Reuse exchange storage after its consumer finishes. |
| Streaming operands and completion state | [SOURCE: smem] Vector shared stores populate resident Q and the single-stage K/V operands. The pipelined K/V supply also uses asynchronous global-to-shared copy. Shared-descriptor MMA consumes those operands. Reuse a slot after its consumer completes. Completion tokens live through their corresponding waits. |
| Streaming scores, weights and output | Score MMA and TMEM readback feed row reductions and BF16 TMEM weight publication. Value MMA reads those weights and updates the FP32 TMEM output, which is read for rescaling and final drain. |

| Segment | Issue order and live state [MEASURED, compiled evidence in Worked Example] |
|---|---|
| Short staging and score | Stage Q before width selection. Each branch stages its own K/V and feeds score MMA through matrix reloads. Live state comprises bounded operand fragments, address and mask state, and issued score accumulators. |
| Short reduction and weight exchange | Finish the score chain before weight publication. Row max, exponential, sum, and LSE state are FP32. The last reduction or BF16 conversion retires each score-derived fragment. Live state comprises the reducing score tile, weight packs, row statistics, and reduction scratch. CTA-local synchronization orders the shared exchange before the value operand reload. |
| Short value and drain | Read the published weights and V, then issue value MMA. Keep output accumulators, denominator and output-store state until normalization and BF16 output conversion retire them. Leave the branch with only output and row-statistic state live in the common drain. |
| Streaming supply and score | In the pipelined regime issue current K, then current V and score MMA before next K supply. The score-completion wait covers the current score before readback. Current score and supply can run ahead of the previous value wait. In the single-stage regime supply current operands and complete their score before readback. Live state includes Q, row state, current K/V staging and completion state, with lookahead addresses and slots in the pipelined regime. |
| Streaming value and drain | Publish current BF16 weights after score reduction and rescale the resident FP32 output. In the pipelined regime the previous value completion precedes overwriting its weight slot. In the single-stage regime each value update finishes before advancing. Drain the prefix before reusing staging for the boundary and complete the final value before output drain and storage release. |

Treat the branch-specific liveness readings as conservative bounds on non-accumulator state, with the score and output accumulators accounted for in the segments where they coexist. On an excess, shorten address and predicate lifetimes, then retire each conversion temporary at its last use. Persistent excess or spill traffic falsifies the resource budget. A changed topology can be proposed as an [ESTIMATE] candidate and requires its own measured reopen price.

**Build self-check** — Attach an independent workload-scoped probe verdict from the retained tree. Record the source digest, UUID, launch and storage footprint, SM100 compile metadata, and the measured and expected mechanism readings. Transcribe branch widths, exchange atoms, ordering and live sets from the compiled evidence in the probe report. Treat an unsupported or unmatched reading as open and a contradictory predicate as a failed contract for that case.

#### M0-gate — Closing checklist

1. **Whole-machine smoke certificate** — Attach a passing launch certificate on the gate tree for every real dispatch specialization in Worked Example. Include the exact reported runtime-error UUID and each of its affected peers.
2. **Correctness** [VERIFY: correctness] — Both destinations pass the original unscoped full-group checker and integrity checks.
3. **Architecture conformance** [VERIFY: ncu-direct] — Match each affected UUID's kernel count, block/grid geometry and static/dynamic shared bytes from the Fixed-width Short replay in Worked Example. Require the measured zero local load/store sectors in the matched scope, the measured SM100 TMEM footprint and allocations within the B200 bounds. Attach the D0.2 scoped probe verdict, including the launch and footprint audit for the other dispatch specializations.
4. **Mechanism-verification line** [VERIFY: ncu-direct] — For each affected UUID require positive tensor activity, zero shared bank conflicts [MEASURED, D0.1 scoped replay] and shared LSU read plus write wavefronts per launch at or below [ESTIMATE] 0.60× that UUID's Fixed-width Short reading. The bound allows lowering variation and catches fixed-width exchange work surviving the width selection. Attach the SM103 and SM100 compiled branch and operand audit as report evidence. If workload-scoped NCU is unavailable in the evaluation path, use an independent matched replay probe verdict with the same predicates.

File `M0-gate` as a separate row with the full-group device reading. A miss in the topology or mechanism lines blocks closure even when the timed reading passes.

| State | Ruling |
|---|---|
| PASS | Record the passing evidence for each applicable line. |
| N/A | Apply only when evidence establishes structural inapplicability. |
| DEFERRED | For an eligible performance line, record measured reference reachability in the same envelope, measured local nonresponse with its mechanism explanation, and the receiving gate and its falsification test. |
| INFEASIBLE | Record measured attempts and a metric-by-metric reference comparison for the meta diagnosis. Resolve every deferred line as PASS or INFEASIBLE by the last structural gate. |

## 4. Known dead ends

- [MEASURED, official submission in Worked Example] The fixed-width seed returned an empty-detail runtime error for the named workload. The seed's successful local launch leaves the cause of the official error open. Official grading of the retained candidate supplies the B200 coverage ruling.

## 5. Global correctness / performance gate

- Apply the frozen checker independently to both destinations with the effective tolerances in Worked Example. Preserve its inputs, full workload coverage, integrity checks and timing protocol.
- Compare the unscoped CUPTI device geomean with §0's matching-window timing baseline and configured threshold. Official B200 comparisons use full-group SOL. The local architecture profile supplies conformance evidence.
- If bank conflicts rise versus the matched scope, inspect layout or swizzle in the existing exchange family. If wavefront volume rises with clean conflicts, check scalarized exchange, repeated landing and redundant staging. Compare local sectors and the phase liveness record before interpreting register counts.

## 6. Rules

- Deliver declared decisions in DAG order with separate closing gate rows. During build, compile and probe each sub-step. Smoke-test each newly mounted high-risk runtime mechanism before mounting the next. Record one reading per measured delivery and the shared budgets and combined decision IDs for any bundle.
- If the same bundle fails twice in a row, unbundle it. Record any temporary conservative form with the placeholder tag and restore it under the ledger rules before gate closure.
- Record hardware readings as [MEASURED] with source and workload, and derived values as [ESTIMATE] with their basis. Freeze the signature and resource topology at M0 closure. A later declared lever carries its own resource and measurement account.
- Use the frozen card under `eval/`, licensed files under `prior/`, and certified Triton KB entries for source material. Evidence paths in Worked Example supply measurements. Oracle implementation paths and code found online are forbidden as sources for the milestone, KB, and probes. Reject delivery that copies a kernel body into the milestone or changes protected card files.
- A reference meeting a line within the same resource envelope rules out INFEASIBLE. Correctness and structural completion stay rigid.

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

- [MEASURED, card and job 1795822823] The group contains 21 workloads with 32 Q heads, 8 KV heads, and head dimension 128. Both destinations require matched ratio 0.99 at `max_atol = 0.01` and `max_rtol = 0.01`, with the card's matching nonfinite rules. The retained D0.1 tree passed all 21 local workloads. [MEASURED, job 1795822597] The seed passed the separate shape-matched GB300 memory-sanitizer probe. The exact-card scoped replay below additionally preserves the original workload data generation.
- [MEASURED, `prior/B200_CAMPAIGN.json` and live receipt] The **Fixed-width Short architecture reference** is the local seed in `prior/submission.py` matching official B200 submission 107655, SHA-256 `f973ea978cc8228785aff56aab95a97b29151d66462a854ecec7907b623d688d`. It reported 0.852834 SOL, timed 20 of 21 workloads and returned `RUNTIME_ERROR` for `wl2`. The retained candidate is checkpoint `3968d4597e9de28fcccebb4414d5019f5bf8393a`, SHA-256 `22d1fb2433bf4d8ed78d77fb4e94ddd9fc0c435e89abfa5e8f4c3fbe7c6734a8`, submitted as 107743 and pending in the supplied result. Submission 107720 separately tests singleton head packing. The public B200 leader is 0.95986 SOL and the campaign has no confirmed full result in the supplied data.
- [MEASURED, card inputs and compiled launch] The affected dispatch has one request, at most 128 Q tokens and 33–64 KV tokens. The card cohort below has (batch, Q, KV) = (1, 35, 35) with both INT32 offset arrays spanning 0 to 35. Q, K and V are token-major BF16, with Q strides (4096, 128, 1) and K/V strides (1024, 128, 1). Use the allocator-backed card inputs and original scale 0.0883883461356163. Each CTA packs 2 query tokens and 4 Q heads per KV group into 16 MMA rows. Both sources launch 2 warps with a starting stage count of 1. The seed runs a fixed 64-key tile and compacts the live score rows. The retained candidate selects 16, 32 or 64 keys to cover the largest causal bound in its query tile and uses direct FP32 score-tile reductions. [ESTIMATE, card shape and width predicates] The 144 CTAs divide into 64 / 64 / 16 across the three widths. Both products use BF16 inputs with FP32 accumulation. The SM100/SM103 short SASS uses the `HMMA.16816.F32.BF16` instruction family.
- [MEASURED, matched GB300 NCU replays] Each UUID below used eight calls of the frozen `eval/ncu_run.py` window with its own `FK_LB_WORKLOAD_SCOPE`, the same SOL seed, physical GB300 GPU 3, clocks at 1500/3996 MHz, `--clock-control none` and `FK_TARGET_SMS=148`. Both sides measured one `_short` launch per call, block (64, 1, 1), grid (18, 8, 1), static/dynamic shared bytes 0/20,480 and local LD/ST sectors 0/0. Raw CSVs and checked compiler artifacts are under `/tmp/rsi-fb017-233411-matched.5jVJxc/` on the profile host. Use `checked-sm100.log` and `checked-sm100/` for the source-matched SM100 builds.

| Scope | Workload UUID | Reference → D0.1 shared LD/ST wavefronts per launch | Reference → D0.1 shared LD/ST bank conflicts | Reference → D0.1 tensor active % |
|---|---|---|---|---|
| `wl2` | `bad384fa-037d-474f-9a09-0e9f1bb8f43e` | 76,896/51,552 → 31,392/28,064 | 23,040/2,304 → 0/0 | 1.986 → 0.856 |
| `wl8` | `32f5e961-dd46-4ac3-bb3d-bbc2e30053db` | 76,896/51,552 → 31,392/28,064 | 23,040/2,304 → 0/0 | 1.975 → 0.898 |
| `wl9` | `daa2d149-ff35-4038-8195-eb293f8566cd` | 76,896/51,552 → 31,392/28,064 | 23,040/2,304 → 0/0 | 2.034 → 0.896 |
| `wl14` | `da9042ea-dc64-44aa-ba6d-1a90b834f6d8` | 76,896/51,552 → 31,392/28,064 | 23,040/2,304 → 0/0 | 1.990 → 0.904 |
| `wl15` | `58701318-6136-4577-afb1-7a3b9418bd79` | 76,896/51,552 → 31,392/28,064 | 23,040/2,304 → 0/0 | 2.135 → 0.918 |

- [MEASURED, matched SM103 disassembly and SM100 compile-only disassembly] The seed has one score/value MMA pair of chains for 64 keys and a compacted weight layout. The candidate has mutually exclusive 16-, 32- and 64-key paths, each issuing both products with 8/8, 16/16 and 32/32 static score/value HMMA sites respectively, followed by the common drain. The counts describe compiled per-path sites. The measured NCU footprint above describes the executed workload. Both targets report 0 TMEM columns, and the checked SM100 cubins report 118/120 allocated registers per thread for reference/D0.1 with zero stack and local bytes. These register counts are observations.

| SM103 path [MEASURED, matched `nvdisasm` live-range output] | Staging GPRs | Score issue GPRs | Reduction/exchange GPRs | Value issue GPRs | Branch exit GPRs |
|---|---:|---:|---:|---:|---:|
| Reference 64-key | 112 | 97 | 54 | 80 | 49 |
| D0.1 16-key | 59 | 59 | 36 | 53 | 47 |
| D0.1 32-key | 87 | 74 | 55 | 71 | 47 |
| D0.1 64-key | 115 | 103 | 65 | 98 | 48 |

- [MEASURED, same SM103 disassembly] The candidate's common drain peaks at 55 live GPR words per thread. [ESTIMATE] Each measured segment total bounds that segment's non-accumulator subset conservatively. The candidate uses 59,456 total shared wavefronts per launch, about 46.3% of the measured 128,448 reference wavefronts. The measured tensor activity falls with the shorter paths, so the mechanism check requires an active tensor path and the measured exchange reduction.

- [MEASURED, matched GB300 launch replays and SM100 compile-only metadata] The reference and D0.1 matched launch geometry for the first listed scope of every row below. The table also records the source-matched SM100 allocations. Singleton selects batch/Q/KV of 1/1/1 and tiny SIMT selects one request with Q ≤ 35 and 0 < KV ≤ 8 after singleton. Short tensor selects Q ≤ 128 and 0 < KV ≤ 128 after the direct paths. Its 32-key specialization uses 2 query tokens per CTA. Its 128-key specializations use 4 query tokens per CTA. Streaming uses 64 packed rows with 16 query tokens per CTA. Mean KV below 256 starts at 2 stages with 64/32 prefix/boundary key widths. At or above 256 it starts at 1 stage with widths 128/64.

| Scope or same-specialization peers | Route | CTA threads / grid | Dynamic shared bytes per CTA | TMEM columns per CTA |
|---|---|---|---:|---:|
| `wl1/wl7/wl13` | Singleton | 32 / 32 × 2 | 0 | 0 |
| `wl0/wl6/wl12` | Tiny SIMT | 32 / 7 × 32 | 0 | 0 |
| `wl10/wl11` | Fixed short, 32-key | 64 / 9 × 8 | 12,288 | 0 |
| `wl17/wl18` | Fixed short, 128-key | 128 / 18 × 8 | 36,864 | 0 |
| `wl3` | Batched fixed short | 128 / 21 × 8 | 36,864 | 0 |
| `wl20` | Batched fixed short | 128 / 26 × 8 | 36,864 | 0 |
| `wl16` | Pipelined streaming | 128 / 600 | 81,952 | 256 |
| `wl4` | Single-stage streaming | 128 / 6,960 | 81,928 | 256 |
| `wl5` | Single-stage streaming | 128 / 6,688 | 81,928 | 256 |
| `wl19` | Single-stage streaming | 128 / 6,360 | 81,928 | 256 |

- [MEASURED, `prior/HARDWARE.md`] Enforce B200 shared-memory ceilings of 48 KiB default or 227 KiB opt-in per CTA and 228 KiB per SM, 65,536 registers per SM and 255 per thread, and up to 64 warps, 2,048 threads and 32 CTAs per SM, with 1,024 threads per CTA. Enforce 512 TMEM columns per SM at the required allocation granularity. [ESTIMATE, compiled resources] Registers limit the affected short path to at most eight CTAs per SM under the observed allocation. Streaming opts in to shared memory and its TMEM footprint allows at most two CTAs per SM, using at most 163,904 shared bytes before allocation rounding and 256 threads. Check the strictest rounded limit with compiled metadata. The grids are tile-derived and use no persistent per-SM scratch. Use the local override of 148 SMs, clamped to the queried count, and the 180,000,000,000-byte total B200 HBM budget for harness and native allocations together.
