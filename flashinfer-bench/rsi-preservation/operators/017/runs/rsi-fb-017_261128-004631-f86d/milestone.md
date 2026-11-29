# Ragged causal grouped-query attention milestone

## 0. Problem statement and target

target_ms: 0.0001624965
target_window: device

- The frozen workload group and eager correctness definition are in `eval/leaderboard/problem.json`. The card runner uses the full-group geometric mean of per-call CUPTI kernel spans.
- [MEASURED, `arch_baseline.json`] The official B200 SOL-ExecBench timing reference, T_b, is 0.09606493986770405 ms in this device window. [ESTIMATE, current governor policy] The configured threshold is the `target_ms` above. The source-matched architecture reference in Worked Example supplies the topology comparisons.
- Use the B200 envelope in `prior/HARDWARE.md` for both targets. GB300 gives local diagnostic execution. SM100 cross-compilation checks exported specializations. Use official B200 results for ranking and promotion.

## 1. Problem contract (Math Spec)

- The destination-passing interface `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` writes token-major BF16 attention output and FP32 base-two log-sum-exp. Q, K and V are token-major BF16. INT32 offset arrays delimit the request spans.
- For request lengths `Lq` and `Lkv`, query row `i` attends to keys in the request satisfying `0 ≤ j < Lkv` and `j < i + 1 + Lkv - Lq`. Each query head uses its corresponding KV head group. The logits are the Q–K inner products scaled by `sm_scale`.
- Each output is the softmax-weighted sum of V. LSE is the base-two logarithm of the sum of exponentiated logits. The card defines empty-span and fully masked behavior.

## 2. Decision DAG + phase order

| Phase | Decisions | Closing gate |
|---|---|---|
| M0 — Seeded dispatch and resource topology | D0.1 → D0.2 | `M0-gate` |
| M1 — Official coverage for the short V-panel route | D1.1 (after M0) | `M1-gate` |

D0.1 records the existing KEEP checkpoint. D0.2 delivers the missing topology certificate for that checkpoint.

## 3. Decision details

### M0 — Seeded dispatch and resource topology

#### D0.1 Deliver query packing with disjoint value panels [VERIFY: correctness]

- **Action** — Assign each CTA a query tile, KV head group and value-channel panel on the eligible short single-request path, with exclusive ownership of each output panel and one designated LSE writer per query/head.
- **Purpose** — Bound the value tile's shared-memory and register footprint while keeping a single fused destination-passing launch and preserving causal tail coverage.
- **Trigger condition** — Use the delivered panel specialization for the short single-request width class in Worked Example. Dispatch by request count and padded key extent. Apply query and key bounds to partial tiles.
- **Cost** — [MEASURED, matched launch and compiler evidence in Worked Example] Panel CTAs repeat the score and row-statistic work. Each holds a narrower V tile and output accumulator. BF16 operands feed FP32-accumulating MMA and row reductions remain FP32.
- **Depends on** — Seed destination-passing interface and frozen workload card.

#### D0.2 Certify D0.1 against source-matched launch and instruction evidence [VERIFY: ncu-direct]

- **Action** — Deliver a workload-scoped topology certificate for the retained tree against the exact architecture seed, beginning with the affected panel route and including exact-card replay on the source of the two corroborating runtime errors in Worked Example.
- **Purpose** — Verify panel ownership and the actual shared-memory exchange against the matched seed. Distinguish the panel route from the short and streaming controls, and record the stage reached by each replay.
- **Trigger condition** — D0.1 has a full local correctness KEEP and the official coverage gap lacks a route-matched topology ruling. Use the frozen card's exact UUID, axes, tensor strides and dtypes, stored offsets, scale, input seed and allocator alignment. Use a synchronized launch and the same probe settings on each source.
- **Cost** — [ESTIMATE] Scoped replay, profiling and a notes-only certificate. [MEASURED, Worked Example] The panel route trades repeated score work for less shared scratch and a narrower value fragment. The long control consumes shared and tensor memory concurrently and requires a B200 residency check.
- **Depends on** — ⇐ D0.1.

[SYNC: none] [GATHER: none] [PHASE: none] within the measured scope. Warps cooperate within each CTA, with CTA-local completion barriers on the streaming route. Ragged offsets select a request span before the operand loops. Tile addresses are affine within that span.

| Route | Ownership and persistent state |
|---|---|
| Direct | The singleton assigns per-head copy and LSE to separate CTA groups in one launch. Tiny SIMT assigns a query/head result to a CTA and reduces in FP32 with warp exchange. |
| Short tensor | Each CTA owns a query tile and one KV head group. A panel CTA additionally owns a disjoint slice of output channels. No CTA hands data to another CTA. A designated panel publishes FP32 LSE. |
| Ragged streaming | One CTA owns a query tile and KV head group, with Q and online row statistics resident across a fully visible prefix and a masked boundary. The FP32 output accumulator persists in TMEM. |

**Intermediate consumption-path ledger** — [MEASURED, matched compiled IR and SASS in Worked Example] The direct routes have no MMA-to-MMA intermediate. The fused routes have no cross-kernel temporary ABI.

| Produced intermediate → consumer | Accumulator ownership → consumer A ownership | Ruling and falsification |
|---|---|---|
| Short scores → BF16 weights → value MMA | Query rows × score keys → query rows × value reduction keys. The packed fragment changes lane ownership at the consumer A layout. | [SOURCE: smem] The compiled path publishes and reloads the converted face in CTA shared scratch. A missing store, consumer matrix reload or publication order falsifies this exchange. A register alias would require a proven lane-preserving map. |
| Streaming prefix and boundary scores → BF16 weights → corresponding value MMA | Query rows × score keys in FP32 TMEM → query rows × reduction keys in the BF16 TMEM operand layout. | The compiler reads completed scores from TMEM, reduces and converts them, then publishes BF16 weights to TMEM for the value MMA. Reading an old slot or changing the operand storage falsifies the ruling. |

| CTA shared storage and endorsed consumer | Write atom | Read atom and lifetime |
|---|---|---|
| [SOURCE: smem] Short Q and K score-operand layout exchange | Vector shared stores | Matrix reloads feed score MMA. Q and K exchange storage is available after the last operand read. |
| [SOURCE: smem] Short V panel or full-width operand | Vector shared stores | Transposing matrix reload feeds value MMA. The panel survives until this read. |
| [SOURCE: smem] Short BF16 weights | Matrix stores | Matrix reload before value issue, after CTA publication. The full-width control retains its compact-row exchange. |
| [SOURCE: smem] Short row partial and output layout scratch | Scalar shared stores for cross-warp row partials and matrix stores for output layout | Scalar shared loads and warp shuffles complete the row reduction. Vector shared reads drain the output exchange after BF16 conversion. Scratch is reusable after its consumer. |
| [SOURCE: smem] Streaming Q and current K/V stages, scored by the prefix or boundary MMA | Vector shared stores in the measured long case | Shared descriptors supply MMA operands. Q stays resident, and K/V slots retire at the consuming MMA's completion. |
| [SOURCE: smem] Streaming completion and layout scratch | CTA-local barrier publication and matrix or scalar exchange stores | Completion waits protect the matching stages. Layout consumers read through the corresponding matrix or scalar exchange. |

**Issue sequence and segmented live-set budget** — [MEASURED, matched compiler IR, SASS and live GPR readings in Worked Example]

| Segment | Issue and completion relation | Allowed live state |
|---|---|---|
| Short staging and score | Stage Q/K and issue the current score chain. Operand loads, including the needed V fragment, may overlap score-side work. | Q/K operands through their last issue, V supply, mask/address state and FP32 score accumulator. |
| Short row reduction and publication | Complete the current score chain before consuming it in FP32 reductions. Publish BF16 weights before matrix reload and value issue in the same tile. There is no prior-tile wait or prologue lookahead in the short path. | Score fragment, reduction scratch, V supply and row statistics. Retire each score fragment on its last reduction or conversion, keeping only its BF16 weights and required row statistics afterward. |
| Short value and drain | Issue value MMA after the published weights and V are ready. Normalize and drain the output panel. Only the designated panel writes LSE. | Value fragments through their last issue, FP32 output through normalization and row scalars through the final stores. |
| Streaming prefix and boundary | On the measured long route, wait for the current score before TMEM readback. Publish current weights and rescale the resident output before the current value update. Wait for that value update before advancing or reusing its slots. Finish the prefix before boundary storage reuse and finish the boundary before drain. The measured single-stage route primes only the current tile. | Resident Q, one current K/V stage, current score or BF16 weights, FP32 row state and resident TMEM output. During rescale, output readback may temporarily coexist with row and score-derived state. Retire converted weights at the last value use. |

- **Over-budget handling** — Use the measured segment totals as conservative non-accumulator working-set caps. First tighten address and predicate lifetimes, then release conversion temporaries at their last use. Persistent excess or nonzero local spill traffic falsifies the budget. Check compiler register allocation and per-SM residency separately.
- **Build self-check** — Record the source hash, UUID, first failed or completed stage, launch footprint and SM100 compile metadata for each scoped run. Attach an independent probe verdict covering synchronized launch and exact-card comparison of both destinations. Include the SASS and liveness transcription as report evidence. If a launch fails, capture the first actionable compile, launch, synchronization or memory-check error with a separate scoped diagnostic. A successful GB300 replay leaves the cause of an official B200 error open.

#### M0-gate — Closing checklist

1. **Whole-machine smoke certificate** — The gate tree has a passing smoke probe that lowers and synchronizes every real card dispatch specialization. Include the three exact scopes in Worked Example.
2. **Correctness [VERIFY: correctness]** — The unscoped frozen card passes all workloads and both destinations. The scoped probe also passes both destinations for each exact replay on the gate tree, and records the archived source outcomes.
3. **Architecture [VERIFY: ncu-direct]** — Check the per-call kernel count, block dimensions, full grid dimensions and static/dynamic shared allocation against the matched table in Worked Example. The panel route adds a value-panel axis and reduces shared allocation. The controls retain the seed footprint. Confirm B200 bounds with source-matched SM100 compile metadata.
4. **Mechanism-verification line [VERIFY: ncu-derived]** — At the matched panel scope, total shared LD + ST wavefronts per launch are at most 0.70× seed [ESTIMATE, margin around the ratio derived from the matched counts]. Local LD/ST sectors match the zero-sector seed on all scoped routes [MEASURED, matched GB300 NCU]. A footprint or exchange miss blocks closure even with correct outputs. Investigate conflict and volume separately using §5.

Record PASS with its measured source. DEFERRED requires a reachable matched reference, measured lack of response within this phase, and a named receiving gate with a falsification clause. At the final structural gate, resolve any deferral as PASS or INFEASIBLE. Use N/A for structurally inapplicable lines only. Correctness and structural completion are binary.

### M1 — Official coverage for the short V-panel route

#### D1.1 Stage the BF16 value panel after score reduction

- **Action** — Complete the tile's FP32 score max and sum reductions before loading and staging its BF16 V panel for the value MMA within D0.1's existing panel topology.
- **Purpose** — [ESTIMATE] Shorten the V operand's live range and test whether removing its overlap with score reduction recovers official coverage for the panel tail.
- **Trigger condition** — After M0 closes, apply this variant only to the short single-request panel cohort in Worked Example. The exact-card replay of the strongest incomplete official B200 trial's failing workload passed locally, and the matched SM100 specialization is available for comparison. Select by the panel route's input properties. Preserve the causal and tail masks, the designated LSE writer, and the BF16 operand and FP32 reduction contract.
- **Cost** — [ESTIMATE] Less latency overlap for V, with a shorter V live range. Keep the fused launch, existing shared exchange and panel geometry. Use the default shared-memory tier and check the compiled resources and rounded per-SM residency against the B200 envelope in §0. [EXPR: A=tl.load | B=tl.inline_asm_elementwise | C=-]
- **Depends on** — ⇐ D0.1, D0.2.

- **Build self-check** — Compare the source-matched SM100 panel specializations using a scoped probe. Trace the V pointer to its global load and shared store sites, and record their instruction offsets relative to completion of the FP32 max and sum and the first value MMA. For rung A, print the API symbol and actual compiled issue order in a [MEASURED] probe result. If the footprint misses, use rung B only with a certified Triton KB mechanism or a recorded PROBE PASS, and record its [MEASURED] result. A toolchain-limit ruling requires measured misses at both rungs. Attach the SASS excerpts to the probe report.

#### M1-gate — Closing checklist

1. **Correctness [VERIFY: correctness]** — On GB300, synchronize the exact failing workload replay and compare both destinations. Pass the full frozen card and verify the exported SM100 panel specialization's launch and resource metadata. Hand off the locally qualified source and its hash to the coordinator for official B200 evaluation.
2. **Mechanism-verification line (probe verdict)** — Require a source-matched PROBE PASS. The retained SM100 reference issues V-panel loads before score reduction completes. Require zero V-panel global loads or shared staging stores before the final score reduction completes [ESTIMATE, late-staging hypothesis against the reference in Worked Example]. Confirm that V is staged and consumed by the value MMA on the active panel path. Any early V issue falsifies delivery.
3. **Official coverage [VERIFY: correctness]** — Require 21/21 workloads timed [ESTIMATE, full frozen card coverage] on the exact candidate source, including the workload identified in Worked Example. Record its submission ID, per-workload results and SOL [MEASURED, official B200 receipt]. The reference timed 20/21 [MEASURED, submission 107655]. A missing receipt or incomplete coverage leaves the gate open. Report the full CUPTI device geomean against §0 and compare full-coverage official SOL with the public leader for ranking.

Apply the PASS, DEFERRED, INFEASIBLE and N/A ruling above. Both mechanism verification and official coverage are binary closing requirements.

## 4. Known dead ends

- [MEASURED, official results in Worked Example] The highest-scoring incomplete seed and the full-score-tile trial reported runtime errors with empty details. Exact-card local replay leaves B200 runtime causality open. The recent causal-width selection trial in `prior/B200_CAMPAIGN.json` also has incomplete official coverage.

## 5. Global correctness / performance gate

- Apply the frozen checker independently to both destinations with the effective tolerances in Worked Example. Preserve the full workload set, input generation, integrity checks and timing protocol.
- Compare the unscoped CUPTI device geomean with the same-window reference and threshold in §0. Use full-coverage official B200 SOL against the public leader for ranking. Local launch and NCU readings are diagnostic.
- If shared bank conflicts rise in a matched scope, inspect the layout or swizzle within the selected exchange family. If shared wavefront volume rises with clean conflicts, inspect scalarization, repeated landing and redundant staging. Use local sectors and the live-set record to attribute spill.

## 6. Rules

- Deliver declared decisions in DAG order with a separate closing gate row. In build, compile and probe each sub-step. Smoke-test each newly mounted high-risk runtime mechanism before mounting the next.
- Record one measured reading per measured delivery. Revert clear regressions beyond noise. For a declared companion group, settle performance at the closing gate and record the shared budgets and combined decision IDs. If the same bundle fails twice in a row, unbundle it. Record any temporary conservative form with the placeholder tag and restore it under the ledger rules before gate closure.
- Label measurements [MEASURED] with their source and scope, and derived values [ESTIMATE] with their basis. At M0 closure, freeze the signature and resource topology. A later declared lever carries its own resource and measurement account.
- Use the frozen card under `eval/`, licensed starting code under `prior/`, and certified Triton KB entries. Oracle implementation bodies and code found online are forbidden sources for milestone, KB or probe code. Reject any delivery that copies a kernel body into the milestone or changes a protected card file.
- Argue INFEASIBLE with a metric-by-metric reference comparison through meta diagnosis. A reference meeting the same line within the same resource envelope rules out that argument.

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
end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can
be estimated as positive) that regresses is a red flag of a dubious implementation → refine it
within this step before freezing, rather than letting it through and freezing.
**Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
implementation" cannot be told apart from "the concept is useless at this shape", so no forced
judgment — just A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid /
binary throughout, with no relaxed version and no deferral.

## Worked Example

- [MEASURED, `eval/leaderboard/problem.json` and scoped card correctness] The group has 21 workloads, 32 Q heads, 8 KV heads and head dimension 128. Both destinations require 0.99 matched ratio at `max_atol = 0.01` and `max_rtol = 0.01`, with the card's nonfinite rules. The independently scoped replays passed all 10 rounds per source and case. The retained D0.1 checkpoint `eb6916cee822f96c1c6c5e78cb01141225af82b7` (source SHA-256 `9f3b7c742cbf1d0486cebebaac42684f053eb33be70ee3edaba20dccfb1eb5d6`) also passed full-group local correctness [MEASURED, job 1795828302].
- [MEASURED, `prior/B200_CAMPAIGN.json` and official receipts] The architecture seed in `prior/submission.py` matches submission 107655, SHA-256 `f973ea978cc8228785aff56aab95a97b29151d66462a854ecec7907b623d688d`, which reported 0.852834 SOL and timed 20/21. The archived exact source of 107787 has SHA-256 `c249083d25a146f32b744eec3edda7b65f5be13b007e1da5e4372dc3b2d384e7`, reported 0.808608 SOL and timed 19/21. The latest supplied result, 107808, reported 0.770464 SOL and timed 18/21, with errors on `wl12`, `wl19` and `wl20`. The public leader is 0.95986 SOL and there is no confirmed full campaign result in these inputs.
- [MEASURED, exact-card GB300 replay] Q/output stride is (4096, 128, 1), K/V stride is (1024, 128, 1), LSE stride is (32, 1), and INT32 offsets have unit stride. Observed CUDA allocations are 256-byte aligned. Use the card's saved Q/KV offsets and SOL seed 200. The short scopes have identical Q/KV offsets of [0, token count]. The long scope uses the original stored sequence boundaries.

| Scope | UUID | Requests / Q tokens / KV tokens | Scale | Official runtime error |
|---|---|---:|---:|---|
| `wl2` | `bad384fa-037d-474f-9a09-0e9f1bb8f43e` | 1 / 35 / 35 | 0.0883883461356163 | 107655 |
| `wl4` | `6f3e1bfe-2209-4921-9be4-beed5c9744cb` | 25 / 13557 / 13557 | 0.0883883461356163 | 107787 |
| `wl11` | `568a6016-6234-4700-ae5e-061593e16640` | 1 / 18 / 18 | 0.08838834764831843 | 107787 |

- [MEASURED, source-matched replay and SM100 compiler metadata] The panel predicate is one request on the short route with 33–64 KV tokens. The 64-key tile has 16 MMA rows and four Q heads per KV head. The seed assigns two query tokens and all 128 value channels per CTA. D0.1 assigns four query tokens and 64 value channels per panel, with two panels and panel zero writing LSE. Both launch two warps and start at one stage. Test the three-token query tail using the original 35-token card. The 32-key control packs two query tokens and uses one full-width panel. Submission 107787 used the full 16-row FP32 reduction on this control. The long control packs 16 query tokens and uses full/diagonal key widths of 128/64 with four warps and a single starting stage.

| Scope / source [MEASURED, GB300 NCU and SM100 compile] | Launches / block / grid per call | Static / dynamic shared bytes per CTA | TMEM columns per CTA |
|---|---|---:|---:|
| `wl2` seed | 1 / 64 × 1 × 1 / 18 × 8 × 1 | 0 / 20,480 | 0 |
| `wl2` D0.1 | 1 / 64 × 1 × 1 / 9 × 8 × 2 | 0 / 12,288 | 0 |
| `wl4` seed, 107787 and D0.1 | 1 / 128 × 1 × 1 / 6,960 × 1 × 1 | 0 / 81,928 | 256 |
| `wl11` seed, 107787 and D0.1 | 1 / 64 × 1 × 1 / 9 × 8 × 1 | 0 / 12,288 | 0 |

- [MEASURED, matched GB300 NCU] For `wl2`, shared LD/ST wavefronts per launch are 76,896/51,552 on the seed and 45,276/38,304 on D0.1. Shared LD/ST bank conflicts are 23,040/2,304 and 60/0, respectively. The resulting wavefront ratio is 0.651 [ESTIMATE, ratio from one matched reading]. On `wl11`, seed and D0.1 have 22,320/15,408 shared LD/ST wavefronts, versus 16,848/15,120 on 107787. On `wl4`, the seed, 107787 and D0.1 retain the same launch and compiler resource footprint. Scoped local LD/ST sectors are zero on the seed, the relevant archived controls, and D0.1. These probes use physical GB300 GPU 2 with `FK_TARGET_SMS=148` and NCU clock control disabled.
- [MEASURED, source-matched SM103 and SM100 compile/disassembly] The short `wl2` score/value chains use `HMMA.16816.F32.BF16` with 32/32 static sites on the seed and 32/16 on D0.1. The `wl11` specializations retain 16/16 sites with distinct weight/reduction schedules. The `wl4` prefix/boundary uses `UTCHMMA` with shared score operand descriptors, FP32 TMEM score readback and BF16 TMEM weight publication. These are static code-object observations paired with runtime launch readings. Both tensor routes take BF16 operands. Packed INT4, native INT4, and NVFP4 are absent from the measured paths.

| SM103 GPR peak per thread [MEASURED, matched live-range disassembly] | Staging | Score issue / wait | Row reduction and publication | Value issue / wait | Output drain |
|---|---:|---:|---:|---:|---:|
| `wl2` seed | 112 | 97 | 54 | 80 | 49 |
| `wl2` D0.1 | 90 | 89 | 53 | 60 | 39 |
| `wl11` D0.1 | 64 | 62 | 49 | 64 | 54 |
| `wl4` D0.1, max across prefix and boundary | 166 | 91 | 172 | 74 | 98 |

- [MEASURED, SM100 cubin resources] D0.1 uses 96, 176, and 72 allocated registers per thread at `wl2`, `wl4`, and `wl11`, respectively, with zero stack and local memory. Register counts and GPR liveness are observations. [ESTIMATE, `prior/HARDWARE.md` and compiled allocations] The affected panel path can support up to 10 CTAs per SM from its register allocation before any stricter limit. The long control opts in above 48 KiB. Two long CTAs use 512 TMEM columns and 163,856 shared bytes before rounding, plus up to 45,056 registers at 128 threads per CTA. Check the rounded allocations against 227 KiB shared per CTA, 228 KiB shared and 65,536 registers per SM, 255 registers per thread, 512 TMEM columns per SM, and the applicable thread, warp and CTA limits. Enforce the 180,000,000,000-byte HBM budget and the local 148-SM cap for per-SM sizing.
- [MEASURED, local replay record] The raw scoped outcomes, NCU CSVs and compiler/disassembly evidence are in `/tmp/rsi-topology.9Vjhe0dO/` on the profiling host. Use the card's scoped `sol_correctness` for numerical replay and its profiler window for one-call footprint checks. Compare the exact archived source only where it addresses the reported failures. SM100 export checks compile the captured specialization and its actual signature and alignment attributes. Official B200 execution of the retained source remains required for a coverage ruling.

### D1.1 coverage scope

- [MEASURED, retained panel dispatch and official B200 receipt] Use the short single-request panel route with 33–64 KV tokens. The exact replay is `wl2` (UUID `bad384fa-037d-474f-9a09-0e9f1bb8f43e`), the 35-token case missed by submission 107655 at 0.852834 SOL and 20/21 timed. Use its stored offsets, strides, dtypes, scale and alignment as recorded above, including the three-token query tail across both V panels. Submission 107808's reported errors on `wl12`, `wl19` and `wl20` motivate checking the full card for regressions across dispatch regimes.
- [MEASURED, `retained-wl2/sm100.ptx` and `retained-wl2/sm100.sass` from the replay record above] The retained D0.1 panel specialization issues V global loads before FP32 score reduction. [ESTIMATE] The candidate moves those loads and the corresponding shared staging after FP32 score max and sum while retaining the 64-key tile, four query tokens per CTA, 64 value channels per panel, two warps and one stage.
