# rsi-fb-017 milestone

## 0. Problem statement and target

- Operator — ragged causal grouped-query attention prefill. The destination-passing entry point writes the attention output and base-two log-sum-exp. The frozen workload group is in `eval/leaderboard/problem.json`. See Worked Example for the dispatch cohort.
- Correctness reference — the definition's eager reference in `eval/leaderboard/problem.json`, checked by the card through `gpu_entry.sh` and `eval/leaderboard.py`.
- Timing reference — [MEASURED] B200 SOL-ExecBench scoring baseline `T_b` = 0.09606493986770405 ms device geomean, using the CUPTI kernel-span basis in `arch_baseline.json`. The timing reference covers the full frozen group. The baseline supplies no NCU signature or job ID.
- Target — `task/task.toml` supplies the configured RSI device-time threshold. The official B200 score objective is the campaign leader on the full frozen group. See §5 for both comparisons.
- Hardware — NVIDIA B200 SM100 is the target. GB300 SM103 is the local compile, launch, and correctness platform. Enforce the B200 shared-memory, register, CTA, TMEM, HBM, and scheduling limits in `prior/HARDWARE.md` on both. Check compiled resource metadata where available. For any per-SM sizing, use the queried SM count with `FK_TARGET_SMS` as a cap when provided.

target_ms: 0.0001624965
target_window: device

## 1. Problem contract (Math Spec)

- `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` writes into the provided output tensors. Q, K, V, and output use token-major, head, feature axes with BF16 values. The two INT32 offset arrays delimit each sequence. LSE has query-token and query-head axes and uses FP32. Scale is the supplied FP32 scalar.
- Let `Lq` and `Lkv` be the sequence lengths from the corresponding offsets. For query position `i` and head `h`, use KV head `floor(h / (Hq/Hkv))` and keys in the same sequence where `0 ≤ j < Lkv` and `j < i + 1 + Lkv - Lq`.
- Each valid logit is the Q–K dot product multiplied by `sm_scale`. Write the softmax-weighted sum of the corresponding V rows and the natural log-sum-exp of those logits divided by `ln(2)`. The supplied reference defines empty-sequence and fully masked-row behavior.

## 2. Decision DAG + phase order

| Phase | Decision | Gate |
|---|---|---|
| M0 — launch coverage on the seeded architecture | D0.1 → D0.2 | `M0-gate` |

The seed supplies the existing direct, short tensor, and ragged routes. D0.1 selects the route for the affected dispatch cohort, and D0.2 certifies its resource topology before M0 closes.

## 3. Decision details

### M0 — launch coverage on the seeded architecture

#### D0.1 Route the affected short single-sequence cohort through the existing tensor path

- **Action** — Deliver a separate candidate from the current seed that dispatches the single-sequence, equal-length short shape in Worked Example through the existing smallest `_short` tensor configuration.
- **Purpose** — Test whether changing the launch route recovers the missing official B200 timing while retaining the card's input and output contracts.
- **Trigger condition** — The official seed reports a runtime error for a frozen workload on `_simt_short`. Match the cohort by batch and tensor dimensions. Use the exact card workloads for validation.
- **Cost** — [ESTIMATE] Padded tensor work and BF16 MMA operand conversion can affect latency and numerics. Packing heads and query tokens reduces the launch grid and may leave SMs idle. Reuse the seed tile and its starting launch parameters in Worked Example, with no added kernel launch, global scratch, or inter-kernel intermediate. Verify that the selected specialization fits the B200 resource envelope and passes the unchanged checker.
- **Depends on** — The checked-in `kernel.py` seed and the frozen workload definitions. No predecessor decision.

[VERIFY: correctness] [SYNC: none] [GATHER: none] [PHASE: none] apply to the changed single-sequence route. It uses affine Q/K/V addressing without loading sequence offsets on the selected branch and introduces no cross-role handoff or staggered consumer phase.

| Inherited contract item | Single-sequence tensor route |
|---|---|
| Data flow and precision | A CTA owns packed query rows and writes their output and LSE. It uses BF16 MMA operands with FP32 accumulation and row statistics. |
| Intermediate consumption path | Query-row by key-column scores feed row softmax, then converted weights with query-row by key-column orientation feed the value product. This dispatch change inherits the seed's compiler-managed intra-CTA exchange, issue order, and register live ranges. The timing reference supplies no physical operand or shared-buffer footprint to transcribe. |
| Launch and resources | The existing short specialization supplies the tile, warp roles, and starting stage count. Check the emitted launch and compiled resource metadata on the candidate. |

Package D0.1 in its own commit. Keep submission 107469's reciprocal change separate. Reuse the frozen card's input generation for the failing case and both peers and run its checker on the exact variants. Hand the correctness-tested tree to the coordinator for official evaluation and record the source SHA, submission ID, and workload statuses. A completed official evaluation of that source with any missing timing or failed status falsifies the coverage hypothesis for this candidate. The correct launch of a local case does not establish the cause of the official error.

#### D0.2 Certify the selected tensor route's resource topology

- **Action** — Certify the selected `_short` specialization against the operand, exchange, and schedule contracts below on the D0.1 delivery.
- **Purpose** — Establish what the compiler emits at each shared exchange and which fragments coexist across the two tensor products before freezing M0.
- **Trigger condition** — D0.1's affected cohort selects `_short` and its launch probe passes.
- **Cost** — [ESTIMATE] The exchange buffers add CTA-local synchronization and shared-memory traffic. Their storage is reused across phases as recorded in Worked Example. Check concurrent B200 residency and spills using the compiled artifact and the bounds in `prior/HARDWARE.md`. If a replay disproves a ruling, report the specific mismatch and mark any revision to D0.1's topology [ESTIMATE] pending a priced reopen.
- **Depends on** — ⇐ D0.1 and its selected launch specialization.

**Operand sources and shared exchanges** [MEASURED] from the launch-matched GB300 cubin and the offline SM100a cross-check in Worked Example. The CTA owns these exchanges. Each read and write family describes an observed lowering.

| Producer → consumer | Operand source or exchange lifetime | Shared write family | Shared read family |
|---|---|---|---|
| Q → score MMA A | [SOURCE: smem] Q is staged from its global-load layout and reloaded in reduction fragments. Its slot is released after the last Q read. | Vector `STS.128` | Non-transposing matrix `LDSM` |
| K → score MMA B | [SOURCE: smem] The K layout conversion stages K in shared memory and reloads the full set of B fragments before score issue. Those fragments live through their respective score beats. The slot passes to V after the last K read. | Vector `STS.128` | Non-transposing matrix `LDSM` |
| V → value MMA B | [SOURCE: smem] V occupies the released K slot through score and softmax, then reloads into B registers for the value MMA. | Vector `STS.128` | Transposing matrix `LDSM` |
| Score MMA → softmax → value MMA A | [SOURCE: smem] The producer's MMA accumulator owns query rows by key columns, with key columns split across warps. The value MMA needs the same query-row by key orientation, with key as the A reduction dimension available to each output-column warp. The logical axes agree. The emitted cross-warp layout conversion puts packed BF16 weights in the released Q slot and reloads A registers, ruling out a pure per-thread alias for this lowering. The ruling is falsified if the candidate's value A definition reaches its MMA without this shared exchange or changes the producer or consumer ownership. | Matrix `STSM` | Non-transposing matrix `LDSM` |
| Row reductions → row-statistic users | The released Q slot carries cross-warp FP32 row-max partials and broadcast, then denominator partials and broadcast. Each reduction uses the same scalar access families for the partial and broadcast handoffs. | Scalar `STS` | Scalar `LDS` |
| Value MMA → output writer | The released Q/weight slot exchanges converted BF16 output slices between MMA and coalesced store layouts. LSE stays in registers through lane shuffles and its global store. | Matrix `STSM` | Vector `LDS.128` |

**Issue order and live-set contract** [MEASURED] from the same artifacts. Segment caps in Worked Example bound 32-bit per-thread non-accumulator registers. Every shared wait serves the current CTA tile's just-written exchange or protects its reuse after the last reader. The one-tile route has no previous-tile wait, asynchronous MMA group, or prologue pre-warm. The issue order establishes the overlap windows.

| Segment | Issue order and work scheduled in the latency window | Fragments allowed to coexist |
|---|---|---|
| Operand staging | Stage Q and K. Issue V global loads across the K reload window. Complete the K reads before reusing that slot for V, and begin the Q fragment reads for the score chain. | Incoming Q/K/V vectors as their stores are pending, K registers as they are loaded, initial Q fragments, and addressing and mask temporaries. |
| Score issue | Interleave later Q matrix loads with score MMA beats. Issue scale and mask-address preparation before the final score beat. The data-dependent softmax begins after that beat. | Unconsumed K fragments, current and next Q fragments, the score accumulator, and scale, mask and addressing state. Keep V in shared memory. |
| Softmax and weight exchange | Scale and mask the scores, reduce maxima, exponentiate, and reduce denominators. Pack BF16 weights during the denominator reduction, then exchange them through shared memory before the value reads. | Score-derived FP32 weights through their last reduction and pack use, BF16 packs during conversion, row maxima and denominators, and reduction/address temporaries. The last pack and reduction use ends the FP32 weight live range. |
| Value operand loads | Reload the weight A and V B fragments. Issue the first row reciprocal among the V reads before value MMA issue. | Packed weight A, incoming V B fragments, row maxima and denominators, reciprocal and addressing temporaries. |
| Value issue | Normalize and pack completed output slices, start LSE arithmetic, and issue the first output matrix store while later value MMA beats are still pending. | Weight A and remaining V B fragments, live FP32 output accumulators, packed BF16 output slices, row statistics, and reciprocal, LSE and addressing temporaries. Each output pack ends the corresponding FP32 slice's live range. |
| Output drain | Complete the last output normalization and LSE arithmetic, finish the shared output exchange, and write the masked outputs. | Remaining output accumulators until packed, BF16 packs and reloaded store vectors, LSE scalars, and output addresses and masks. |

For the build self-check, run a launch-matched `PROBE_REQUEST` on the affected cohort and deliver the evidence under D0.2 in `notes/`. Trace the shared stores and reloads to their consumers, check the issue windows and segment budgets, and cross-check compilation for SM100a. Record the cubin identity and the per-segment live counts. An absent exchange, missing overlap window, or over-budget segment falsifies the corresponding contract. On excess live registers or spills, shorten address and mask temporary lifetimes, then release converted fragments at their existing exchange boundaries. If local spill traffic persists, report the failed segment for a priced revisit.

#### M0 Gate (`M0-gate`)

- [ ] Whole-machine smoke certificate — a passing probe shows every delivered route lowers and completes its launch at the actual shape it serves in the frozen group. Include the exact failing workload and its same-shape peers. Smoke certifies launch completion.
- [ ] Correctness — the unchanged card passes both outputs for the full frozen group, including separate checks for each workload in the affected cohort. Apply the existing integrity checks and each workload's effective tolerance.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — a passing launch-trace probe on the candidate shows one `_short` launch and zero `_simt_short` launches per affected workload. Capture the launch grid and specialization metadata against the source-derived expectations in Worked Example. A trace of the old route fails this line even if outputs match.
- [ ] Resource-topology conformance — attach D0.2's passing probe verdict for the candidate. [VERIFY: ncu-direct] Require `tensor_pct > 0` and zero local load and store sectors on the affected launch. The positive tensor activity distinguishes the selected tensor route from the previous direct route, and the spill check guards the live-set budget. Both profile anchors are in Worked Example.
- [ ] Official B200 coverage — before closing this gate, attach the completed official result for the same candidate source and verify that every workload timed, including the exact previously failing UUID. The denominator is the full workload count of the measured timing reference in Worked Example. A pending result leaves this line open.

Gate rulings

| State | Evidence and handling |
|---|---|
| PASS | Record each satisfied line once with its `[MEASURED, job …]` or official submission evidence. Close the gate after all applicable lines pass. |
| N/A | Remove a line only if runtime evidence establishes structural inapplicability. Correctness, dispatch conformance, and full official coverage apply here. |
| DEFERRED | An applicable advisory-derived performance line may move to a named later gate only with reference reachability within the same resource envelope, measured local insensitivity, and a named later lever with a falsification test. Correctness and structural completion are rigid. |
| INFEASIBLE | Document the measured attempts and metric-by-metric reference comparison. A stop requires the meta diagnosis and reachability proof in §6. |

## 4. Known dead ends

- [MEASURED, official submission 107442] The exact seed source returned a runtime error for one workload with an empty error detail. The same dispatch and shape timed for the other two workloads in the cohort. The failure mechanism is unresolved. See Worked Example.

## 5. Global correctness / performance gate

- Correctness — preserve the entry point, both outputs, and the card's original data, integrity checks, and timing. The frozen SOL checker applies its per-workload overrides to the defaults in `eval/leaderboard.py`. Worked Example records the effective threshold for the affected workloads.
- RSI timing — compare the full-group device-time geomean in the configured window with §0's threshold. [MEASURED] Use the corresponding device reference in `arch_baseline.json` for comparison. M0 has a coverage gate, with no absolute latency cutoff.
- Official score — [MEASURED] `prior/B200_CAMPAIGN.json` records a B200 leader of 0.95986 SOL. The campaign seeks at least that score with complete official coverage. The recorded seed has a partial score and the campaign has no full-coverage best. Official B200 evidence decides performance. Local GB300 runs supply compilation, launch, and correctness evidence.

## 6. Rules

- Delivery granularity — sub-decisions have build self-checks. A gate is a separate acceptance row, after the whole-machine smoke certificate. Build-phase commits receive NEUTRAL and a probe check until whole-machine correctness is available. After green, measure each delivered commit once or reuse the same tree's KEEP reading for its gate.
- Bundle discipline — a multi-decision commit joins its IDs with `+`, records shared budgets and knobs, and takes one verdict. Attribute a reverted bundle's evidence to the combination. Mount high-risk launch mechanisms individually with a smoke for each. If the same multi-decision bundle fails whole-machine twice, unbundle it before retrying.
- Evidence — use `[MEASURED]` for actual readings and include the job or official submission when available. Use `[ESTIMATE]` for predictions or derived bounds and state the basis. Keep the existing entry point and resource topology frozen after M0 closes.
- Anti-plagiarism — allowed paths include the card, the working seed `kernel.py`, the licensed files in `prior/`, and the repository hardware KB. Public documentation can inform mechanism descriptions. Oracle and optimized reference implementation paths are forbidden. Reuse source only under a permitting license, preserve attribution, and reject copied online code or oracle bodies in milestones, KB entries, and probes.
- Infeasibility — compare against the reference metric by metric. A metric the reference meets within the same resource envelope is insufficient evidence to stop. The driver stops only on a meta diagnosis of INFEASIBLE with a validated blocked reachability floor above the target margin.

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

- Frozen card — 32 query heads, 8 KV heads, and feature dimension 128, from `eval/leaderboard/problem.json`. [MEASURED] The B200 timing reference covers 21 workloads. D0.1 requires 21/21 official timings on the candidate.
- Affected dispatch cohort — one sequence with seven query and seven KV tokens, as specified by the three entries in the frozen group. Recreate each entry by its card identity.

| Card workload | UUID | Seed status [MEASURED, official submission 107442] |
|---|---|---|
| `wl6` | `fab48473-c925-43b8-90b8-3110ede3e6a7` | `RUNTIME_ERROR`, empty detail |
| `wl0` | `f7a038e9-6c18-4fd6-9b79-e349a4c79bd8` | Timed |
| `wl12` | `b8f94163-51d0-4a6f-8af1-6721221cfd67` | Timed |

- Launch parameters — [ESTIMATE, derived from `kernel.py`] The seed's `_simt_short` grid is `(7, 32)`. The existing `_short` configuration pads the key dimension to 16, uses 16 MMA rows, packs 4 heads per KV group and 4 query tokens per CTA, and starts with 2 warps and 1 stage. The expected grid is `(2, 8)` from two token tiles over eight KV groups. The 16 CTAs and 64 threads per CTA are within the B200 launch limits. Validate compiled shared memory, registers, and any TMEM against the B200 per-CTA and concurrent per-SM limits in `prior/HARDWARE.md`.
- D0.2 evidence — [MEASURED, job 1795807547] All three workloads launched the same specialization on GB300 with 8,192 bytes of dynamic shared memory, 51 allocated registers per thread, and zero TMEM. [MEASURED, job 1795811061] The affected `_short` launch showed `tensor_pct = 0.05%` and zero local load and store sectors. [MEASURED, job 1795806931] The old `_simt_short` route showed `tensor_pct = 0%`. These are local mechanism readings. Official B200 score and coverage still require the official result for this source.
- Exchange storage — [MEASURED, locked GB300 probe on `d8f9395`, Triton 3.6.0 and `nvdisasm`] The cohort shared one SM103a cubin (SHA-256 prefix `1ed08f52d6976`). The shared address and def-use traces show a 4,096-byte Q slot and a 4,096-byte K/V slot. K and V use that slot in sequence. The row reduction scratch, packed weights, and output exchange reuse the base of the Q slot in that order. The offline SM100a compilation reproduces the buffer lifetimes and access families. Both products lower to warp-level BF16 `HMMA` with FP32 accumulation.
- Segment evidence — [MEASURED, same cubin and offline SM100a cross-check] The six segments below have the same peak live per-thread GPR counts on both targets. [ESTIMATE] Use each measured total as a conservative cap on the non-accumulator subset, so the cap includes room for every non-accumulator word even at peaks with accumulators live. Predicate and uniform registers are outside this per-thread GPR count. The achieved compiler allocation is recorded separately above.

| Segment | GB300 SASS interval, start inclusive and end exclusive [MEASURED] | Peak live GPRs per thread [MEASURED] | Non-accumulator cap, 32-bit words per thread [ESTIMATE] |
|---|---|---:|---:|
| Operand staging | Entry to first score MMA, ending at `0x920` | 36 | 36 |
| Score issue | `0x920–0xad0` | 37 | 37 |
| Softmax and weight exchange | `0xad0–0x1220` | 25 | 25 |
| Value operand loads | `0x1220–0x1350` | 33 | 33 |
| Value issue | `0x1350–0x1900` | 46 | 46 |
| Output drain | `0x1900` to exit | 41 | 41 |

- Checker contract — from `SOL_TOLERANCE_DEFAULTS` in `eval/leaderboard.py` and the card's workload overrides, apply `max_atol = 0.01`, `max_rtol = 0.01`, and `required_matched_ratio = 0.99` to both outputs, with matching negative infinities allowed.
- Campaign evidence — [MEASURED, official submission 107442] The seed timed 20/21 workloads and reported partial SOL 0.848663. `prior/B200_CAMPAIGN.json` tracks the independent reciprocal trial, submission 107469, as pending at this snapshot.
