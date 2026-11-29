# Paged grouped-query decode milestone

## 0. Problem statement and target

- Scope | The complete SOL-ExecBench FlashInfer paged grouped-query decode card.
- Target device | NVIDIA B200 (SM100). GB300 (SM103) supplies local correctness and diagnostic evidence. Official B200 results determine coverage and ranking.
- Architecture reference | B200 SOL-ExecBench scoring baseline `T_b`, device-window geomean `0.16180530406483898 ms` [MEASURED, `arch_baseline.json`]. The reference provides timing only. Its kernel and NCU records are empty.
- Stop threshold | The task's configured device-time target [`task.toml` and run governor policy].

target_ms: 0.0008217786
target_window: device

## 1. Problem contract (Math Spec)

- Interface | Destination-passing `run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse)`. The card supplies BF16 query, key and value tensors, integer page offsets and IDs, and the score scale.
- For each row and query head, use its grouped KV head and the ordered pages in its row's offset interval. Each score is the scaled query/key dot product. Write the softmax-weighted value sum to BF16 `output` and the base-2 log-sum-exp of the scaled scores to FP32 `lse`. An empty row has zero output and negative-infinity LSE.

## 2. Decision DAG + phase order

| Phase | Decision | Completion |
| --- | --- | --- |
| M0 | D0.5, dispatch-scoped CTA-local segmented decode | Runtime smoke, full-card correctness and topology verification at M0 Gate |
| M1 | D1.2, large-batch SIMT split producer | SM100 cross-build, split-handoff probe and full-card correctness at M1 Gate. Official B200 coverage and SOL govern promotion. |

## 3. Decision details

### D0.5 CTA-local segmented decode

- **Action** — For the upper single-row direct regime, assign disjoint value slices of each KV head group to CTAs and combine the token segments within each CTA using BF16 MMA inputs and FP32 accumulation and softmax statistics. [VERIFY: correctness]
- **Purpose** — Avoid the unsegmented direct path's larger SM100 shared-memory footprint and tensor-memory allocation while retaining a direct launch with CTA-local state. Target the segmented workloads identified in the Worked Example and check the other dispatches for coverage regressions.
- **Trigger condition** — One query row whose token count exceeds the unsegmented grouped-direct cutoff and fits the segmented-direct bound. Use the card's actual page tables, strides, dtypes and alignment in the prioritized replays below.
- **Cost** — Value slices repeat the score and softmax-stat work. Each CTA owns its score and value accumulators, transient shared operand/layout exchanges and reduction workspace. Inspect SM100 compiler metadata, charge shared memory and allocated registers for every concurrently resident CTA, and apply the B200 limits in the Worked Example.
- **Depends on** — The destination-passing card contract in §1. D0.5 is the root of this milestone.

**Algorithm and resource topology**

- The segmented dispatch uses one kernel. Token segments share the query for their KV head group. Each CTA merges its segment numerators and denominators on a common maximum in FP32. One designated value slice writes LSE. Global split scratch and TMEM allocations are both zero for this dispatch. The tiny direct, unsegmented grouped-direct and split/merge dispatches are coverage controls. Their compiler readings apply only to their own specializations.
- [SYNC: none] [PHASE: none] Same-role warps cooperate within a CTA, including reduction and layout exchanges. There is no dedicated cross-role supply pipeline or consumer-warpgroup staggering.
- [GATHER: serial] Page IDs are loaded as a masked batch for the current CTA's token segments. K and V addresses depend on those IDs. Within the CTA, reuse the page addresses across both products and load V once the scores and segment statistics are available. This schedule has no previous-tile producer or pre-warm requirement.

| Intermediate or shared workspace | Producer → consumer and lifetime | SM100 write → read evidence |
| --- | --- | --- |
| Grouped Q, K and transposed V operand staging | CTA load layout → respective warp MMA operand registers. Q and K staging serves the score product. V staging serves the value product. | [SOURCE: smem] Vector `STS.128` → `LDSM.16.M88.4` for Q and K, and `LDSM.16.MT88.4` for V [MEASURED, SM100 cross-build of D0.5]. |
| Page-address redistribution and final reductions / store-layout exchange | CTA-local temporary storage scoped to the address, merge or epilogue segment that consumes it | [SOURCE: smem] Page redistribution uses scalar shared stores and vector loads. Merge reductions use scalar shared exchanges. Output layout conversion uses `STSM.16.MT88.4` → vector shared load [MEASURED, SM100 cross-build of D0.5]. |
| Score-derived BF16 probability tile | Score accumulator is token × query-head. Value MMA consumes token × query-head as operand B. Conversion retires the FP32 probability fragment once its sum has been formed and the BF16 fragment is packed. | BF16 packing and warp-lane exchange supply the value MMA's B registers without a shared probability buffer [MEASURED, SM100 cross-build of D0.5]. A shared store/load on that path falsifies this ruling. |

**Issue order and live set**

| Segment | Ordering and allowed live state |
| --- | --- |
| Score | Masked page IDs and Q/K fragments feed the score MMA. Score consumption waits for its current segment's BF16 operands and synchronous MMA result. Retire Q/K operands after their score uses. |
| Probability/value | Score-derived maxima and denominators, page addresses, packed BF16 probabilities and V fragments may coexist. V staging supplies the current segment. Retire each probability fragment after its value MMA use. |
| Merge/output | FP32 segment maxima, denominators and value partials feed the CTA-local merge. Retire partials after reduction. No producer stage or accumulator is carried into a later CTA or kernel. |

- Basis | [MEASURED, SM100 cross-build of D0.5] Compiled IR and instruction evidence establish those dependencies and register paths. The shared staging and reduction rows describe the compiler's exchanges, including reuse, rather than independent allocations to sum.
- Budget and falsification | Use the conservative non-accumulator working-set bound in the Worked Example. If spilling appears, check for stale FP32 score/probability fragments, then check whether address or layout temporaries outlive their consumer. A persistent spill, a shared probability round trip or an added global partial invalidates the topology predicate.
- Split control handoff | The split producer writes live FP32 numerator, maximum and denominator records to the host wrapper's uninitialized global scratch. The merge reads only records the producer writes, with same-stream launch order and common capped slot ownership. An empty row consumes no records. This ABI belongs to the split control and precedes the coverage check.

### M0 Gate

- [ ] **Whole-machine smoke prerequisite** [VERIFY: correctness] — Record a passing smoke probe that lowers and launches every entry in the delivery list at its real specialization. Cover direct variants plus both split producer regimes and their merge. Record the prioritized replay workloads separately from the full-card smoke.
- [ ] **Correctness and continuity** [VERIFY: correctness] — Pass the unmodified full-card checker for both outputs. On split controls, changing the input must reach both outputs through the written live records.
- [ ] **Architecture conformance and mechanism-verification line** [VERIFY: correctness] — A dispatch-scoped probe must confirm the segmented workload selects one direct kernel with CTA-local merge and zero global split scratch, and cross-build the same specialization for SM100. Check the BF16 and FP32 operand/accumulator contract, zero TMEM columns, shared memory at or below the B200 default CTA budget and zero compiled spills. Use the Worked Example to scope the checks. Runtime or compiler evidence from another dispatch cannot close this row.
- [ ] **Feed diagnostic** [VERIFY: ncu-direct] — Where collection is available, record `stall_long_sb` per dispatched kernel to diagnose the page-index dependency. The B200 reference supplies no NCU band. With NCU unavailable, use the scoped probe and correctness replays for acceptance, and leave the counter unreported.

**Rulings** — Record PASS as one line with measured evidence. Use N/A to remove a structurally inapplicable line. DEFERRED requires measured reference reachability and local nonresponse plus a named receiving decision and falsification test. Correctness and topology completion are binary and close here. INFEASIBLE requires the metric-by-metric comparison in §6. A mechanism miss must be resolved before closing the phase.

### D1.2 Large-batch SIMT split producer

- **Action** — Add an SM100-compatible SIMT producer for the existing large-batch split regime, with BF16 query, key and value inputs, FP32 products and reductions for scores and weighted values, and the existing FP32 partial-record ABI. [VERIFY: correctness]
- **Purpose** — [ESTIMATE] Test whether removing tensor-core lowering from this producer repairs official B200 launch coverage. Change only the producer selected by the large-batch predicate so the same-stream merge, scratch allocation and other dispatches serve as controls.
- **Trigger condition** — Apply the existing large-batch split predicate on general input properties. Prioritize the exact-input replays from the strongest incomplete seed and the latest completed trial in the Worked Example, preserving captured page tables, shapes, strides, dtypes and alignment. Reproduce cold and shifted-address launches with the card protocol.
- **Cost** — SIMT moves both products to the FP32 CUDA cores and can increase instruction count and repeated operand loads. Keep the current logical split ownership and capped scratch extent. Each live slot writes a numerator, base-2 maximum and denominator for each query head the merge reads. The terminal live slot covers any remaining tokens beyond the cap, and empty rows consume no records. Use the B200 launch envelope in the Worked Example and measure actual compiled resources. Price the throughput tradeoff with official B200 SOL once coverage is complete.
- **Depends on** — ⇐ D0.5 for the established split-control handoff and its scoped coverage checks. The candidate uses that ABI and the same merge.

### M1 Gate

- [ ] **Mechanism-verification line** [VERIFY: correctness] — Record a dispatch-scoped probe PASS that observes the SIMT producer followed by the existing merge on the exact replays. Cross-build the exported producer for SM100 and verify FP32 SIMT lowering for both products, zero TMEM allocation and a launch footprint within the Worked Example bounds. Use compiled IR and resource metadata as probe evidence. Isolate producer and merge launch checks in the probe. A scratch-poison replay must show that the producer overwrites every consumed record for a partial tile and a cap-terminal continuation, and that an empty row consumes no record.
- [ ] **Correctness** [VERIFY: correctness] — Pass the unmodified full-card checker for BF16 output and FP32 base-2 LSE. Include the targeted exact-input replays and the other dispatch controls from the Worked Example.
- [ ] **Official B200 coverage and performance** — Require every official workload to time before promotion. Rank full-coverage candidates by official B200 SOL against the leader in the Worked Example. Record any same-window official B200 device geomean against the scoring baseline in §0 when available. Use GB300 timings for diagnosis. A repeat target failure after the candidate's SIMT dispatch is verified falsifies producer replacement as a sufficient repair.

**Rulings** — Apply the M0 Gate's four-state rules. Resolve any mechanism miss before closing the phase and give every deferred line a final ruling under §6.

## 4. Known dead ends

- The official runtime-error records in the Worked Example establish coverage gaps. The cause of each official failure remains open.

## 5. Global correctness / performance gate

- The card owns the per-workload tolerances and integrity checks. Keep the full workload set and device timing protocol intact.
- The M0 closing gate checks correctness and the mechanisms above. The configured stop threshold in §0 uses the same device window as the scoring baseline. Official B200 SOL and full coverage determine candidate promotion.

## 6. Rules

- Keep the signature and the M0 resource topology frozen after closure. Deliver decisions with free commit granularity. Submit the gate on a separate row.
- Record one measurement per eligible commit and attach its source. Build-phase substeps use compile and probe self-checks. For a bundled commit, record the constituent decision IDs and shared budgets on its ledger row. Mount high-risk runtime mechanisms individually with a smoke after each. If the same bundle fails whole-machine twice, unbundle it before retrying.
- Mark measured results and estimates with their source and retain the relevant device, timing window and workload scope. Use the whole-card result to accept coverage.
- Read the card, in-workspace kernel and prior sources, the allowed hardware KB and public references. Use prior code only when the license permits it. Source copies from online material, oracle implementation bodies and access to sealed reference sources or keys are forbidden. Reject changes that copy prohibited code or alter the card's integrity checks.
- For an INFEASIBLE ruling, provide a metric-by-metric reference comparison and the evidence of the limiting resource. The driver stops through the meta diagnosis.

**Tightness rules for performance metric lines**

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

- Card dimensions [MEASURED, card definition] | 32 query heads, 4 KV heads, head dimension 128, page size 1, and 48 official workloads. Default SOL tolerances are `atol = rtol = 0.01` and matched ratio `≥ 0.99` [MEASURED, card harness configuration].
- Direct dispatch [MEASURED, tree `484959c`] | A single row with up to 4 tokens takes the tiny direct path. The unsegmented grouped path covers 5–64 tokens. D0.5 covers 65–128 tokens using four 32-token segments, four warps and a 64-wide value slice per CTA. The starting stage count is one. D0.5 grid is `(1, 4, 2)` with 128 threads per CTA [ESTIMATE, one CTA per KV group and value slice at 32 threads per warp].
- Compiler evidence [MEASURED, SM100 cross-build of tree `484959c`, Triton 3.6.0] | D0.5 lowers both products to `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` / `HMMA.16816.F32.BF16` with 32,768 bytes of dynamic shared memory, zero TMEM columns and zero compiled local memory. The otherwise unsegmented 128-token compiler control uses 53,256 dynamic bytes and 32 TMEM columns. The live unsegmented 16-, 32- and 64-token specializations use 6,144, 12,288 and 28,680 dynamic bytes, respectively, and 32 TMEM columns each. These are compiler readings, with SASS as report evidence.
- B200 budget [ESTIMATE, supplied hardware ceilings and compiled launch footprint] | The segmented CTA fits the 48 KiB default shared-memory limit. Four resident 128-thread CTAs at 32 KiB each use 128 KiB of the 228 KiB SM total. Dividing the 65,536-word SM register budget across those threads gives an envelope of 128 words per thread. With 16 padded query lanes, the logical FP32 score and value fragments reserve `(4 × 32 × 16) / 128 = 16` and `(4 × 64 × 16) / 128 = 32` words per thread, respectively. The resulting non-accumulator budgets are 112 words during score and 96 during value and the start of merge. These are working-set estimates. The measured compile allocates 123 registers per thread [MEASURED, SM100 cross-build], and actual residency must account for allocation granularity and other launch limits. For all paths, respect the 227 KiB opt-in CTA limit, 255 registers per thread, 64 warps, 2,048 threads, 32 CTAs and 512 TMEM columns per SM, and 1,024 threads per CTA. Keep the combined HBM footprint within 180,000,000,000 bytes with runtime headroom. Clamp the split cap with `FK_TARGET_SMS` (148 locally) against the queried SM count and use the queried count when the override is absent.

| Replay order | Workload and captured shape [MEASURED, card manifest and page offsets] | Current dispatch and SM100 cross-build [MEASURED, tree `484959c`] |
| --- | --- | --- |
| First | `wl7` (`bc5abb2d-95bc-4f3f-94bb-41ff53aecd5d`), batch 1, 2 indices | Tiny direct, one warp, scalar FP32 reductions, 0 shared bytes and 0 TMEM columns. |
| Second | `wl16` (`06b8480d-04de-46d7-a2cc-a74af941675b`), batch 64, 28,815 indices, longest row 3,148 tokens | Large-batch split with cap-continuation specialization compiled, then merge. BF16 MMA producer with FP32 accumulation, four warps and 40,960 dynamic shared bytes. |
| Third | `wl42` (`7c888a78-1515-4418-bc81-49b593947860`), batch 16, 6,460 indices, longest row 681 tokens | Small-batch long split without cap-continuation specialization, then merge. BF16 MMA producer with FP32 accumulation, eight warps and 36,864 dynamic shared bytes. Both split controls and their shared merge specialization use 0 TMEM columns. |
| Segmented checks | `wl10` and `wl13`, batch 1, 72 and 87 indices | Both select D0.5. Check the final partial segment and LSE writer ownership. |

- Official motivation [MEASURED, SOL Bench submissions 107771 and 106717] | `wl7`, `wl16` and `wl42` returned RUNTIME_ERROR in 107771 (partial SOL 0.74719, 40/48 timed) and passed in 106717 (partial SOL 0.841698, 45/48 timed). Replay these first to detect regressions outside the changed dispatch. Replay `wl10` and `wl13` for D0.5, and retain `wl19` in full-card verification. All three returned RUNTIME_ERROR in 106717. No full official B200 score is recorded. The public B200 leader is 0.992633 [MEASURED, `prior/B200_CAMPAIGN.json`].
- Local verification [MEASURED, GB300 scoped card correctness at tree `484959c`] | `wl7`, `wl16`, `wl42`, `wl10` and `wl13` pass on the captured inputs with the B200 scheduling and allocator caps. The full-card local result is recorded in `student/status.jsonl`. Official B200 launch and timing for this tree remain open.

### D1.2 Worked Example

- Official replay priority [MEASURED, SOL Bench submissions 106717, 107741 and 107771] | Start with `wl19`, which returned RUNTIME_ERROR in seed 106717 (0.841698 partial SOL, 45/48 timed) and again after the MMA split-producer continuation rewrite in 107741 (0.716735, 38/48 timed). Then replay `wl16`, `wl17` and `wl30`, which returned RUNTIME_ERROR in the latest completed submission 107771 (0.74719, 40/48 timed). Keep the earlier direct and small-batch replay checks as controls. The official records identify workloads and status. The failing launch remains unknown.

| Workload | Exact manifest UUID | Batch / live indices / longest row [MEASURED, card manifest and page offsets] |
| --- | --- | --- |
| `wl19` | `eaae4f8a-f881-4562-9f3b-07c4535ac6b1` | 64 / 35,343 / 3,250 |
| `wl16` | `06b8480d-04de-46d7-a2cc-a74af941675b` | 64 / 28,815 / 3,148 |
| `wl17` | `976ad3c3-9a44-4f30-91b9-2a7652bcf000` | 64 / 30,991 / 3,182 |
| `wl30` | `314855fd-ecaa-4022-bb02-0a441aaa6a7d` | 64 / 59,343 / 3,625 |

- Split ABI [MEASURED, tree `484959c` source] | The current large-batch predicate is batch greater than 16. Keep 128 tokens per logical split and 136 FP32 words per query-head record, with the maximum and denominator at offsets 128 and 129. The wrapper allocates `(floor(total indices / 128) + batch) × 32 × 136 × 4` scratch bytes. This is 5,918,720 bytes for `wl19` [ESTIMATE, from the manifest and wrapper allocation shape]. The split cap uses the queried SM count with the `FK_TARGET_SMS` clamp described above.
- SIMT starting point [ESTIMATE, existing split granularity and supplied B200 ceilings] | Keep the logical split intact and start with 16 tokens per internal subtile, four warps and one stage, with zero TMEM and no clusters. Use at most 48 KiB combined static and dynamic shared memory per CTA. Two 128-thread CTAs would use at most 96 KiB of the 228 KiB SM shared-memory budget and 256 of the 2,048 resident threads. Check allocated registers with hardware granularity against the 65,536-register SM budget and 255-register thread limit, and use the strictest residency bound from the compiled footprint. Include existing scratch and the rest of the card footprint in the B200 HBM budget above.
- Boundary probe [ESTIMATE, existing split rule and local B200 cap] | The four real replays have longest rows below the terminal continuation boundary of `148 × 128 = 18,944` tokens. Use a separate synthetic probe with a row at the boundary and a row above it, a partial final tile and an empty row. Keep the official replays on their captured inputs. Promotion requires 48/48 officially timed [MEASURED, card manifest workload count].
