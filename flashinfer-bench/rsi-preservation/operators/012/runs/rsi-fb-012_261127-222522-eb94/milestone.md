# Paged grouped-query decode milestone

## 0. Problem statement and target

target_ms: 0.0008217786
target_window: device

- **Operator** — Grouped-query decode over a ragged paged K/V cache. Freeze the card's destination-passing `run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse)` interface and judge both outputs against the bundled definition.
- **Workloads and reference** — Use the full frozen group in `eval/leaderboard/problem.json`. The eager reference provides correctness. `eval/bench.py` and `eval/ncu_run.py` provide the card benchmark and diagnostic profile. The device window is one call with cold L2 and CUPTI kernel span, aggregated across the group by geometric mean.
- **Timing anchor** — [MEASURED] The official B200 scoring baseline has a group geometric mean of 0.16180530406483898 ms in `arch_baseline.json`. Its kernel and NCU records are empty. The target above is the run's configured stop threshold in `task/task.toml`. [ESTIMATE, derived ratio] It asks for approximately 196.90× the banked reference throughput. Apply the architecture and correctness gate in M0. Rank and promote with full-coverage official B200 SOL.
- **Architecture evidence** — The authorized seed `prior/submission.py` (trial 106717) and D0.3 tree `f3b2aa631a18bf299a35cfe5d10ed4a7be2c2199` supply a matched SM100a cross-compile comparison. The Worked Example records the exact compile specialization. GB300 jobs supply local runtime and NCU evidence.
- **Hardware envelope** — [MEASURED, B200 profile] The target is B200 SM100a, with 148 SMs. [ESTIMATE, B200 specification ceilings] Use 8 TB/s peak HBM bandwidth and 180,000,000,000 bytes of total HBM capacity, including the harness, PyTorch, native workspaces and runtime headroom. Use the applicable B200 BF16 instruction throughput when estimating compute. The operands are BF16 and the accumulation is FP32. Packed INT4, native INT4 and NVFP4 are outside this precision path.
- **B200 launch limits** — [ESTIMATE, B200 specification ceilings] Shared memory is limited to 48 KiB per CTA at default, 227 KiB per CTA with opt-in and 228 KiB per SM, with padding and buffers included. Respect 65,536 32-bit registers, 64 warps, 2,048 threads and 32 CTAs per SM, 255 registers per thread and 1,024 threads per CTA. Count TMEM allocations together within 512 columns per SM including allocation granularity. The portable cluster bound is 8 CTAs. Use the strictest occupancy limit after allocation rounding and launch overhead. For persistent grids, split caps and per-SM workspaces, clamp `FK_TARGET_SMS` to the queried SM count and use that count when the override is absent.
- **Campaign comparison** — [MEASURED, official B200 feedback] Public leader SOL is 0.992633. The strongest incomplete trial 106717 reported 0.841698 on 45 of 48 workloads. A full B200 result remains pending. Submission 107715 is evaluating the D0.3 resource change. Check its exact source and failed workloads before ranking it.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype and indexing |
|---|---|---|
| `q` | `[B, Hq, D]` | BF16, indexed by batch, query head, channel |
| `k_cache`, `v_cache` | `[pages, P, Hkv, D]` | BF16, indexed by cache page, page slot, KV head, channel |
| `kv_indptr`, `kv_indices` | `[B + 1]`, `[I]` | INT32, row offsets and page IDs |
| `sm_scale` | Scalar | FP32 softmax scale supplied by the caller |
| `output`, `lse` | `[B, Hq, D]`, `[B, Hq]` | BF16 output and FP32 base-two log-sum-exp |

- Row `b` uses the page IDs in `kv_indices[kv_indptr[b]:kv_indptr[b+1]]`. For this card each page contributes its sole token. Query head `h` attends to KV head `floor(h / (Hq / Hkv))`.
- For each valid token, the logit is `z_i = sm_scale · dot(q[b,h], K_i)`. With `w_i = exp(z_i)`, the result is `output[b,h] = BF16(sum_i(w_i V_i) / sum_i(w_i))` and `lse[b,h] = log2(sum_i(w_i))`. The definition evaluates the math in FP32 before the output cast.
- An empty row writes zero output and negative-infinity LSE. Page IDs, tail masking, output coverage and LSE base are part of the contract. The card's numerical judge governs approximations.

## 2. Decision DAG + phase order

- **M0 — D0.3 → M0-gate.** Fix the resource topology for the upper direct-decode specialization and validate it at the normal card entry point. The frozen card and existing seed provide the input contract and the other dispatch regimes. Deliver the two products, their probability exchange and the launch footprint within this sole decision.
- **Baseline references** — The official B200 timing anchor is in §0. The seed/candidate SM100a builds provide the mechanism comparison. The normal local NCU run samples the representative workload, so the specialized branch needs a workload-scoped check.

## 3. Decision details

### M0 — Direct decode resource topology

#### D0.3 — Warp-level BF16 MMA for upper direct decode

- **Action** — For the upper single-row direct tile, let each CTA own a query group and a value-channel partition. Place grouped query heads on the matrix row dimension for both products, use warp-level BF16 MMA with FP32 score and value accumulators in registers, and keep the probability exchange and output redistribution inside the CTA. One designated value partition owns the head's LSE write. [VERIFY: ncu-direct] [VERIFY: correctness]
- **Purpose** — Remove the seed specialization's TMEM allocation and bring its shared-memory footprint below the default CTA limit. Preserve direct dispatch without split scratch or a merge for this regime. The lower resource footprint is the hypothesis under test for the untimed single-row cases.
- **Trigger condition** — The call is eligible for single-row direct decode and its padded token extent selects the upper direct tile. Reproduce the untimed cases using the frozen card's pointers, row offsets and page IDs. Check the distinct split-regime failure in the same full-coverage gate.
- **Cost** — Each value partition repeats the same query/key and softmax work. The layout trades TMEM and dynamic shared memory for additional general-purpose registers plus CTA-local exchange. The matched compile footprint, segmented budget and B200 residency bound are in the Worked Example. Start with the seed's supply stage setting [MEASURED, SM100a cross-compile]. Stage count is a lever.
- **Depends on** — The frozen §1 contract and the existing direct dispatch. This is the sole new DAG entry.

**Handoff and issue order**

- [SYNC: none] Cooperative warps share CTA-local layout and reduction scratch. Their barriers protect exchange or scratch reuse within the same consumer role.
- [GATHER: prefetched] [MEASURED, SM100a PTX/SASS] The tile's page-index issue order is a batch of masked index loads, CTA-local index redistribution, then dependent vector K/V loads. This direct tile has no producer ring or empty-stage wait. Check index order in scoped probe evidence.
- [PHASE: none] The CTA executes the products and row statistics cooperatively without staggered consumer groups.
- [MEASURED, SM100a TTGIR/PTX/SASS] Prepare Q/K fragments and stage the value tile before score consumption. Complete score MMA before the dependent row max, exponentiation and denominator reduction. End the FP32 probability live range at the BF16 conversion and publish the packed tile to the value MMA. Complete value MMA before normalization and the output-layout exchange. There is no software overlap between the two dependent MMA chains. Keep the row denominator and, in the LSE owner, the row maximum through the epilogue.

**Intermediate consumption-path ledger**

All rows describe CTA-owned scratch and its valid lifetime. Access families were read from the matched SM100a build [MEASURED, TTGIR/PTX/SASS]. The compiler can reuse the same allocation between disjoint lifetimes.

| Producer → consumer | Shared exchange and lifetime | Write atom | Read atom |
|---|---|---|---|
| Masked page IDs → K/V addressing [SOURCE: smem] | Page-index redistribution through dependent address formation | Scalar shared word | Vector shared load |
| Q layout conversion → score MMA [SOURCE: smem] | Query tile through score-fragment assembly | Vector shared store | Matrix load to registers |
| K gather → score MMA [SOURCE: smem] | Key-fragment exchange through score-fragment assembly | Vector shared store | Matrix load to registers |
| V gather → value MMA [SOURCE: smem] | Value tile staged ahead of the probability handoff, released after fragment loading | Vector shared store | Transposed matrix load to registers |
| Score/softmax → row statistics and epilogue [SOURCE: smem] | Reduction and scalar redistribution scratch, live through each reduction or layout exchange | Scalar shared word | Scalar shared word |
| BF16 probability pack → value MMA [SOURCE: smem] | CTA-local probability tile, released after value-MMA fragment loading | Matrix store | Matrix load to registers |
| Normalized value → output stores [SOURCE: smem] | BF16 output-layout exchange, live immediately before the global store | Matrix store | Vector shared load |

**Segmented live-set budget**

| Segment | Allowed coexistence | Non-accumulator working-set upper bound |
|---|---|---|
| Gather and fragment assembly | Page and address temporaries, Q/K fragments, staged V | `W_feed` |
| Score product and max setup | Live Q/K fragments, score fragments, row scalars, staged V | `W_score` |
| Softmax and probability publication | Row scalars and the active score-to-probability conversion, staged V | `W_pack` |
| Value product | Packed probability and V fragments, FP32 value fragment, epilogue scalars | `W_value` |
| Final normalization and store | Live value fragment, scale/LSE scalars and output addresses | `W_store` |

- The Worked Example uses disassembly live-GPR maxima as conservative per-segment bounds on the non-accumulator portion. If a rebuild exceeds the budget, shorten pointer/index lifetimes first, then end each FP32 probability fragment at its pack. Persistent spill or loss of the resource predicate falsifies the contract and returns to meta for a ruling.

#### M0 Gate

- [ ] **Entry** — Record a whole-machine smoke probe on the actual dispatch, including direct and split/merge. Each kernel in the delivery must lower and complete its launch. Reproduce the official failures using the identifiers in the Worked Example.
- [ ] **Correctness** — [VERIFY: correctness] Both outputs pass the unchanged card judge across the entire group. Check the split/merge path for output continuity under changed valid inputs. A constant per-tensor error signature across repeated failed evaluations triggers a check of partial-record ownership, initialization and merge consumption.
- [ ] **Mechanism-verification line** — Require a scoped SM100a compile probe verdict for the upper direct specialization. Return `PROBE PASS` when the Worked Example's launch shape, shared-memory and register caps, zero TMEM and spill-free footprint all hold. [MEASURED, matched SM100a cross-compile] Dynamic shared memory dropped from 53,256 to 20,480 bytes per CTA (61.54% lower [ESTIMATE, computed from the builds]) and TMEM dropped from 32 to zero columns. Record the BF16 MMA and exchange atoms as disassembly evidence.
- [ ] **Feed health** — [VERIFY: ncu-direct] Check `stall_long_sb` on the representative control workload against the measured reference band in the Worked Example. Use a workload-scoped probe for the upper tile's index issue order and for its launch footprint. The control bounds feed regression on the unchanged lower direct path.
- [ ] **Closure** — Record the full-group device-window reading against the banked reference and record official coverage and SOL when available. Apply the four-state ruling in §5. A fast timing cannot close a missing topology or correctness line. This M0 has final responsibility for every applicable line.

## 4. Known dead ends

- [MEASURED, official trial 106717 and local job 1795818755] Three official runtime errors remained unreproduced in GB300 seed memcheck, which completed all three launches without a reported memory error. Replaying that local check cannot establish B200 coverage or identify the official root cause.
- [MEASURED, official trials 107463 and 107535] The per-query-head direct rewrite and the large-batch smaller split tile both lacked full coverage. Keep their official outcomes attached to their exact sources and consult `prior/B200_CAMPAIGN.json` before repeating either experiment.

## 5. Global correctness / performance gate

- Use `eval/leaderboard.py` and the frozen inputs and judge for both outputs. Use the card's per-call cold-L2 device window, preallocated DPS outputs and full-group coverage. GB300 timing is diagnostic. Assess the configured throughput target in its recorded window and rank by the official full-coverage B200 score.
- Review branch-scoped dynamic shared memory, TMEM, register cap and spill together. When compiled registers rise, inspect addressing, layout-conversion temporaries and the FP32-to-BF16 handoff. Shared memory includes exchange scratch and any static or reserved contribution when computing B200 launch viability.
- **PASS** — Record one line with the mechanism, measured result and job or probe. **DEFERRED** — Requires matched reference reachability, measured local non-response with a mechanism explanation, and a named later gate with a falsification condition. No later gate is declared in this patch. **INFEASIBLE** — Provide a metric-by-metric counterproof and use the meta diagnosis stop channel. **N/A** — Remove a structurally inapplicable line only when that inapplicability emerges at runtime.

## 6. Rules

- Delivery granularity is free within an entry. The M0 gate is filed separately using a measured tree. Build work has compile and smoke self-checks. Mount runtime-sensitive mechanisms one at a time and verify that each launches. After the same bundle fails twice, follow the policy's failure-triggered unbundling procedure.
- Measure each post-build commit once and mark the reading's source. Revert clear regressions beyond measurement noise under the applicable gate window. Retain the strongest confirmed full-coverage B200 artifact and use official scores for promotion. If a commit bundles decisions, join their IDs with `+` and record the shared budgets and knobs. Attribute a bundle's outcome to the bundle and unbundle for member-level attribution.
- Freeze the signature and accepted M0 resource topology. [MEASURED] denotes an observed job, compilation, profile or official result. [ESTIMATE] denotes a model, derived bound or configured target with its source.
- Read the operator card, licensed prior material, approved local knowledge and the Triton SM100 KB. The oracle and sealed reference source are outside the student read set. Follow the harness's read/write policy and integrity checks. Online code stays out of the milestone, KB and probes. Reuse prior code only under a permitting license. Keep architectural decisions and parameter values in the milestone and hardware-interface procedures in the KB.
- For proven gate infeasibility, supply the metric-by-metric reference comparison and stop through meta diagnosis `cause_class: INFEASIBLE` only when the policy's reachability counterproof holds.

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

**Frozen group.** [MEASURED, card axes] Hq = 32, Hkv = 4, D = 128, P = 1, with eight query heads per KV head. Each workload's exact axes, UUID, tensors, strides from the card's normal allocation and scalar inputs come from `eval/leaderboard/problem.json` and its bundled blobs.

| Workloads [MEASURED, frozen card] | Batch | Allocated pages | KV indices |
|---|---:|---:|---:|
| wl0–wl15 | 1 | 8–9,347 | 2–546 |
| wl16–wl31 | 64 | 28,831–61,535 | 28,815–61,519 |
| wl32–wl47 | 16 | 1,070–32,348 | 1,020–23,079 |

**Coverage replay.** [MEASURED, trial 106717 and frozen card blobs] Replay the exact UUIDs with card-generated BF16 tensors and INT32 offsets/indices. Preserve the original layout, alignment and allocation prerequisites.

| Case | Official untimed UUID | Batch | Pages | Indexed tokens / per-row length |
|---|---|---:|---:|---|
| wl10 | 092f2c35-bc7c-4500-8d8b-bbab6db5faa4 | 1 | 9,317 | 72 / 72 |
| wl13 | cd278c2b-6d8f-4d0b-8be4-fdd9f6616a64 | 1 | 9,332 | 87 / 87 |
| wl19 | eaae4f8a-f881-4562-9f3b-07c4535ac6b1 | 64 | 35,359 | 35,343 / 104–3,250 |

**Matched architecture reading.** [MEASURED, local Triton 3.6.0 SM100a cross-compile] Compile the exact seed and D0.3 sources in §0 at `_single_row`, padded token extent 128, value partition 64, four warps, one supply stage and 16-byte-aligned pointer specialization. Valid token counts 65–128 select that specialization, including wl9, wl10 and wl13. The grid is `(1, 4, 2)` with 128 threads per CTA. The CTA computes for a padded 16-head row dimension with BF16 MMA atom 16×8×16 and FP32 accumulation. Its live query heads are masked to the query group. The measured operand families are `tcgen05.mma` in the seed and `HMMA.16816.F32.BF16` in the D0.3 build.

| Compiler reading [MEASURED, matched SM100a cross-compile] | Seed | D0.3 |
|---|---:|---:|
| Dynamic shared memory per CTA | 53,256 B | 20,480 B |
| TMEM allocation | 32 columns | 0 columns |
| Allocated GPRs per thread, observed | 80 | 122 |
| Stack and local allocation | 0 B | 0 B |

- [MEASURED, SM100a disassembly] `W_feed = 110`, `W_score = 103`, `W_pack = 36`, `W_value = 63`, `W_store = 25` 32-bit words per lane, conservative upper bounds from total live GPRs. Boundaries follow fragment assembly, score MMA/max setup, exponentiation/BF16 publication, value operand loading/MMA, and output normalization/store.
- [ESTIMATE, B200 resource accounting] The acceptance caps for this specialization are `smem_dynamic ≤ 20,480 B`, `smem_static + smem_dynamic ≤ 48 KiB`, `regs_per_thread ≤ 128`, zero TMEM, and zero spill loads/stores. The compiled dynamic footprint anchors the first cap. Even counting the 1,024-byte ELF shared entry conservatively [MEASURED, cuobjdump], four resident CTAs would use 86,016 shared bytes, and at the register cap would use 65,536 registers and 16 warps. This is a resource feasibility bound. The eight-CTA grid and SM allocation can constrain achieved occupancy.
- [MEASURED, GB300 job 1795820131] The representative control is wl0 (seven valid tokens, lower direct specialization). It recorded `stall_long_sb = 7.77` in the harness digest. Its guard is `stall_long_sb ≤ 9.7125` [ESTIMATE, 1.25× that control reading]. [MEASURED, GB300 job 1795819099] The D0.3 tree passed local correctness across all 48 workloads. Official B200 runtime coverage for that tree awaits submission 107715.
