# rsi-fb-012 milestone

## 0. Problem statement and target

- Operator — batched grouped-query decode over a paged key/value cache. The DPS entry consumes `q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale` and writes `output, lse`. The immutable workload manifest and UUIDs are in `eval/leaderboard/problem.json`. See Worked Example for their shapes.
- Timing reference — official SOL-ExecBench `T_b`, device-window geometric mean over the full group in `arch_baseline.json`. The archive has per-workload board timings in the card and an empty NCU signature. The definition's FP32 calculation is the numerical judge. Use `eval/bench.py` for the card verdict and timing and the scoped `eval/ncu_run.py` path for local launch and mechanism observations.
- Target — the configured board device-window roofline from `task.toml` [ESTIMATE], the geometric mean of the card's per-workload `t_sol_ms` values. The archived `T_b` is 0.16180530406483898 ms [MEASURED, official B200 board archive]. Official full-coverage SOL is the campaign judge.

target_ms: 0.0008217786
target_window: device

- Hardware — NVIDIA B200 SM100/SM100a, 148 SMs and 8 TB/s nominal HBM bandwidth [ESTIMATE, B200 hardware specification]. The local GB300 builds for SM103 and uses the same launch ceilings and workload protocol. See Worked Example for the resource envelope and lock settings.

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Dtype and meaning |
|---|---|---|
| `q` | `[B, Hq, D]` | BF16, one query token per sequence |
| `k_cache, v_cache` | `[P, S, Hkv, D]` | BF16, contiguous feature dimension, page size `S` in Worked Example |
| `kv_indptr` | `[B+1]` | INT32, monotone offsets into `kv_indices` |
| `kv_indices` | `[T]` | INT32, page IDs in sequence order, `T = kv_indptr[B]` |
| `sm_scale` | scalar | FP32 score scale |
| `output, lse` | `[B, Hq, D]`, `[B, Hq]` | BF16 attention output, FP32 base-two log-sum-exp |

Query head `h` maps to KV head `floor(h / (Hq/Hkv))`. For sequence `b`, take the page IDs in its half-open interval `[kv_indptr[b], kv_indptr[b+1])`. For each selected page `j`, define `s_j = sm_scale · dot(q[b,h], K_j)`. The output is `Σ_j exp(s_j) V_j / Σ_j exp(s_j)`, and `lse = ln(Σ_j exp(s_j)) / ln(2)`. An empty interval yields zero output and negative-infinite LSE. The output and LSE agree with the card's FP32 definition under §5.

## 2. Decision DAG + phase order

| Phase | Entry | Goal and dependency |
|---|---|---|
| M0 | D0.1 → M0-gate | Establish a runnable, B200-safe decode topology. Dispatch, split-record ownership, and the resource footprint describe the same contract. |

The B200 timing archive and local profiles in Worked Example are authoring inputs. B200 topology characterization is unavailable for the board scoring reference. The locked GB300 recovery profile is the same-topology mechanism witness. B200 resource arithmetic sets the transferable limits. Only the archived board reference anchors the timing target and only official results rank candidates.

## 3. Decision details

### M0 — Runnable and resource-bounded decode

#### D0.1 — Freeze the measured dispatch and resource topology

- **Action** — Use scalar direct decode for tiny single-row inputs, head-major grouped direct decode for the rest of the short single-row range, and grouped split decode plus a head-wise merge for longer or multi-row inputs. Bind each path to the ownership and resource contract below.
- **Purpose** — Preserve full coverage while sharing one KV stream per query-head group on the MMA paths. Keep the high-page-ID direct cases and the ragged split tail within a portable footprint.
- **Trigger condition** — The board timing archive has no launch or resource observations, and the seed's official runtime errors span both grouped-direct and split paths. Use the matching workload UUIDs in Worked Example and the current run's recovery tree to characterize each path before certifying M0.
- **Cost** — The grouped-direct path may duplicate query/key work across value slices. The split path pays an extra launch and one FP32 record per live split and query head, plus padding and masked capacity. The final permitted split carries the overflow tail. The chosen residency limits and evidence are in Worked Example.
- **Depends on** — Root.
- **Verification** — [VERIFY: correctness] [VERIFY: ncu-direct]. Check the actual compiled metadata and a scoped launch trace for each dispatch regime.

**Algorithm contract**

| Path | Ownership and persistent state | Handoff |
|---|---|---|
| Scalar direct | One CTA per query head. The CTA holds its query and performs FP32 score, normalization and weighted accumulation. | Writes its output and LSE directly. |
| Grouped direct | One CTA per query-head group and value slice. Both MMAs use head-major output ownership and FP32 accumulators. | Value slices write disjoint output features. A single slice writes LSE. |
| Split and merge | One producer CTA per scheduled token slot and KV head. Each live split owns a disjoint row interval. The last permitted split covers all remaining tokens. One merge CTA owns each sequence and query head. | A live record contains an FP32 weighted-value numerator, base-two maximum and FP32 normalizer. Merge rebases each numerator and normalizer to the common maximum before summation, then emits output and LSE. Its record reads are limited to live slots belonging to that row. |

**Intermediate consumption-path and shared-memory ledger**

| Path / producer → consumer | Producer orientation → consumer A orientation | Ruling, access atoms and lifetime |
|---|---|---|
| Grouped direct score/softmax → value MMA | Head by token → head by token | [SOURCE: smem] The lowered probability fragment changes lane ownership despite matching axes. Pack BF16 and exchange within the CTA using matrix store and load atoms, then release the face after its last read [MEASURED, scoped recovery audit]. A certified zero-copy lane bijection with a spill-free lifetime falsifies the shared-memory ruling. |
| Split score/softmax → value MMA, on first tile and each overflow tile | Head by token → head by token | [SOURCE: smem] Use the same per-tile BF16 matrix store and load exchange [MEASURED, scoped recovery audit]. Preserve the running FP32 output numerator and normalization state across tail tiles. The same bijection and spill test can falsify this ruling. |
| Scalar direct and merge | No MMA-produced operand | Neither path uses a probability exchange. Any compiler scratch is limited to local reductions and layout conversions. |

- The lowered operand producer/consumer pairs in Worked Example endorse Q and V staging and any transient K/layout scratch. Q staging feeds the score MMA and may persist until the split's last score tile. V staging feeds the current tile's value MMA. K reaches the score through a gathered layout conversion, with some specializations using a temporary CTA exchange. All such scratch aliases within the compiled per-CTA budget. No cross-CTA shared buffers or tensor-memory allocations are budgeted.
- [SYNC: none] Warps cooperate within a CTA. CTA-local layout exchanges can synchronize participating warps. The only inter-kernel handoff is the global split record.
- [GATHER: serial] Each tile issues its masked page-ID reads before its dependent K/V fetches. Lanes issue independent addresses within the tile, and independent CTAs provide latency cover. The merge's record addresses likewise depend on the row offsets, with records read tile-wise once their base is known. This contract uses same-tile gathers with no cross-role empty-buffer wait or prior-tile index prefetch.
- [PHASE: none] The MMA paths use CTA-cooperative warp MMAs. They carry no staggered or convoy consumer-warpgroup protocol.

**Issue order and segmented live set**

| Segment | Dependency and lifetime | Working-set rule |
|---|---|---|
| Gather and score | Current tile's page IDs supply its K addresses. The score MMA consumes current Q and K. | Hold one logical page/address tile and one K tile with the query operand. Grouped direct may also have one V tile already staged. Release K after the score consumes it. |
| Normalize and pack | Row max and sum depend on the current score. Any tail continuation rebases the carried state against the new maximum. | Hold one logical score tile and row statistics. End the FP32 score/probability live range at BF16 packing and retire the packed face after consumption. |
| V gather and value MMA | Consume the current packed probability face and current V tile. On a tail, the old accumulator is rebased before this tile updates it. | Hold one logical V tile and one packed probability tile plus address and row state. Only Q and the running FP32 numerator/max/sum may survive into the next tile. |

The grouped direct path issues V before normalization. The split path issues V for the value MMA in the same tile as normalization. The consumer dependency always names the current tile. The synchronous warp MMA path has no explicit previous-tile wait, overlapped asynchronous MMA chain, or warm-up beats [MEASURED, recovery lowering in scoped audit]. The first useful split tile establishes the state and only the overflow owner traverses more tiles. The non-accumulator budget is one live tile of each class assigned to the segment above plus query state, with no second tile of page IDs or addresses. Charge compiler layout replication to the total per-CTA register and shared-memory ceilings in Worked Example. If spills appear, shorten expired address and conversion lifetimes, then eliminate redundant copies of operands. A continuing spill after those changes falsifies the coexistence budget.

### M0 Gate

- [ ] Entry prerequisite — PASS whole-machine smoke on the delivery tree. Every delivered kernel lowers and completes at its real shape across the dispatch regimes, including the three prior runtime-error workloads. Attach the smoke certificate before submitting the standalone gate row.
- [ ] [VERIFY: correctness] The whole-machine card passes all official workloads and its integrity checks. For the split path, changes in valid K/V inputs propagate through the record to both outputs where mathematically applicable. Verify empty rows, unaligned starts and terminal split coverage.
- [ ] [VERIFY: ncu-direct] The launch count, CTA shape, grid ownership and resource ceilings match the Worked Example formulas at the matched inputs. The tiny and grouped paths each have a single launch. The split path has a producer followed by a merge. No live split beyond the B200 SM-derived split cap is scheduled for a row. Confirm the final owner's tail in a probe.
- [ ] Mechanism-verification line [VERIFY: ncu-direct] — On the large-batch split producer, compiled registers and shared memory must support at least the B200 resident-CTA budget in Worked Example, using the strictest allocation limit. Require zero split-producer local load and store sectors on the matched large-batch workload. [ESTIMATE, B200 register and shared-memory budgets] This catches a nominal occupancy improvement paid back in spill traffic.
- [ ] Mechanism-verification line [VERIFY: ncu-direct] — Measure `stall_long_sb` per gather kernel alongside the launch footprint. On the local matched inputs, require no more than 1.25× the corresponding recovery-topology reading [ESTIMATE, policy mechanism band from the measured rows in Worked Example]. This is a sanity bound for excess gather serialization within the chosen topology. Inspect high misses on the same workload and architecture. The seed and recovery use different lowerings on grouped direct, so the seed serves as attribution evidence there.
- [ ] Mechanism-verification line [VERIFY: ncu-direct] — Total shared load plus store wavefronts on the matched grouped-direct and split producer paths must stay at or below 1.5× the recovery-topology reading [ESTIMATE, template wavefront allowance]. This catches excess staging or scalarized exchange and leaves room for instruction/layout differences. Collect the per-buffer lowering report with the probe.

M0 has a correctness and topology closing exam. Record measured time for the unchanged device window as advisory evidence. Its gate has no absolute latency cutoff. An unresolved mechanism miss leaves the gate open even if the timed run improves.

## 4. Known dead ends

| Evidence | Ruling |
|---|---|
| [MEASURED, official submission 106717] Seed source completed only a subset of the official workloads. The official runtime errors have empty details. See Worked Example for the exact cases and the directional local recovery. | Verify coverage before official speed claims. Attribute the failure only to a specific mechanism if a controlled probe exposes it. |

## 5. Global correctness / performance gate

- Use the existing SOL-ExecBench judge, workload inputs, DPS boundary and integrity checks. For each output and round, the card applies its matched-element ratio and `atol + rtol·abs(ref)` bound, shape and dtype checks, and finite-value checks with the declared paired negative-infinity allowance. See Worked Example for the unchanged tolerances.
- B200 campaign acceptance requires every official workload and the genuine official SOL score. The local device-span geometric mean and host enqueue time are diagnostic observations. Keep the archived board timing window and workload aggregation intact.
- In scoped NCU, high `stall_long_sb` calls for checking page-ID dependencies and tail work on the same kernel. High shared-memory bank conflicts call for checking the lowering and layout within the selected access family. Excess wavefronts with clean conflicts call for checking scalarization, duplicate landings and redundant staging.

## 6. Rules

- Deliver decisions in phase and DAG order. Build-phase substeps compile and pass a local GPU contract probe, and are recorded NEUTRAL. Mount each launch-risk mechanism individually and smoke it before mounting another. The standalone gate owns the first whole-machine correctness ruling.
- If the same multi-decision delivery FAILs twice in a row, unbundle it. A temporary conservative form requires a `[PLACEHOLDER: <decision> → <real form>]` ledger entry and later `[RESTORED: <decision>]` after green. Resolve entries before closing the gate. After green, preserve the signature and topology and measure each delivery once, using only planned levers. For a multi-decision commit record the joined IDs and the shared budgets/knobs. A revert applies to the composite, and attribution requires unbundled readings. The gate row stands alone and may reuse the reading from the unchanged accepted tree.
- Label measured readings `[MEASURED, job …]` and derived expectations `[ESTIMATE]` with their basis. Use the repository's machine observables or a GPU probe verdict as the acceptance channel. Keep compiler/SASS transcription in the evidence report.
- Four-state ruling per gate line. PASS records the observed number and job. N/A removes a structurally inapplicable line discovered at runtime. DEFERRED requires a measured same-envelope reference reaching the line, measured local nonresponse with a mechanism explanation, and a named later gate whose lever tests that explanation. Correctness, structural completion and any line whose lever belongs to M0 stay at this gate. The last planned gate resolves all deferred lines. INFEASIBLE requires a metric-by-metric reference comparison and the driver's diagnosis channel with BLOCKED reachability and the policy's floor/target proof.
- Anti-plagiarism — Read the card, `kernel.py`, licensed material under `prior/`, its provenance, and certified `hw_kb/triton/sm100/` entries. Public material can inform a mechanism description. Keep private oracle sources, competitor implementation sources and other runs' submission bodies outside the student read scope. The supplied starting point remains subject to its recorded provenance. Reject implementations or probe text copied from the web or from sources lacking reuse permission. Keep every kernel implementation body out of this milestone and preserve the card's harness and integrity checks.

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

- [MEASURED, card manifest] The official group comprises 48 workloads with BF16 queries and cache, 32 query heads, four KV heads, head width 128, and page size one. The workload table groups the unchanged manifest by batch.

| Workload IDs | Batch | Total KV index count | Cache pages |
|---|---:|---:|---:|
| wl0–wl15 | 1 | 2–546 | 8–9,347 |
| wl16–wl31 | 64 | 28,815–61,519 | 28,831–61,535 |
| wl32–wl47 | 16 | 1,020–23,079 | 1,070–32,348 |

- [MEASURED, official submission 106717 and `prior/B200_CAMPAIGN.json`] Seed SHA-256 begins `ee0dda1218fa`. It timed 45/48 and reported partial SOL 0.841698. No full-coverage campaign score is recorded. The archived leader is 0.992633. The official errors were `wl10` (`092f2c35-bc7c-4500-8d8b-bbab6db5faa4`, batch 1, 72 indices, 9,317 pages), `wl13` (`cd278c2b-6d8f-4d0b-8be4-fdd9f6616a64`, batch 1, 87 indices, 9,332 pages), and `wl19` (`eaae4f8a-f881-4562-9f3b-07c4535ac6b1`, batch 64, 35,343 indices, 35,359 pages).
- [MEASURED, jobs 1795797412 and 1795797742] The targeted sanitizer probe reported zero errors for its three reduced reproductions. Recovery tree `31064c2` passed the card on 48/48 actual workloads on GB300. The B200 runtime explanation remains a hypothesis and B200 coverage for the recovery requires official evaluation.
- [MEASURED, locked local audit `tail-probe.log`] The recovery passed an analytic check with the 148-split cap and a 128-token tile. A synthetic 18,981-token row exercised 37 tokens beyond the nominal cap, followed by a four-token row starting at an unaligned offset and 62 empty rows. The probe perturbed the value contribution in the final split and checked both outputs, including empty-row LSE.
- [MEASURED, card judge] Ten fresh rounds per workload, default absolute and relative tolerance each 0.01 and required matched ratio 0.99. All workloads allow paired negative-infinite LSE.

**D0.1 dispatch and allocation**

The launch formulas and starting values come from the locally correct recovery source [MEASURED, job 1795797742 and the scoped topology profiles]. `T` is the index count, `B` is batch, `N` is the token tile, and `G = Hkv`.

| Dispatch predicate | Tile and warps | Launch |
|---|---|---|
| `B=1, T≤4` | `N = next_pow2(max(1,T))`, one warp | `Hq` CTAs |
| `B=1, 4<T≤128` | `N = next_pow2(max(16,T))`, 64 value features per tile, four warps | `(1,G,2)` |
| Split, `B=1` | `N=32`, four warps | `(floor(T/N)+B,G)` followed by `(B,Hq)` |
| Split, `1<B≤16, T<256B` | `N=32`, two warps | Same split/merge grid formula |
| Split, `1<B≤16, T≥256B` | `N=128`, eight warps | Same split/merge grid formula |
| Split, `B>16` | `N=128`, four warps | Same split/merge grid formula |

- [MEASURED, recovery source and scoped profiles] Grouped paths use eight real query heads per KV head and a 16-row padded MMA head tile. Merge uses four warps and a split-reduction tile capped at 32. A record has stride 136 FP32 words with value vector then maximum and normalizer. One ordinary split owns one token tile. The default supply stage setting is one for every path. CTA roles, launch decomposition and the split ABI are structural. Supply stage count is a starting value; any future planned sweep must respect supply/consumer granularity coupling.
- [ESTIMATE, launch/resource accounting] The split cap is the positive `FK_TARGET_SMS` override clamped to the queried SM count, or the queried count with no override. The local cap is 148. Scratch is bounded by `(floor(T/N)+B) × Hq × 136 × 4` bytes, at most 9,469,952 bytes on this workload group. All allocations including native workspace and runtime headroom fit the B200 HBM budget of 180,000,000,000 bytes.
- [ESTIMATE, B200 hardware envelope] Use the 48 KiB static/default per-CTA budget. The hardware maxima are 227 KiB opt-in per CTA and 228 KiB per SM. Account for padding, carveout and simultaneous CTAs, 65,536 registers, 64 warps, 2,048 threads and 32 CTAs per SM, with at most 255 registers/thread and 1,024 threads/CTA. This topology uses one CTA per cluster and zero TMEM columns out of the 512-column SM budget. For the large-batch split producer require at least three resource-feasible 128-thread CTAs per SM and `regs_per_thread ≤ 168` after checking allocation rounding. Three CTAs at that register ceiling consume 64,512 registers. Three CTAs with the observed 40 KiB dynamic shared footprint consume 120 KiB before overhead. The observed local profiler bounds on the matched workload are three registers-limited and three shared-memory-limited CTAs [MEASURED, scoped recovery audit]. A residency limit below three CTAs or nonzero producer local sectors falsifies this choice.

**Topology evidence**

- [MEASURED, jobs 1795797212 and 1795798060] On the card representative `wl0`, both grouped-direct variants launched a 128-thread CTA in grid `(1,4,2)`. Seed/recovery dynamic shared memory was 6,144/8,192 B, and `stall_long_sb` was 7.36/7.62. Seed and recovery both had zero local load/store sectors.
- [MEASURED, scoped local audit `rsi-m0-topology.k7GbUS`] The following matched profiles used the card's scoped NCU window, GB300 SM103, locked clocks (1,500 MHz SM and 3,996 MHz memory), the same card inputs, and `FK_TARGET_SMS=148`. Raw traces are in `/tmp/rsi-m0-topology.k7GbUS`. There was zero reported static shared memory and zero local load/store sectors in every listed launch. `Wavefronts` adds shared loads and stores across the profiled grid. Register observations describe compiler output.

| Workload / path | CTA threads / grid | Recovery regs/thread | Seed → recovery dynamic shared B | Seed → recovery long scoreboard | Recovery wavefronts |
|---|---|---:|---:|---:|---:|
| wl7 scalar direct | 32 / (32,1,1) | 35 | 0 → 0 | 8.18 → 8.15 | 0 |
| wl10 grouped direct | 128 / (1,4,2) | 122 | 53,256 → 20,480 | 3.17 → 6.12 | 9,728 |
| wl13 grouped direct | 128 / (1,4,2) | 122 | 53,256 → 20,480 | 3.31 → 5.63 | 9,728 |
| wl1 split producer | 128 / (12,4,1) | 40 | 12,288 → 12,288 | 9.54 → 9.64 | 29,952 |
| wl1 merge | 128 / (1,32,1) | 40 | 2,048 → 2,048 | 8.10 → 6.74 | 18,048 |
| wl19 split producer | 128 / (340,4,1) | 160 | 40,960 → 40,960 | 6.48 → 6.21 | 1,916,120 |
| wl19 merge | 128 / (64,32,1) | 48 | 2,048 → 2,048 | 7.20 → 6.64 | 1,158,252 |
| wl32 split producer | 64 / (47,4,1) | 62 | 9,216 → 9,216 | 7.54 → 7.44 | 83,848 |
| wl32 merge | 128 / (16,32,1) | 48 | 2,048 → 2,048 | 4.82 → 4.86 | 289,399 |
| wl33 split producer | 256 / (136,4,1) | 64 | 36,864 → 36,864 | 12.70 → 12.61 | 976,490 |
| wl33 merge | 128 / (16,32,1) | 48 | 2,048 → 2,048 | 6.61 → 10.96 | 289,217 |

- [MEASURED, scoped recovery audit, Triton IR and SASS] The score and value paths lower to warp-synchronous `HMMA` with FP32 accumulation. The paired IR and disassembly identify these CTA-local exchanges.

| Exchange allocation endorsed by consumer | Write atom | Read atom | Lifetime |
|---|---|---|---|
| Query → score MMA A | Vector `STS.128` | `LDSM` | Grouped-direct score or the split's last score tile |
| Packed BF16 probability → value MMA A | Matrix `STSM` | `LDSM` | Current value tile |
| Gathered V → value MMA B | Vector `STS.128` | Transposed `LDSM` | Current value tile |
| K layout conversion → score MMA B, where lowered through shared | Scalar `STS` | Vector `LDS.128` | Current score tile |
| CTA reductions and final layout conversion → peer warps or output writers | `STS` family | `LDS` family | One reduction or layout conversion |

- [MEASURED, scoped local audit] On `wl19`, producer registers fell from 168 to 160 per thread. Both variants reported a three-CTA residency limit. The added register headroom is the observed distinction.
- [ESTIMATE, diagnosis from the matched profiles] The strongest coverage hypothesis is the head-major direct lowering on the high-page-ID cases because its observed shared footprint fits the default per-CTA budget. For the wide split case, prefer the recovered dedicated first tile and bounded overflow path because the observed producer fits the three-CTA resource budget with register headroom. The official seed and recovery can still differ for reasons outside these resource observations. A B200 runtime error on these workloads falsifies coverage for this recovery.
- [MEASURED, offline SM100 compilation] All kernel specializations from the scoped recovery audit lowered to SM100 cubins from their captured Triton IR. The large-batch split producer used 160 registers/thread and 40,960 B dynamic shared, with zero TMEM. These are compiler observations. Launch and coverage on the official hardware remain open.
