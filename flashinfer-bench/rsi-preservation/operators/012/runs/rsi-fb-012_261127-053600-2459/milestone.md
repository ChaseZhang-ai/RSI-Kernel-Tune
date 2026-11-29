# rsi-fb-012 milestone

## 0. Problem statement and target

- **Operator** — Batched grouped-query decode over a paged KV cache. Write the attention output and base-2 LSE to the board's preallocated destinations. The frozen workload table is in `eval/leaderboard/problem.json`, summarized in Worked Example.
- **References** — The definition's eager FP32 computation is the correctness oracle. The archived board scoring baseline is 0.16180530406483898 ms [MEASURED] for the group in the CUPTI kernel-span device window (`arch_baseline.json`). The board archive has no per-kernel NCU signature. For the comparable grouped direct path only, use the local seed's locked GB300 profile in §2. The ready-made seed has partial official coverage, so its score is diagnostic only. The best public B200 SOL score in the supplied board snapshot is 0.992633 [MEASURED] (`prior/baseline-b200.json`).
- **Stop criterion** — The governor configured the following whole-group geometric-mean device threshold. It is approximately a 196.90× speedup [ESTIMATE, archived board baseline divided by the configured target]. The target's reachability is open.

  ```text
  target_ms: 0.0008217786
  target_window: device
  ```

- **Hardware envelope** — Official B200 CC 10.0 / SM100a, 148 SMs and 8 TB/s HBM peak [MEASURED, target/B200.json specification and board SM count]. Use the B200 profile for throughput and occupancy estimates. GB300 CC 10.3 / SM103a and 152 SMs are local development readings [MEASURED, target/dev.json]. The board protocol uses cold L2 and locked clocks [MEASURED, target/B200.json and gpu_entry.sh]. Cross-check the exported source for SM100 and select the runtime architecture from the actual device.
- **B200 resource ceilings** — [MEASURED, supplied hardware specifications] 48 KiB default/static and 227 KiB opt-in shared memory per CTA, 228 KiB per SM, 65,536 registers per SM, 255 registers per thread, 64 warps, 2,048 threads and 32 CTAs per SM, 1,024 threads per CTA, and 512 TMEM columns per SM subject to allocation granularity. Use the strictest residency bound across those resources with concurrent CTAs. The HBM budget is 180,000,000,000 bytes including harness allocations, native allocations and runtime headroom. Clamp persistent sizing, adaptive split counts and per-SM workspace sizing to `min(device_sms, FK_TARGET_SMS)` when the override exists and use `device_sms` otherwise.

## 1. Problem contract (Math Spec)

| Argument | Shape and dtype |
| --- | --- |
| `q` | `[B,Hq,D]` row-major BF16 |
| `k_cache`, `v_cache` | `[P,page_size,Hkv,D]` row-major BF16 |
| `kv_indptr`, `kv_indices` | `[B+1]` and `[J]` INT32 |
| `sm_scale` | FP32 scalar |
| `output`, `lse` | `[B,Hq,D]` BF16 and `[B,Hq]` FP32 |

- Query head `h` uses KV head `floor(h/(Hq/Hkv))`. Sequence `b` attends to the positions in `[kv_indptr[b], kv_indptr[b+1])`, in which each index selects a cache page. The fixed page size gives one KV token per indexed page (Worked Example).
- For each selected position, the natural-logit score is the dot product of the query and indexed key at that KV head, multiplied by `sm_scale`. Output is the softmax-weighted sum of the indexed values. LSE is the natural-logit log-sum-exp divided by `ln(2)`. An empty sequence writes positive zero output and negative-infinity LSE. Partial blocks and padded head lanes cannot contribute to either destination.
- Public destination-passing signature: `run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse)`.

## 2. Decision DAG + phase order

- **M0 — portable decode and whole-group acceptance** — D0.1 → D0.2 → D0.4, and D0.1 → D0.3. Finish both execution paths and verify the grouped-direct probability handoff before `M0-gate`. Start with the existing workspace seed and carry over its grouped page gather, split records and merge contract. The documented prior supplies design evidence. Re-express the board-incompatible short-path lowering through public Triton operations and use the seed's Triton split/merge architecture for the remaining dispatch cases.
- **Reference signature** — [MEASURED, job 1795757980] The existing grouped direct seed on locked GB300 at `wl0` ran one kernel per call with grid `(1,4,2)`, block `(128,1,1)`, 2,048 dynamic shared bytes per CTA, zero local-load/store sectors and median `stall_long_sb` 3.115 in the raw NCU ratio units. This is a local architecture anchor for the same workload and execution class. Use direct NCU collection via the card's existing `ncu` task. The board timing baseline and the local seed profile answer separate questions.
- **Prior evidence** — [MEASURED] `prior/baseline-b200.json` records a failed standalone submission with 37 of 48 workloads timed. The collection records ten Gluon lowering errors and four missing timing activities. Only the direct-path architecture has the NCU anchor above. Record split-path compiled metadata and use launch/record accounting for its architecture check.

## 3. Decision details

### D0.1 Public contract and dispatch

- **Action** — Route the board DPS entry point by batch size and total index count into fused direct decode or split-KV plus merge, using only host-visible tensor metadata to choose the path.
- **Purpose** — Keep the short call within one launch while exposing parallel work for longer sequences and preserving the board's full ABI.
- **Trigger condition** — Every valid card call. Use fused direct decode when a single sequence fits the direct cutoff and split-KV otherwise. See Worked Example for the initial cutoffs.
- **Cost** — A small set of compile specializations and one scratch allocation on the split path. Keep allocations local to the call and avoid host reads of device offsets.
- **Depends on** — Foundation.
- [VERIFY: correctness] Validate output and LSE, including negative-infinity LSE for empty rows, through the board judge.

### D0.2 Fused direct decode and page feed

- **Action** — Fuse gather, score, reduction and destination stores in a Triton kernel, using a per-head reduction for tiny single sequences and a grouped tensor-core tile for the other direct calls.
- **Purpose** — Avoid scratch and a second launch. On the grouped path, reuse each K/V page slice across its query-head group.
- **Trigger condition** — The direct dispatch predicate in D0.1. The archived B200 Gluon failure makes public Triton lowering part of the normal entry path.
- **Cost** — The tiny path repeats cache accesses across heads. The grouped path pads MMA dimensions and duplicates score/statistics work when splitting value features. Keep one LSE writer per query head.
- **Depends on** — ⇐ D0.1.
- [VERIFY: ncu-direct] Observe kernel count, grid and block footprint. [SYNC: none] All operands are supplied within the consumer CTA. [PHASE: none] There are no staggered consumer roles.
- [GATHER: prefetched] For both K and V, the issue order is offsets, tile of page IDs, then the current tile's page-dependent K/V loads. The tiny path uses the same order within its one warp. The grouped path reuses the page-ID vector for both loads. There is no producer empty-slot wait. The dot consumes the current tile and has no prior-trip wait or warm-up beat.
- The grouped seed uses scores logically oriented token × query-head and a V-feature × query-head output accumulator. Preserve grouped ownership and BF16 MMA inputs with FP32 dot accumulation, peak, denominator and normalization. Fold conversion to the base-2 exponent domain into the score scale. Keep live state within one gathered tile, with Q/K released after scoring, FP32 weights released after the denominator and BF16 MMA operand are formed, and the V fragment released after the weighted-value dot.

### D0.3 Compact split-KV and stable merge

- **Action** — Assign each split CTA a sequence, a KV head and a contiguous token partition, and merge its FP32 partials in a second Triton kernel on the same stream.
- **Purpose** — Increase independent work without duplicating K/V gathers across query heads in a group or materializing gathered caches or logits in global memory.
- **Trigger condition** — The split dispatch predicate in D0.1. The GPU maps compact slots to rows via `kv_indptr`. Keep the number of live splits per sequence within the effective SM count. If a row needs more logical tiles, the final split consumes its remaining tiles with the same FP32 rescaling.
- **Cost** — An extra launch and one bounded FP32 record per slot and query head, including padding in the allocation. Short call launch overhead and scratch traffic on batched workloads are the tradeoffs to measure.
- **Depends on** — ⇐ D0.1.
- [VERIFY: ncu-direct] Observe partial and merge launches in order and apply Worked Example geometry. [SYNC: none] The kernel boundary orders the scratch handoff on the same stream. [PHASE: none] Each CTA has one cooperative consumer tile.
- [GATHER: prefetched] The K/V issue order in each producer tile is row bounds, batched page IDs, then K/V loads indexed by that vector. It has no empty-stage wait, pre-warm or asynchronous supply role. The consumer uses the current tile. The merge reads compact scratch records through affine addressing within each row's span.
- **Scratch ABI** — Contiguous FP32 records in slot-major, query-head-major order. Each record has an unnormalized value numerator vector, peak in the base-2 exponent domain, denominator relative to that peak, and stride padding. For tile width `T`, the row's first slot is `floor(kv_indptr[b]/T)+b`, with capacity bounded by `floor(J/T)+B` slots. The merge reads exactly the live records for its row. It rescales each numerator and denominator to a common peak, then normalizes and restores LSE. No record is consumed for an empty row or an unused slot.
- **Live set** — The producer holds one Q/K score tile, then one probability/V weighted-value tile and the FP32 partial state. Release K after scoring and release FP32 weights after obtaining the denominator and converting the MMA operand. The merge holds a bounded record tile and a running FP32 peak, denominator and numerator. The CTA uses compiler-default register allocation. Apply the B200 envelope to generated shared memory, registers and TMEM. Use a single supply stage as an initial value [ESTIMATE, one gathered tile per consumer step]. No measured overlap is assumed.

#### Intermediate consumption-path ledger

| Path | Producer orientation and consumer operand | Ruling and cost | Falsification |
| --- | --- | --- | --- |
| Tiny direct and merge | No MMA result is consumed by another MMA | None | Profile launch roles and check math through the board judge. |
| Grouped direct | Logical token × query-head score accumulator, transformed weights entering the weighted-value dot as token × query-head B. Check the compiler's actual warp ownership at the conversion. | [SOURCE: smem] [INFERRED] Budget a compiler-managed probability layout exchange because the seed shows a layout conversion and the fragment alias is unproved. Its write/read atoms and any operand staging for these dots are compiler-owned. The seed exposes total shared allocation only. Keep this exchange CTA-local. | Inspect lowered IR and shared metadata. A proven warp-local mapping is grounds to revise the inferred exchange and release its budget. Global probability stores break the topology. |
| Split partial | Logical query-head × token score accumulator, transformed weights entering the weighted-value dot as query-head × token A. Check actual warp ownership on the generated tiles. | [SOURCE: smem] [INFERRED] Same probability-exchange budget for the split tile. Its write/read atoms are unmeasured. Additional generated dot operand staging counts against total shared memory. | Inspect lowered IR and shared metadata. If the lowering keeps the exchange local without shared storage, report the basis. Reject resource overflow or global probability materialization. |

The only explicit intermediate buffer is the split record array in global memory. Profile compiler-managed shared traffic if collecting wavefronts. Use bank conflicts to distinguish excess transit due to layout conflicts from repeated copies with clean banks. The seed NCU profile has no comparable wavefront counts.

### D0.4 Grouped-direct probability handoff

- **Action** — Certify how the grouped-direct score accumulator feeds BF16 probabilities into operand B of the weighted-value MMA.
- **Purpose** — Resolve the grouped-direct ledger's inferred exchange and catch duplicate probability staging or scalarized copies with clean banks.
- **Trigger condition** — Once D0.2's grouped-direct kernel launches, trace this handoff on the compiled tree before M0 closes. [ESTIMATE] The candidate topology is a single CTA-local probability landing via a matrix shared store and a direct MMA shared-descriptor read, as observed for the matched workload in Worked Example. The seed's register-fed handoff is the comparison point.
- **Cost** — The shared candidate keeps the BF16 probability tile live in shared memory until the value MMA consumes it and uses TMEM for the value accumulator. Use the default per-CTA shared-memory ceiling and the concurrent shared-memory, register and TMEM limits in §0. Reject a global probability intermediate or a resource overflow. If bank conflicts rise, check the store layout and descriptor swizzle. If wavefronts rise with clean banks, check for scalarized copies, explicit reloads or repeated landings.
- **Depends on** — ⇐ D0.2.
- **Operand-path evidence** — [MEASURED, job 1795759508] The matched seed packs the probability fragment and uses warp shuffles to feed the B registers of the value `HMMA`, with no probability shared exchange in that specialization. [MEASURED, job 1795759565] The current Triton capture lowers it to a CTA-local probability exchange, with an `STSM` matrix write and a descriptor-direct `UTCHMMA` B read. Trace the packed probability values to the store and its address to the consumer's B descriptor so V staging, statistic reduction and the output layout conversion are attributed separately. For each compiled grouped-direct specialization, record the actual probability source and both instruction families if it uses shared memory, with the compiled IR and SASS as report evidence. A register-fed reading must trace the pack or shuffle to the consumer and show zero spills.
- [VERIFY: ncu-derived] On matched, locked GB300 collect `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum` and `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` for the kernel. Use NCU `SourceCounters` to attribute wavefronts to the probability exchange. Use the representative and budgets in Worked Example. Record the descriptor read by its instruction family because the LSU counters cover the matrix store and any explicit shared loads.

### M0 Gate

1. **Entry prerequisite** — Obtain a whole-machine smoke `PROBE PASS` on the candidate tree through the locked runner. Launch the actual DPS entry point at every workload's real shape, synchronize, and cover every delivery kernel and compiled dispatch variant. Smoke checks lowering and launch completion. Submit `M0-gate` as a separate row on that tree.
2. **Whole-group correctness** [VERIFY: correctness] — All card workloads must PASS the unmodified board judge on both outputs. Record the per-tensor results. Run the split path with distinct valid inputs and confirm the output and LSE respond to them, including nonempty rows next to empty rows in the local probe. Constant results across distinct failing checks indicate a scratch continuity issue.
3. **Architecture conformance** [VERIFY: ncu-direct] — Observe one output-writing launch for each direct regime and two launches in partial→merge order for each split regime [ESTIMATE, planned producer/consumer counts]. Use the card NCU command per representative or a one-call profiler probe. Check the measured block/grid and scratch allocation against Worked Example and record generated shared/register/TMEM usage for each specialization within §0. Inspect compiled metadata or probe records for any unintended global intermediate. Cross-compile the exported Triton specializations for SM100 and attach the compiler result.
4. **Mechanism-verification line** [VERIFY: ncu-direct] — On the profiled grouped direct workload, `stall_long_sb` should stay at or below 3.894 in the seed report's ratio units [ESTIMATE, 1.25× the 3.115 median in job 1795757980]. Collect through the card's direct NCU task on matching locked GB300. This catches a regression in the indexed-feed latency account and allows other compiler scheduling to differ. Diagnose a miss against the page-ID issue order and compiled gather, even if elapsed time improves.
5. **Split mechanism-verification line** [VERIFY: correctness] — In a GPU probe with distinct cache pages, permute the pages and remap the indices in tandem. Both direct and split results must still meet the goldens under the card judge. Include a ragged multi-split row with deliberately unequal split peaks and masked tail slots to distinguish correct gather and common-peak merging from contiguous reads or an unweighted merge. Record the probe verdict and the two launch roles. Use the split geometry and compact-slot bound as the analytic anchor when the seed lacks a matching profile.
6. **Grouped-direct handoff mechanism-verification line** [VERIFY: ncu-derived] — On the same grouped-direct representative as the seed capture, require median per-launch `smem_wavefronts_st + smem_wavefronts_ld` at or below the seed-relative Worked Example cap. For a shared probability exchange, use NCU Source Counters to check the summed LSU wavefronts of its identified store and any explicit reload against the Worked Example exchange budget. Use the card's locked command task for these counters. Attach the D0.4 operand-path report for the closing tree and use the standard four-state ruling for any miss.

**Four-state ruling**

| State | Required disposition |
| --- | --- |
| PASS | Record a single line with [MEASURED, job N] evidence for the predicate. Close M0 after its correctness, architecture and mechanism checks are settled. |
| DEFERRED | Requires measured reference reachability in the same envelope, measured nonresponse to local levers with a mechanism explanation, and a named planned receiver with a falsification condition. Correctness and structural items stay binary. M0 is the only phase in this patch, so it has no later receiver. |
| INFEASIBLE | Compare metric by metric with the reference and apply the stop rule in §6. |
| N/A | Use only for a runtime-discovered structural inapplicability. State the observation and reason. |

M0 acceptance has no elapsed-time cutoff. Archive its timings against §0 for the subsequent diagnosis.

## 4. Known dead ends

| Evidence | Disposition |
| --- | --- |
| Iteration zero stopped before any candidate evaluation because the milestone was missing. | No student trajectory exists to price or ban a lever. |
| The supplied seed's specific Gluon short-path lowering failed on the archived B200 board run [MEASURED, prior/baseline-b200.json]. | Exercise the grouped direct path through public Triton on both target toolchains. Treat missing timing activity as a coverage failure. |

## 5. Global correctness / performance gate

- Use `gpu_entry.sh all` and the existing card checks. The fixed judge defaults are `max_atol = 0.01`, `max_rtol = 0.01`, matched ratio at least 0.99 per output, with matching negative infinities accepted [MEASURED, mechanically read from `eval/leaderboard.py` and the frozen workload entries]. The per-element bound is `max_atol + max_rtol * abs(reference)`. The card also checks sanity and rejects NaNs and mismatched infinities.
- Use the board's one-call cold-L2 CUPTI device span, including any inter-kernel gap. Retain both timing windows and require whole-group timing coverage. Report the device geometric mean and official SOL separately. Local GB300 measures directional performance. Official B200 evaluation settles score and compatibility.
- When lowering reports spill or resource overflow, trace it to the live segment before changing dispatch or the tile. When shared wavefronts rise, bank conflicts indicate a layout or vectorization issue. Wavefronts with clean banks indicate excess copies, scalarization or redundant exchanges. For elevated `stall_long_sb`, inspect page-ID batching and dependent load order before changing occupancy.

## 6. Rules

- Deliver independent decisions in dependency order. Sub-steps in the pre-green build get compile and GPU layout-probe checks, recorded as NEUTRAL. After green, each delivery is evaluated once. A clear regression beyond noise cannot become the new foundation. A bundled delivery joins its decision IDs with `+`, states shared resource budgets, and is judged or reverted as one unit. A failed bundle implicates the combination, so isolate members before attributing the fault.
- Submit gate rows on their own. Mount launch-risk mechanisms one at a time with a smoke after each. If the same bundle fails whole-machine twice in a row, unbundle it. A temporary conservative form may be used after that trigger. Record its first change sentence as `[PLACEHOLDER: <decision_id> → <real form>]` and its restoration as `[RESTORED: <decision_id>]`. Resolve the restoration before M0 closes.
- Freeze the entry signature and accepted resource topology at M0. Starting lever values are tunable only in later declared decisions. Mark measured observations with their source and analytic expectations with their basis.
- Allowed sources are the current workspace seed, licensed supplied prior code, in-tree harness and card definitions, and the architecture hardware KB. `prior/SOURCES.json` gives the archived submission an unknown license, so use its design observations and the already-seeded workspace code as the starting point without importing that file's code. Access to protected oracle implementations, other branches and equivalent external source is forbidden. Public material can inform mechanism descriptions, and web code cannot be copied into the milestone, KB or probes. A copied implementation body or protected-source access voids the delivery.
- An INFEASIBLE stop requires a metric-by-metric reference comparison and a meta diagnosis with reachability BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, policy margin]. Evidence that the reference meets a line within the same resource envelope cannot support infeasibility. Limit retries to those that test new evidence.

#### Tightness rules for performance metric lines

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

- [MEASURED, frozen card definition] The 48 workloads use `Hq=32`, `Hkv=4`, `D=128` and page size 1, so eight query heads share one KV head. The exact variable axes are in the card's `group` table.

| Workloads [MEASURED, frozen card] | B | Pages | Index count J |
| --- | ---: | ---: | ---: |
| wl0–wl15 | 1 | 8–9347 | 2–546 |
| wl16–wl31 | 64 | 28831–61535 | 28815–61519 |
| wl32–wl47 | 16 | 1070–32348 | 1020–23079 |

| Path | Worked configuration [ESTIMATE, adapted from the workspace seed] |
| --- | --- |
| Tiny direct | `B=1, J<=4`. One CTA per query head, one warp. Use the next power of two of the token count with a minimum of one. `wl7` exercises this path. |
| Grouped direct | `B=1, 4<J<=128`. One CTA per KV head and half-width V slice, four warps. Token tile is the next power of two, with a minimum of 16. Keep the eight query heads grouped and pad the dot's head extent as required by the toolchain. `wl0` matches the seed's eight-CTA and 128-thread-per-CTA footprint [MEASURED, job 1795757980]. |
| Split partial | Remaining workloads. For `B=1`, start with a 32-token tile and four warps. For `1<B<=16` and `J<256*B`, use a 32-token tile and two warps. For remaining `B<=16), use a 128-token tile and eight warps. For larger batches use a 128-token tile and four warps. Grid has `floor(J/T)+B` slots by four KV heads. |
| Merge | One four-warp CTA per sequence and query head. Use up to 32 records per merge tile with masked tails. Record stride is 136 FP32 elements, with numerator lanes 0–127, peak at 128 and denominator at 129. |

- [ESTIMATE, split ABI accounting] On `wl31`, `floor(61519/128)+64 = 544` allocated slots. The scratch allocation is `544 × 32 × 136 × 4 = 9,469,952` bytes. Even if one row contained the full index list, the split cap would be 148 under the local override and its last split would handle the tail. Persistent execution and clusters are unnecessary for these M0 paths.
- [ESTIMATE, target resource accounting] For the eight-warp split, two resident CTAs allow at most 128 registers/thread before allocation rounding and at most 114 KiB shared memory and 256 TMEM columns per CTA at the per-SM limits. Use actual rounded usage to determine residency. Apply the default shared-memory cap unless the compiler requests opt-in. The local seed's direct registers, shared footprint and NCU results are observations, with the hard limits coming from §0.
- **Gate representatives** — [MEASURED, frozen card metadata] `wl7` covers the tiny path, `wl0` covers the grouped direct path, and `wl1`, `wl32`, `wl33` and `wl31` cover the split producer configurations and merge. Full smoke and correctness use the entire group.
- **Grouped-direct handoff at `wl0`** — [MEASURED, job 1795759508] The locked GB300 seed measured 928 store plus 2,048 load wavefronts per launch, with zero bank conflicts and local sectors. [ESTIMATE, 1.5 × 2,976 seed wavefronts] The kernel-wide ceiling is 4,464 LSU shared wavefronts per launch.
- **Probability exchange at `wl0`** — [MEASURED, jobs 1795759523 and 1795759565] On tree `84b2ffb`, the grouped kernel measured 1,096 store plus 1,928 load wavefronts per launch, with zero bank conflicts and local sectors. The probability store accounts for 64 actual and 64 ideal wavefronts. The value MMA reads that tile through a shared descriptor. [ESTIMATE, eight CTAs × four warps × two ideal wavefronts per warp-level matrix store] Budget 64 LSU wavefronts per launch for one probability landing and its explicit LSU reloads. The representative's SM100 cross-compile emitted the same store and descriptor-read families and reported 6,144 shared bytes and 32 TMEM columns per CTA [MEASURED, SM100 compiler output]. Official B200 runtime and SOL for this path still require board evaluation.
