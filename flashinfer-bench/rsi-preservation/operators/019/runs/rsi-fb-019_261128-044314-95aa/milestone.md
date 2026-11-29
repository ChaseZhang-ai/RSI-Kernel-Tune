# Causal paged MLA prefill milestone

## 0. Problem statement and target

- **Operator** — Destination-passing Triton prefill over a paged KV cache, with causal masking and both attention output and log-sum-exp. The frozen workload group and the numerical reference are in `eval/leaderboard/problem.json`.
- **Timing reference** — Official B200 scoring baseline T_b, device-window geometric mean `1.9569179874 ms` [MEASURED, `arch_baseline.json`]. The reference archive has timings and coverage. Its NCU signature and kernel breakdown are empty. The run has the automatic NCU hook disabled in `loop.toml`.
- **Architecture seed and official objective** — Submission 107558 scored `0.970082` with `38/38` workloads timed [MEASURED, official B200]. The shipped `kernel.py` matches the campaign source SHA-256. The public leader is submission 104795 at `0.998735` [MEASURED, official B200]. Close the official gap with full workload coverage. The device-time target below is the supplied RSI threshold [ESTIMATE, diagnosis], equivalent to about `0.000602×` the measured T_b. It is a separate quantity from SOL.

target_ms: 0.0011783232
target_window: device

- **Equivalence judge** — Frozen SOL-ExecBench check for both outputs across the entire group. Preserve the device and e2e boundaries in `window.toml` and the card's correctness, input, timing and integrity protocols.
- **Hardware specification** — B200 SM100/SM100a, 148 SMs, is the resource ceiling and the scoring device. GB300 SM103 is for launch smoke, correctness, compatibility and diagnostic profiling. Use the supplied dense B200 BF16 peak of 2.25 PFLOP/s [ESTIMATE, hardware input to the diagnosis's floor] and B200-normalized capacity at most 1.0 for each operation, datatype and instruction path. This is a BF16/FP32 operator with no packed INT4, native INT4 or NVFP4 path.
- **Hardware ceilings** — From `prior/HARDWARE.md`, shared memory is 48 KiB per CTA by default, 227 KiB with opt-in, and 228 KiB per SM. Count all buffers and padding. Registers are limited to 65,536 32-bit registers per SM and 255 per thread. Apply at most 64 warps, 2,048 threads and 32 CTAs concurrently per SM, and at most 1,024 threads per CTA. Enforce the cluster limit of 8 CTAs, with up to 16 only with explicit SM100 support and opt-in. Account for all resident TMEM allocations against 512 columns per SM and their allocation granularity. Cap aggregate HBM at 180,000,000,000 bytes including harness, input, output and native allocations, with runtime headroom. Apply the strictest resident limit. Clamp `FK_TARGET_SMS` to the queried device count for split, persistent grid and per-SM planning. Use the queried count when the override is absent, and keep architecture selection portable.

## 1. Problem contract (Math Spec)

| Tensor | Contract |
|---|---|
| `q_nope`, `q_pe` | BF16, token × query head × respective feature dimension |
| `ckv_cache`, `kpe_cache` | BF16, physical page × slot × respective feature dimension. CKV supplies the content keys and values. |
| `qo_indptr`, `kv_indptr`, `kv_indices` | Int32 cumulative query offsets, cumulative KV offsets and logical-to-physical page indices |
| `sm_scale` | FP32 scalar softmax scale from the caller |
| `output`, `lse` | Caller-owned BF16 token × head × CKV feature output and FP32 token × head base-two log-sum-exp |

- For a sequence with query count \(Q\) and key count \(K\), query \(i\) sees the sequence-local keys \(j \le K-Q+i\). Each visible key is looked up via the sequence's logical KV range and its page ID.
- For each query/head and visible key, the logit is the caller's scale times the sum of the content and positional dot products. The output is the softmax-weighted average of the visible CKV values. LSE is the natural log of the sum of exponentiated logits divided by \(\ln 2\).
- Empty query segments have no output rows. Empty KV segments produce zero output and negative-infinite LSE. For any fully masked row within a nonempty KV segment, preserve the definition's masked-row semantics. Validate sequence boundaries, local causal position, odd query tails, page address order and the two outputs.

## 2. Decision DAG + phase order

| Phase | Decision and gate | Goal |
|---|---|---|
| M0 | D0.1 → M0-gate | Admit the shipped seed as the runnable foundation and certify the dispatch on the official workload group. |
| M1 | D1.1 ⇐ D0.1 → M1-gate | Independently test adjacent-query gather sharing within the declared short-route grouping domain. |

- **Evidence** — Use `arch_baseline.json` for the group T_b device-time anchor. Use the shipped 107558 source and its measured launch footprint for dispatch conformance and as the exact A/B control for the short route. No reference stall band is available. Use a GPU launch/gather probe as the observable mechanism check. NCU may supply local diagnostic attribution where accessible.
- **Priority** — The campaign record has no pending trials and the recent variants cover the seed dispatch and wide accumulator. Test short-route gather sharing first. The incomplete 107436 and full 107558 results motivate preserving the four recovered cases and isolating the new short-route variant.

## 3. Decision details

### M0 — Verified dispatch foundation

#### D0.1 Admit the existing destination-passing dispatch

- **Action** — Admit the existing source-matched seed with direct, tiled and split/merge routes selected by input extents. Freeze the route semantics, arithmetic, output contract and split scratch ABI.
- **Purpose** — Establish the coverage-preserving baseline whose launch paths distinguish small KV, short and long tiled prefill, and parallel long prefixes with few queries.
- **Trigger condition** — At the start of the empty ledger, verify the shipped source against the full-coverage official submission and check every dispatch route. Route values are in Worked Example.
- **Cost** — Split prefixes require a second launch and FP32 scratch proportional to query/head rows times partitions. Wide tiles require the feature-major accumulator and the seed's single-buffered value accumulator policy. Record the existing source match as the decision delivery and verify its launches.
- **Depends on** — None.

**Resource-topology contract** [INFERRED, verified seed source `kernel.py`; physical allocations are checked from compiler or launch reports]

| Route | Ownership and data flow | Arithmetic and live set |
|---|---|---|
| Direct | One query/head per CTA with an indexed KV gather and a single output writer. | FP32 reductions and statistics over the gathered BF16 inputs. The direct gather and the query features live within the CTA. |
| Tiled | CTA owns consecutive queries within one sequence and their heads. Q stays with the CTA and KV streams in key tiles. CKV supplies both content scores and values. The short route owns one query in M0. The planned short-route grouping domain admits an adjacent pair for M1 with the same key-tile band, warp count and stage setting. | BF16 dot operands and probabilities, FP32 score/value accumulators and FP32 online softmax state in the seed's base-two domain. The wide value accumulator is feature-major and single-buffered. |
| Split/merge | The split route gives disjoint KV tiles to partitions for a query tile. A subsequent merge alone writes the public outputs. | FP32 partial value vectors and FP32 base-two partial LSE are the complete intermediate ABI. Merge weights each partial vector by its relative row mass. |

- **Inter-kernel continuity** — The wrapper allocates uninitialized device scratch indexed by query/head and then partition, with features contiguous for partial values. The split producer assigns every valid partial slot by ordinary stores, including the zero-mass state for an empty partition. The same-stream merge reads the completed slots. A poison-and-change-input probe can falsify this contract if stale scratch affects a result.
- **MMA consumption-path ledger** — No MMA accumulator passes directly into another MMA as an operand. Tiled score accumulators are query/head × key. Softmax produces a new BF16 probability operand with query/head × key logical orientation for ordinary PV, and key × query/head for the wide feature-major PV contraction. No explicit shared exchange buffer is prescribed by the seed. Record compiler-managed operand staging and the physical access atoms as observations when available.
- **Issue and live-set contract** — Tile indices logically precede the matching cache gather. A consumer depends on the gathered tile for its own iteration. The resident query fragments and online state span the route, while gathered operands, logits and probabilities have tile-local use. The CKV tile stays available through its value use, and the prior probability tile is dead at the next iteration. Use the stage settings in Worked Example as starting values. Inspect compiled smem, TMEM and spill for unexpected replicated staging or cross-tile live ranges. With a spill symptom, first check duplication of the wide accumulator, then check the temporary operands against the compiled B200 budget.
- **Orchestration rulings** — [SYNC: none] The seed declares no separate producer warp role. [GATHER: serial] The current tile's page vector feeds that tile's dependent CKV and KPE gathers. Parallel tile lanes and independent CTAs provide latency coverage [ESTIMATE, ownership and dependency structure]. [PHASE: none] The seed declares no separately staggered consumer warpgroups.
- **Verification** — [VERIFY: correctness] The complete group preserves outputs and split continuity. [VERIFY: ncu-direct] The route launch count and CTA grid distinguish query/head direct, tiled, and split plus merge paths. Read the equivalent launch footprint from the GPU smoke trace when NCU collection is unavailable.

#### M0-gate

- [ ] **Prerequisite** — Obtain a whole-machine smoke certificate for every workload and every selected kernel, with successful lowering and a completed launch. Compare values at the correctness step.
- [ ] **Correctness and conformance** — [VERIFY: correctness] Both outputs pass the frozen judge on the full group, including the four recovered cases. Check that split merge reads fully defined scratch and responds to changed inputs. Verify the launch and allocation footprint against Worked Example and the B200 ceilings, with an SM100 compile/export check.
- [ ] **Mechanism-verification line** — [VERIFY: ncu-direct] Match the seed launch fingerprint: direct and ordinary tiled use a single launch, split/merge uses two launches in order, and the CTA grid agrees with the route's ownership formula. Worked Example gives the expected dispatch and the measured GB300 seed trace. Use a GPU launch trace as the equivalent observable.
- [ ] **Feed verification** — [VERIFY: ncu-direct] If comparable reference NCU data becomes available, check `stall_long_sb` against the measured reference × 1.25 [ESTIMATE, default policy band]. With the supplied archive, verify the feed via a GPU probe with reordered page IDs and a visible versus masked KV boundary [VERIFY: correctness]. The observed outputs and gather trace must track the page permutation and each CTA's causal prefix. The archive supplies no numerical stall anchor.
- [ ] **Timing record** — Record the card's device and e2e readings with their provenance after whole-group correctness. M0 acceptance is smoke, correctness, conformance and mechanism evidence.

### M1 — Adjacent-query KV gather trial

#### D1.1 Share short-route gathers between adjacent queries

- **Action** — Test the declared adjacent-pair grouping on short single-sequence prefixes. Let one CTA own the pair and share a single paged CKV/KPE gather stream across their heads. Preserve each query's causal cutoff and independent output and LSE.
- **Purpose** — Test whether fewer logical KV page-row requests help narrow the measured official gap while preserving full coverage. Submit a distinct candidate against the exact 107558 seed.
- **Trigger condition** — After M0-gate, enable the alternate grouping only for the shape predicate in Worked Example. Base selection on extents and the sequence count. Keep the existing route for other inputs and give an odd tail sole ownership of its remaining query.
- **Cost** — A pair doubles the query/head tile and its FP32 value state while reducing CTA count, which can worsen per-CTA pressure and underfill B200. Keep the seed key bands and starting warps/stages. The proposed route adds no global scratch and uses ordinary CTA scheduling. Bound compiled smem, registers and TMEM within §0 and report the resulting residency. Use the B200-safe bounds in Worked Example on both devices. The gain hypothesis is falsified by unchanged gather counts, incomplete coverage or no improvement in full official B200 SOL.
- **Depends on** — ⇐ D0.1.

- **Orchestration rulings** — [SYNC: none] Cohort sharing remains CTA-local with compiler-managed staging. [GATHER: serial] The same current-tile index dependency feeds one gather for the CTA's union of visible keys. [PHASE: none] Query pairing introduces no independently scheduled consumer warpgroups.

#### M1-gate

- [ ] **Correctness and compatibility** — Check SM100 lowering and compiled resources for both key bands. Run the frozen whole-group judge on GB300. Check both outputs for paired rows, odd tails, ineligible short routes and all four previously failing cases. Use the same card inputs and integrity checks for official evaluation.
- [ ] **Mechanism-verification line** — [VERIFY: correctness] A GPU probe on the exact seed and candidate must show a single shared page-index/CKV/KPE gather stream per paired CTA, with counts matching the expected nominal page-row counts in Worked Example and fewer active starts than the seed. Count actually enabled page rows at the load sites separately for indices, CKV and KPE. Check each query's causal boundary and the singleton tail using the probe verdict. Archive the job and counts. These counts test sharing independently of cache hits and timing.
- [ ] **Official performance** — Require complete coverage and improved full B200 SOL over 107558's `0.970082` [MEASURED, official B200 seed] for promotion. Record the candidate submission ID, score, coverage and any failing workload UUIDs. The final objective remains the public leader's `0.998735` [MEASURED, submission 104795]. Report the device-window geometric mean against the §0 T_b anchor as an RSI reading. Use official B200 for the optimization verdict.
- [ ] **Advisory attribution** — Where profiling is available, record gather load activity, long-scoreboard stalls, occupancy, spill and tensor activity on each paired block-size band. A decrease in logical gather rows can coexist with lower SM participation. Use official eligible-workload readings to investigate that tradeoff once the official result is available.

**Four-state ruling for both gates**

| State | Record |
|---|---|
| PASS | One line with the mechanism or requirement, observed value or verdict, and its [MEASURED, job or submission] evidence. |
| DEFERRED | Applicable performance metric only. Record measured reference reachability within the same resource envelope, measured local nonresponse with a mechanism explanation, and a named receiving milestone and falsification test. Resolve all deferred lines at the last structural gate. |
| INFEASIBLE | Apply §6 with a metric-by-metric reference comparison and the driver's reachability counter-proof. Finalize through the meta diagnosis. |
| N/A | Remove a structurally inapplicable line when its inapplicability is established, and record the basis. |

## 4. Known dead ends

| Scope | Evidence | Consequence |
|---|---|---|
| Current RSI lineage | Iteration 0 stopped `EXHAUSTED` while the milestone was absent. The ledger has no build or evaluation readings [MEASURED, `../../run.log`]. | There is no measured run-local optimization dead end. |
| Earlier official trial | Submission 107436 scored `0.868409`, timed `34/38` and had four `RUNTIME_ERROR` workloads [MEASURED, official B200]. Submission 107558 recovered all four. | Retain the complete seed and explicitly recheck the mapped workload UUIDs in Worked Example. |

## 5. Global correctness / performance gate

- **Correctness** — The frozen SOL-ExecBench judge is binding for the complete group. For both tensors, the card's per-element bound is `0.01 + 0.01 × |reference|`, with a matched ratio of at least `0.99` [MEASURED, frozen judge configuration in `eval/leaderboard.py`]. Matching negative infinities are allowed per the workload tolerance. Apply the judge's finite-value, zero-output and integrity checks.
- **Timing** — Report group geometric means and the device-window basis from the unmodified card. The official B200 T_b archive uses `cupti_kernel_span`. Preserve the KPI distinction between the run's device-ms threshold and official SOL. Check comparable clock and timing basis before attributing a device-window change.
- **Health criteria** — A launch mismatch points to route predicates, sequence-to-CTA mapping or partition bounds. Failed continuity points to scratch addressing, writes or stream ordering. If gather counts fall and local stalls or spill increase, inspect lost CTA parallelism and the enlarged value live set. Compare compiled metadata with §0. Keep local profiling advisory for official promotion.

## 6. Rules

- Run gates as distinct ledger rows. Decision delivery can be sliced or bundled according to the DAG. Build-phase checkpoints record NEUTRAL and use GPU probes for local conformance. After correctness first passes, each delivery gets one whole-machine reading or reuses the same tree's existing reading where the driver permits. Attribute every reported reading to its job or official submission.
- Bundle records join decision IDs with `+`, identify shared resources and record the composited verdict. If the same bundle fails whole-machine twice, unbundle it and smoke-test each high-risk mechanism independently. A temporary conservative form after that trigger requires a `[PLACEHOLDER: decision → real form]` entry and a corresponding `[RESTORED: decision]` before closing. Mount newly introduced high-risk launch features one at a time with a smoke for each.
- Use [MEASURED] with a source for observations and [ESTIMATE] with a derivation for hypotheses. The official B200 result controls candidate ranking and promotion. Hold the best complete official seed while a correct independent trial is pending, and give the coordinator the distinct trial and its evidence.
- **Anti-plagiarism** — Allowed reading includes the shipped seed, the card and approved prior metadata, `hw_kb/triton/` and public technical material. Reading the ORACLE or other disallowed reference and competitor implementation paths is forbidden. Reuse the on-tree seed directly. Any additional source reuse from `prior/` requires a permitting licence. The current prior source manifest records an unknown licence. Public code copying is forbidden in the milestone, KB and probes. Certify public-source mechanisms in the GPU KB workflow when introduced as a KB tactic. Reject copied optimized bodies or a delivery violating the card integrity guard.
- **INFEASIBLE** — Compare each missed metric with the measured reference and give the reachability counter-proof. A measured reference pass within the same resources defeats the claim. Only a meta diagnosis of INFEASIBLE with BLOCKED reachability and `floor_opt > 1.20 × target` [ESTIMATE, driver disproof rule] stops the loop. The supplied floor is OPEN.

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
> end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can
> be estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
> this step before freezing, rather than letting it through and freezing.
> **Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
> implementation" cannot be told apart from "the concept is useless at this shape", so no forced
> judgment — just A/B and accept the result.
>
> Correctness lines and structural completion items are not subject to tightness tiers — rigid /
> binary throughout, with no relaxed version and no deferral.

## Worked Example

- **Card dimensions** — 16 query heads, CKV width 512, KPE width 64 and page size 1 [MEASURED, frozen ABI in `eval/leaderboard/problem.json`]. Let `Q` be total queries, `K` the number of KV indices, and `B` the sequence count. The group has 38 workloads [MEASURED, card and official B200 coverage].
- **Seed identity** — `c18c0fe162bb24f1da478c2b351a623b9fe3983f6514824e119b34804eeed0c0` [MEASURED, SHA-256 of `kernel.py`, equal to `prior/B200_CAMPAIGN.json` entry 107558].
- **Seed dispatch** — Values transcribed from the source-matched seed [INFERRED, `kernel.py`]. Read the rows in precedence order. The launch count and grid are exact expected fingerprints [ESTIMATE, derived from these parameters].

| Route predicate | Query/head rows × keys | Warps / starting stages | Launch grid |
|---|---|---|---|
| `Q = 0` | — | — | No launch |
| `K ≤ 16` | `1 × max(4, next_pow2(K))` | `4 / 1` | `(Q, 16)` |
| `Q ≤ 128` and `K > 256` | `16 × 32`, then per-head merge | `4 / 1` each | `(Q, P)`, then `(Q, 16)` |
| Remaining `Q ≤ 128` | `16 × clamp(next_pow2(K), 32, 128)` | `4 / 1` for a 32-key tile, `8 / 1` for 64 or 128 | `(Q,)` |
| `128 < Q < 512` | `32 × 32` | `4 / 2` | `(ceil(Q / 2) + B − 1,)` |
| `Q ≥ 512` | `64 × 64` | `8 / 2` | `(ceil(Q / 4) + B − 1,)` |

- **Seed smoke observations** — [MEASURED, patch-step GB300 launch trace, frozen card input generator, `FK_TARGET_SMS=148`] All 38 workloads launched and completed. On the split case `wl16`, the producer grid was `(22, 32)` and the merge grid was `(22, 16)`. Short-route shared allocation was 83,968, 149,504 and 215,040 bytes across its three key bands. Wide shared allocation was 221,736 bytes with 512 TMEM columns. These are local observations. Recheck the resource envelope when compiling the SM100 path or changing a specialization.
- **Split workspace** — `P = min(32, next_pow2(max(2, ceil(4 × target_sms / Q))))` [INFERRED, seed]. Allocate FP32 elements for `Q × 16 × P` rows of 512 features plus one LSE per row. The dispatch cap gives at most 134,479,872 bytes of split scratch [ESTIMATE, conservative product of the query and partition caps, head count, row width and element bytes].
- **Pair trial** — Enable only when `B = 1`, `2 ≤ Q ≤ K`, `16 < K ≤ 64` [ESTIMATE, proposed guard contained within the seed short route]. Use `32 × 32` with 4 warps or `32 × 64` with 8 warps, keeping 1 stage and `ceil(Q / 2)` CTAs [ESTIMATE, proposed starting values constrained by the seed bands]. Use at most the opt-in CTA smem ceiling and the per-SM register and TMEM ceilings in §0. Require at least one legal resident CTA, account for all simultaneously resident CTAs, and check for spilling. The FP32 logical value accumulator grows from 32 KiB to 64 KiB per CTA [ESTIMATE, rows × CKV width × FP32 size]. Compiler metadata determines physical allocation. The grid begins below 148 CTAs on each eligible workload even before pairing [ESTIMATE, card extents and grid formula].
- **Pair compile preflight** — The existing tiled kernel lowered for SM100 at both proposed starting configurations [MEASURED, patch-step offline Triton compile]. The 32-key and 64-key variants report 102,400 and 167,936 bytes of CTA shared memory respectively, with zero TMEM columns in both. Both require opt-in shared memory. Shared memory alone caps residency at two and one CTAs per SM, respectively [ESTIMATE, §0 SM budget divided by per-CTA allocation]. The routed trial still needs GPU correctness, load-site measurement and official B200 evaluation.
- **Logical gather accounting** — For a single sequence, count a page row once per loading CTA at each of the page-index, CKV and KPE load sites. The seed count is the sum of `K − Q + i + 1` across all queries. The paired count sums the later query's visible prefix length per pair, with its own prefix for a singleton tail. Sensitivity is to page rows requested by these CTA-local loads. Hardware transactions and cache hits are measured separately.

| Eligible workload | Queries / keys [MEASURED, card] | Seed → paired CTAs [ESTIMATE] | Seed → paired page rows per stream [ESTIMATE] |
|---|---:|---:|---:|
| wl0 | 33 / 34 | 33 → 17 | 594 → 322 |
| wl2 | 17 / 19 | 17 → 9 | 187 → 107 |
| wl13 | 29 / 34 | 29 → 15 | 580 → 314 |
| wl17 | 15 / 18 | 15 → 8 | 165 → 95 |
| wl26 | 43 / 46 | 43 → 22 | 1075 → 571 |
| wl29 | 58 / 60 | 58 → 29 | 1827 → 928 |

| 107436 recovery regression case | Workload UUID [MEASURED, official B200 campaign and card] | Seed route [INFERRED, source and card] |
|---|---|---|
| wl0 | `55b51e96-eecc-4dc9-814a-0f1301b2951e` | Short, 64-key band |
| wl17 | `cb60b649-f5da-49a7-b21e-0b9022bf9ff1` | Short, 32-key band |
| wl21 | `4eeb9b51-ce9b-40a3-9f8f-2604fed79629` | Medium tiled |
| wl23 | `9722a8a5-542e-4b96-b962-7ae93eb259ac` | Short, 128-key band |
