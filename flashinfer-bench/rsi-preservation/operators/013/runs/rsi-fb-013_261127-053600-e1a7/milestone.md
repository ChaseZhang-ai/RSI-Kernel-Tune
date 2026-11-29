# rsi-fb-013 milestone

## 0. Problem statement and target

- **Operator** — Batched grouped-query decode over a paged BF16 KV cache. The DPS entry in `kernel.py` writes both the attention result and the base-two log-sum-exp. The card defines the complete workload group and its locked clocks. The shape table is in Worked Example.
- **Reference and judge** — `eval/leaderboard/problem.json` supplies the eager FP32 definition for correctness and the official B200 SOL-ExecBench `T_b` readings for performance. `bash gpu_entry.sh all` runs the unchanged card judge and timer. `bash gpu_entry.sh ncu` profiles the representative workload through `eval/ncu_run.py` when NCU is available. `window.toml` defines the timed call boundary.
- **Target** — Match the geometric mean of the card's per-workload `T_SOL` values on the device window. The configured target is an [ESTIMATE] derived in Worked Example. The official optimization objective is the mean of the per-workload SOL scores from complete B200 evaluation.

target_window: device
target_ms: 0.0011229168

- **Hardware** — [MEASURED, run inputs] B200 SM100 is the grading target with 148 SMs. Local GB300 SM103 has 152 SMs and supplies directional evidence at the card lock of 1500 MHz SM / 3996 MHz memory. [ESTIMATE, supplied B200 profile] Use 8 TB/s peak HBM and 5 TeraExp/s peak SFU throughput for B200 estimates.
- **Resource ceilings** — [ESTIMATE, supplied B200 limits] Shared memory is at most 48 KiB static/default or 227 KiB with opt-in per CTA, and 228 KiB per SM. Count compiler staging, padding, and simultaneously resident CTAs. Respect 65,536 32-bit registers, 64 warps, 2,048 threads, and 32 CTAs per SM, with at most 255 registers per thread and 1,024 threads per CTA. Include all resident compiler-managed TMEM at its allocation granularity within 512 columns per SM. Use single-CTA clusters for this seed. Keep total device allocations, including harness and native allocations, below the 180,000,000,000-byte budget with runtime headroom. Compute residency using the tightest effective limit. Apply the effective SM count to scheduling-dependent split selection, persistent grids and per-SM allocation. The effective count is the queried device count clamped by `FK_TARGET_SMS` when set (148 locally [MEASURED, run inputs]). Use runtime device capability for compilation and check the exported source for SM100.

## 1. Problem contract (Math Spec)

`run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse)` writes the supplied destinations. Axis sizes are specified in Worked Example.

| Tensor | Logical layout | Dtype |
|---|---|---|
| `q`, `output` | [sequence, query head, feature] | BF16 |
| `k_cache`, `v_cache` | [page, page offset, KV head, feature] | BF16 |
| `kv_indptr` | [sequence boundary], starts at zero and ends at the index-list length | INT32 |
| `kv_indices` | [logical token position] containing physical page IDs | INT32 |
| `sm_scale` | scalar | FP32 |
| `lse` | [sequence, query head] | FP32 |

For sequence b, the covered tokens are the half-open index interval from `kv_indptr[b]` to `kv_indptr[b+1]`. Each query head h uses KV head floor(h / group_size), where group_size is the ratio of query heads to KV heads. For a covered token t, let sₜ be the dot product of its gathered key with q[b,h], times `sm_scale`, and let vₜ be its gathered value. For a nonempty interval,

- output[b,h] = Σₜ exp(sₜ − m) vₜ / Σₜ exp(sₜ − m), where m = maxₜ sₜ.
- lse[b,h] = (m + ln(Σₜ exp(sₜ − m))) / ln(2). The max shift cancels in the normalized result and is restored in the log-sum-exp.

An empty interval yields a zero output vector and negative-infinity LSE. Page IDs can be indirect or repeated. Each logical token contributes according to its position in the interval. Tail masks must protect both index and KV loads.

## 2. Decision DAG + phase order

| Phase | Order | Delivery |
|---|---|---|
| M0 | D0.1 → D0.2 → M0-gate | Certify the supplied Triton seed across the complete card and record its grouped-decode schedule and live-set contract. |

- **Scoring baseline** — [MEASURED, `arch_baseline.json`] 0.11801623728505178 ms B200 device `T_b` geomean over the complete group using `cupti_kernel_span`. The architecture archive contains no B200 NCU reading.
- **Architecture baseline** — [MEASURED, job 1795757980] The local NCU preflight profiles the supplied seed on the representative workload. It records repeated launches of a single decode kernel group with the block and grid sizes in Worked Example. The median raw NCU `stall_long_sb` ratio is 3.57, the observed range is 3.27–3.97, and local load/store sectors are zero. This is the like-for-like GB300 baseline for M0's footprint and feed checks.
- **Seed provenance** — `kernel.py` matches the supplied `prior/submission.py`. Use the existing tree as the starting point. `prior/SOURCES.json` lists the prior source's licence as unknown.

## 3. Decision details

### D0.1 Deliver the runnable paged decode foundation

- **Action** — Validate the existing Triton DPS decode, preserving short-row direct writes and grouped streaming decode with a stable merge when a row is split. Use the seed's starting configuration in Worked Example. Exercise it through the card entry at real shapes and repair any correctness, launch, timing-coverage, or B200 resource violation found.
- **Purpose** — Preserve a single launch for short rows while reusing gathered K/V among query heads in a group and bounding each CTA's share of long rows.
- **Trigger condition** — The status ledger has no correctness-qualified student checkpoint. Select this decision at iteration entry and certify the supplied architecture before submitting the gate.
- **Cost** — The direct path keeps its query and attention state local to one CTA. The split path incurs FP32 partial-vector and LSE traffic plus a merge launch. The representative profile shows a register-limited launch at its measured footprint. Worked Example gives the footprint, scratch budget and B200 throughput estimates.
- **Depends on** — None.

**Topology and build self-check** [VERIFY: ncu-direct]

| Regime | CTA ownership and data path | Intermediate consumption |
|---|---|---|
| Tiny one-row request | One warp owns one query head. The warp gathers only the row's valid page positions, reduces in FP32 and writes both DPS outputs directly. | Score, normalizer and weighted value state stay local. |
| Other one-row requests | Each CTA owns a query-head subgroup of a single KV head and a contiguous logical token interval. Q stays CTA-local across the interval. Direct mode writes DPS outputs. Split mode emits one normalized FP32 value vector and a base-two FP32 LSE per head and split. | Page IDs are shared logically between the K and V loads. The split merge consumes its own row's partials from global scratch. |
| Batched grouped request | A CTA owns a KV-head group and a token chunk clipped to its sequence. Sequence boundaries remain device data. Each chunk writes the same partial contract and the merge owns the final output heads. | The merge consumes only initialized partial slots for its sequence. Empty partials contribute zero weight and a fully empty row uses the contract in §1. |

- [SYNC: none] [PHASE: none] M0 uses a single cooperative CTA role per tile, with compiler-managed operand packing and reductions. Producer and merge communicate through global partials with a runtime dependency that makes each partial visible before use. There is no custom cross-warpgroup supply pipeline or shared exchange ABI.
- [GATHER: serial] Issue order within a tile is page indices, then indexed K/V addresses and operands. This dependence is carried by a tile-wide cooperative load. Independent CTAs provide cover while other tiles wait. Check the stall signature against the seed. For small grids with limited CTA cover, the usable launch count is part of the mechanism evidence.
- **Consumption-path ledger** — Query and K/V tiles feed the CTA-local score and value contractions through Triton's compiler-managed dot layout. Softmax scale, maxima, sums and numerator accumulators use FP32, with BF16 operands on the grouped tensor-core path and FP32 reduction on the tiny path. The score tile ends at max/sum and weight formation. Retain the rescaled running state and the current tile's weights into the value contraction. Release the old tile's K/V and scores before advancing. The normalized partial vector and base-two LSE are the only cross-CTA reduction state. The representative launch resource reading is the initial envelope, with no prescribed compiler register allocation, MMA operand-source promise, or manual shared-buffer layout.
- **Split ABI** — Merge finite partials using weights proportional to the exponential of their LSE difference from the maximum partial LSE, in base two. Sum the weights once to normalize the merged vector and restore the maximum to the final LSE. Detect the all-empty case before subtracting the maximum. Verify that active and masked split slots cover each sequence exactly once, including tails and sequences adjacent in the packed index list.
- **Build self-check** — Request a GPU probe on the delivery tree. Call the real DPS entry with the card's inputs for each populated dispatch configuration, synchronize each call, and record a non-numerical smoke verdict with the branch and launched kernel groups. Inspect compiled registers, spill, shared memory and, where exposed, TMEM before benchmarking. If the seed already satisfies the decision, record D0.1 with the probe evidence on that tree. Mount any newly needed high-risk runtime mechanisms individually with smoke coverage.

### D0.2 Certify the grouped-decode schedule and live set for D0.1

- **Action** — Record and verify the compiled single-tile and streaming schedules on the qualified tree using the segment contract and caps below.
- **Purpose** — Preserve the dependency order of online normalization and the next-tile supply overlap while bounding temporary register lifetimes.
- **Trigger condition** — D0.1 has a passing smoke or a correctness-qualified delivery, and the grouped-decode schedule and live-set evidence is absent from the M0 ledger.
- **Cost** — Streaming overlaps next-tile address and copy state with the active value contraction. The GPU probe captures each grouped launch specialization and bills that coexistence in registers. A qualified tree that passes can deliver the probe evidence as a notes-only record.
- **Depends on** — ⇐ D0.1.

[SYNC: none] [PHASE: none] [GATHER: serial] The cooperative CTA retains the index-to-address dependency for each tile. Streaming hides part of that dependency under the preceding tile's value work.

**Schedule and allowed coexistence** [MEASURED, locked GB300 replay in Worked Example]. Tile *i* is the tile being consumed. Both dot chains lower to warp-synchronous BF16 MMA with FP32 accumulators. Dependent consumers observe their input fragments through warp instruction dependencies and the compiler's cooperative staging barriers. The readout establishes static issue order and copy handoffs.

| Segment | Sequence, overlap and applicable wait target | Fragments allowed to coexist |
|---|---|---|
| Gather and stage | Single-tile variants stage Q and the current tile's indexed K/V before score consumption. Streaming primes the first tile in the prologue. Before scoring tile *i*, wait for its committed K/V copies. The prologue issued them on entry and trip *i−1* issued them in steady state. | Q, current page IDs, masks and addressing, current K/V staging, running row maxima, sums and numerator when carried. |
| Score | The score MMA consumes Q and K for tile *i*. Its operand reads follow readiness for that tile. Mask or scale work on an available score fragment can issue among independent score MMA instructions. | Q, current K operand fragments, staged V, current score accumulators, carry and tile scalars. |
| Normalize and pack | Row max, exponentials and sum consume completed score fragments for tile *i*. The FP32 weights feed the row sum and the packed weights supply the value operand. The running numerator is rescaled before each dependent value accumulation. There is no asynchronous MMA wait in this handoff. | Current scores, row maxima, sums and rescale factors, running numerator, staged V and the weights being packed. End each score's live range after its last normalization use and each FP32 weight's live range after its last reduction or pack use. Keep the packed weights through value consumption. |
| Value | The value MMA consumes packed weights and V for tile *i*. Single-tile variants proceed to finalization. In streaming variants the value segment continues into refill once the next page-index loads issue. | Packed weights, current V operand fragments, the rescaling factor where needed, the running numerator and row statistics, and resident Q if reused. |
| Refill while completing value | Streaming issues page-index loads for tile *i+1* before the last value MMA of tile *i* issues. Indexed K/V copies for *i+1* follow their page IDs. Copy issue can straddle the tail of the value contraction. Commit those copies in trip *i* and wait for them at the next consumer entry. Release tile *i*'s K, V and weights after their last use. | The tail of the current value operands and running state, next page IDs, masks, addresses and staged K/V for the next tile. |
| Finalize and store | Consume the completed numerator and row statistics after the last value contraction. The streaming exit drains its last issued copy groups, including any masked lookahead, before releasing staging. Single-tile variants have no async copy wait. | Final numerator, row maxima and sums, normalization and LSE scalars, and output or partial-store addresses. |

- **Working-set cap** — Use the per-segment non-accumulator upper bounds in Worked Example. Count packed operands, page and address temporaries, row statistics, and elementwise or conversion temporaries in 32-bit register words per thread. The bounds conservatively include the live accumulator words observed in the GB300 and offline SM100 disassemblies. Count simultaneous accumulator and non-accumulator use against §0's hardware envelope.
- **Spill yield ladder** — First release dead score or FP32 weight fragments at their last consumer. Next shorten page-address and operand-packing lifetimes within the same order and reproduce the probe. Persistent local-memory spill or a segment over its cap falsifies the budget on that tree. Return the offending segment, competing fragments and measured resource use to meta. [ESTIMATE] An alternative issue order or additional live tile is a candidate for a separately priced reopen.
- **Build self-check** [VERIFY: correctness] — Request a GPU probe on the delivery tree that captures the launched grouped-decode cubins on real card inputs. Attach the measured issue and wait-target reading, segment peaks and compiled spill status for each populated grouped configuration. For streaming, follow the prologue, loop backedge and exit so the readout distinguishes a previous trip's copy from one first issued at its consumer. Check target SM100 compilation under §0 and record whether the lowering retains the same dependency order.

### M0 Gate

- [ ] [VERIFY: correctness] **Entry prerequisite** — Attach a passing whole-machine smoke probe on the gate tree. Every kernel in each populated dispatch configuration must lower and complete on real card inputs.
- [ ] [VERIFY: correctness] Run the full-card `M0-gate` separately. Both DPS outputs must pass the card checks on every official workload. The locked device-window report must contain a positive finite timing for each official workload and a complete-group aggregate.
- [ ] [VERIFY: ncu-direct] **Mechanism-verification line** — Match the single direct decode launch on the representative workload to the measured seed footprint in Worked Example [MEASURED, job 1795757980]. If NCU collection is unavailable, use GPU activity to count launches and the launch configuration to check block and grid. On split-path smoke inputs, observe a decode launch followed by a merge launch [ESTIMATE, seed topology]. The full correctness check verifies the resulting handoff. Extra gather or logits kernels falsify the intended launch topology.
- [ ] [VERIFY: ncu-direct] **Gather mechanism** — On the representative direct launch, the raw NCU `stall_long_sb` ratio must be ≤ 4.4625 [ESTIMATE, seed median × 1.25 from job 1795757980]. The band catches a substantially longer index-to-operand dependency and admits the observed seed variation. If the driver cannot collect the stall counter, use the supported GPU probe to confirm page dependence by changing valid page IDs and independently checking both outputs against the card definition. Report the verdict and mark the stall metric unavailable.
- [ ] [VERIFY: ncu-direct] Enforce the §0 resource ceilings. The representative direct path should retain zero `spill_ld_sectors` [MEASURED, job 1795757980]. On other paths record compiled resource metadata where available. Attribute any spill to the live set before closing.
- [ ] [VERIFY: correctness] **Grouped schedule mechanism-verification line** — Attach a passing D0.2 GPU probe verdict on the gate tree. Require the measured copy/wait relationships and per-segment caps in Worked Example, with zero spill on the grouped specializations. A missing next-tile issue window, a wait on the wrong tile, or a live-set cap miss fails this line.
- [ ] [VERIFY: ncu-direct] **Grouped tensor activity** — Apply the reference-derived `tensor_pct` lower bound in Worked Example when NCU is available on the comparable direct launch. The band catches a loss of tensor-core activity and admits normal variation. Use the grouped-schedule probe verdict above when the counter is unavailable.
- [ ] Record full-group performance against §2's archived device reference and the target in §0. M0 closes on correctness, runnable coverage and mechanism evidence. The target governs the overall stop.

**Per-line ruling**

| State | Required evidence or action |
|---|---|
| PASS | Attach the measured verdict and job for the applicable passing line. |
| N/A | Record structural inapplicability discovered at runtime and remove that row. Use the stated alternate observation when the counter alone is unavailable. |
| DEFERRED | Require reachability evidence in a comparable resource envelope, measured nonresponse to local levers, and a named later gate with a falsifiable receiving mechanism. Record travel and resolve at the receiving gate. Correctness and structural completion are mandatory at M0, and this graph currently has no later gate. |
| INFEASIBLE | Give a metric-by-metric comparison and a supported lower bound under §6, then hand the evidence to meta. |

If performance reaches the overall target while an applicable mechanism misses, attribute the measured gain and resolve the mechanism line before closing M0.

## 4. Known dead ends

- No student trajectory exists yet. [MEASURED, `run.log` and `student/status.jsonl`] Iteration 0 stopped before evaluation because the milestone was absent. The run has no student correctness result, latency, or measured optimization dead end.
- [MEASURED, `prior/baseline-b200.json`] The packaged submission had incomplete official timings and supplies a coverage risk to check. The archive establishes missing timing activity on both direct and split regimes and leaves the cause open.

## 5. Global correctness / performance gate

- **Correctness** — Use the board definition and `eval/leaderboard.py`. The configured SOL-ExecBench judge uses [ESTIMATE, fixed card settings] seed 200 and 10 fresh rounds. Apply the card's tolerance per output per round. The bound is |δ| ≤ 0.01 + 0.01 |ref| with a matched fraction ≥ 0.99 [ESTIMATE, fixed card settings]. The card permits matching negative infinities. Preserve its shape, dtype, nonfinite, and all-zero sanity checks.
- **Timing** — Preserve the card's [ESTIMATE, fixed card settings] 10 warmups and 50 samples with the last correctness round's inputs, freshly shifted input buffers, preallocated DPS outputs, and cold L2. The `device` gate uses the per-call GPU activity span, including in-call GPU memory activities and gaps between kernels, then the geomean of the workload medians. Keep the scope, lock, `cupti_kernel_span` basis and timer provenance from the card. Scoped timings serve as diagnostics. A missing timing activity requires investigation and a complete rerun before comparison.
- **Health checks** — A launch-count miss points to dispatch/split ownership or unexpected materialization. A feed-stall miss on the comparable representative launch points first to page-index dependencies. Spill points first to the live overlap of score, Q, weights and running output state. A failed resource ceiling requires a corrected build. Report latency per workload and complete-group latency and SOL. Use same-job paired B300 readings for build comparisons when comparing alternatives. The official B200 run settles score and deployment eligibility.

## 6. Rules

- Deliver at the smallest useful granularity. Before first green, use compile and GPU probe self-checks and record build deliveries as NEUTRAL. Submit `M0-gate` alone after the smoke certificate. Freeze the signature and resource topology at M0 closure. The stage settings in Worked Example are starting values for a future measured decision.
- After green, measure each code commit, label the source, and revert clear regressions beyond measurement noise. For bundles, join the decision IDs with `+`, record the shared resource budgets and keep attribution at the bundle level until separately measured. If the same bundle fails whole-machine twice, unbundle before retrying. Record any applicable fallback and restoration with the driver's placeholder ledger.
- Evidence uses `[MEASURED, job or artifact]` for observed readings and `[ESTIMATE]` for assumptions, calculations, configured thresholds and hardware-envelope values. Report raw counters with the workload and timing window.
- Allowed material includes the card contract and harness, the checked-in seed, `prior/` and its provenance records, and the run's Triton SM100 hardware KB. Use the prior as architectural evidence and require a permitting licence before importing additional code. Exclude sealed reference payloads, keys and oracle source from student work. Reject copied online code and oracle implementation bodies from milestone, probe and KB. Use original mechanism descriptions and GPU certification for any hardware-interface example. Preserve card inputs, evaluation and timing.
- A proven gate limit goes to meta with a metric-by-metric comparison and an optimistic lower bound. An INFEASIBLE stop requires meta's `cause_class: INFEASIBLE` and BLOCKED reachability with `floor_opt > target × 1.20` [ESTIMATE, policy threshold].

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

**Fixed contract** [ESTIMATE, card-declared values] 32 query heads, 8 KV heads, 4 query heads per KV head, width 128, page size 1, indptr length B+1 and scale 0.0883883461356163. Full acceptance covers the card's exact 48 workload entries. The table summarizes their frozen axes.

| Workloads | Batch B | Number of allocated pages | Number of logical page indices I |
|---|---:|---:|---:|
| wl0–wl15 | 1 | 11–9,341 | 2–547 |
| wl16–wl31 | 16 | 1,069–81,390 | 1,034–20,911 |
| wl32–wl47 | 64 | 60,071–68,237 | 50,902–58,966 |

**D0.1 starting values** [ESTIMATE, transcribed from the supplied seed]. Stage counts are starting knobs. Kernel grids count ordinary work items, and waves are evaluated against the effective SM count.

| Dispatch predicate within this card | Live query heads per decode CTA | Tokens per tile / chunk | Split capacity or slot domain | Decode warps / stages | Example smoke workload |
|---|---:|---|---|---|---|
| B = 1, I ≤ 4 | 1 | next power of two of max(1, I) | Direct | 1 / compiler default | wl3 |
| B = 1, 4 < I ≤ 128 | 2 | max(16, next power of two of I) | Direct | 4 / 1 | wl11, wl1, wl0 (16-, 64-, 128-token tiles) |
| B = 1, 128 < I ≤ 512 | 2 | 64 | 8 splits, minimum chunk 64 tokens | 4 / 2 | wl5 |
| B = 1, I > 512 | 4 | 64 | 12 splits, minimum chunk 32 tokens | 4 / 2 | wl6 |
| B = 16, I ≤ 281B | 4 | 64 / 64 | floor(I / chunk) + B packed slots | 4 / 1 | wl16 |
| B = 16, 281B < I ≤ 1024B | 4 | 32 / 128 | floor(I / chunk) + B packed slots | 2 / 2 | wl20 |
| B = 16, I > 1024B or B = 64 | 4 | 64 / 256 | floor(I / chunk) + B packed slots | 4 / 2 | wl24, wl46 |

- **ABI and footprint** — [ESTIMATE, seed and B200 limits] Clamp the nominal one-row split capacities to the effective SM count before launch. Packed slots index the complete logical work domain and can span multiple ordinary CTA waves. The split merge groups 2 heads per CTA and the packed merge groups 4 heads per CTA with a 16-slot tile, both with 2 warps. Each global partial holds a 128-element FP32 vector and one FP32 LSE. The largest packed partial allocation is 4,854,528 bytes and the largest combined input K/V allocation is 333,373,440 bytes. Include actual peak scratch, native and harness allocations in the HBM budget.
- **Representative launch** — [MEASURED, job 1795757980] wl0 has a 16-CTA grid and 128 threads per CTA. The seed uses 40,960 dynamic shared bytes and zero static shared bytes per CTA. The observed allocation is 206 registers per thread and zero spill load/store sectors. [ESTIMATE] Those resource counts limit the launch to at most 2 resident CTAs per B200 SM before any additional compiler constraints. Match the grid/block decomposition at M0, and report candidate allocation as evidence under the §0 ceilings.
- **Target derivation** — [MEASURED, `arch_baseline.json` and card] geomean(`group[*].sol_board.t_b_ms`) = 0.11801623728505178 ms. [ESTIMATE, same 48 card entries] geomean(`group[*].sol_board.t_sol_ms`) = 0.0011229167624029928 ms, which rounds to the configured 0.0011229168 ms in `task/task.toml` and the governor ledger. That is about 0.9515% of the full-group reference latency, or 105.10× reference speedup. This is a board-normalizer-derived objective on the device window. Reachability is OPEN pending a qualified student result or hardware lower-bound evidence.
- **B200 priorities for M0** — [ESTIMATE, card counts and supplied B200 HBM peak] The wl46 grouped path requests about 241.5 MB of K/V for one read per listed position, about 30.19 µs at peak HBM under a full cold-fetch assumption. Measured cache reuse, repeated page IDs or amplified traffic would change that estimate. The wl0 and wl3 payloads under the same assumption are about 299 kB and 8 kB respectively, so verify launch coverage and count first on the short paths and report gather stalls on wl0. Pair local readings if a repair changes either regime. The relative costs of SFU work and launch gaps still require official B200 evidence.
- **Official comparison** — [MEASURED, `prior/baseline-b200.json`] The strongest public result in the supplied snapshot scored 0.979799 (submission 102864). The packaged seed's standalone evaluation timed 45 of 48 workloads and has no correctness-qualified SOL score. The collection child is also marked incorrect. Local M0 establishes the first usable comparison point. Official full-workload evaluation is required to compare with the public result.

**D0.2 grouped schedule and register evidence** [MEASURED, locked GB300 replay of tree `6236af1c74b0`, 2026-11-27, using the card runner and `notes/d0_1_smoke.py`]. All 48 real workloads completed. The replay captured the nine distinct grouped-decode cubins and reported zero compiled spill for each. The per-segment readings below are peak live general-purpose register words per thread from `nvdisasm` liveness on the launched cubins. [ESTIMATE] Use the larger of the GB300 reading in this table and the corresponding offline SM100 reading below as the segment's non-accumulator cap. These full counts include accumulator words and upper-bound the non-accumulator subset without assuming a fixed allocation.

| Grouped specialization (example workload) | Gather and stage | Score | Normalize and pack | Value before refill or exit | Refill through backedge | Finalize and store |
|---|---:|---:|---:|---:|---:|---:|
| Direct (wl0) | 198 | 152 | 105 | 112 | N/A | 41 |
| Direct (wl1) | 114 | 104 | 87 | 92 | N/A | 40 |
| One-row split (wl5) | 62 | 66 | 70 | 74 | 74 | 38 |
| One-row split (wl6) | 64 | 68 | 68 | 68 | 74 | 39 |
| Direct (wl11) | 69 | 69 | 59 | 59 | N/A | 39 |
| Packed single-tile (wl16) | 78 | 64 | 66 | 67 | N/A | 42 |
| Packed streaming (wl20) | 91 | 95 | 99 | 99 | 101 | 53 |
| Packed streaming (wl24) | 64 | 68 | 72 | 76 | 78 | 36 |
| Packed streaming (wl32) | 64 | 68 | 72 | 76 | 77 | 37 |

- **Segment boundaries** — In the captured disassembly, map the first and last score MMA and first value MMA using their source locations. Gather and stage ends at the first score MMA. Normalize and pack is billed from after the last score MMA to before the first value MMA. Bill the streaming refill from the first next-tile page-index load through the backedge, including the remaining value instructions. Bill finalization after the backedge or, when it is absent, after the last value MMA.
- **Wait and overlap readout** — [MEASURED, same replay] Streaming fills one tile in the prologue and commits its K and V copies before entering the loop. The top-of-loop `DEPBAR.LE SB0, 0x0` waits for those groups or for the groups issued on the previous trip. The exit drain also reads depth zero. In wl5 the next K and V copy issues both begin before the last value MMA issues. In wl24 and wl32 the next K copies start before that MMA and the V copies start after it. In wl6 and wl20 the next page-index loads interleave with value work and the K/V copy issues follow it. The direct and packed single-tile variants have no async copy groups. In wl0 some score-mask instructions issue before the last score MMA. Row normalization and packing still follow their own input dependencies.
- **Offline SM100 cross-check** — [MEASURED, same replay's nine Triton IR specializations compiled for SM100] Both MMA chains retain the same copy-wait ordering and relative index/K/V issue windows. The normalize-and-pack peaks on wl0 and wl1 are 108 and 90 words, and the value-before-refill peak on wl6 is 70. The wl11 finalization peak is 38. All other segment peaks match the GB300 reading. No local load/store instructions were observed in the SM100 cubins. Official B200 runtime and SOL remain to be measured.
- **Tensor activity anchor** — [MEASURED, job 1795757980] Representative wl0 seed `tensor_pct` was 0.35–0.37% on GB300. [ESTIMATE] Use a lower bound of 0.2625% on the comparable launch, 75% of the observed minimum. The counter checks tensor activity. The probe checks the streaming issue window and wait alignment.
