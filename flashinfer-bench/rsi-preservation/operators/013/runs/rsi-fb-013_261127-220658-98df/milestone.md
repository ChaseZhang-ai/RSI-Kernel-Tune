# rsi-fb-013 milestone

## 0. Problem statement and target

target_ms: 0.0011229168
target_window: device

- Compute destination-passing grouped-query attention decode over an indexed paged KV cache. The scope is the full frozen workload group in `eval/leaderboard/problem.json`. The card's definition is the correctness reference. The declared timing reference is the B200 board baseline `T_b`, keyed by workload UUID and timed by per-call CUPTI activity span.
- [MEASURED, B200 board kernel 222] The architecture timing baseline is 0.11801623728505178 ms, the geometric mean of the card's per-workload `T_b` values, also recorded in `arch_baseline.json`. [ESTIMATE, configured goal] The machine-readable deadline above is the explicit device target in `task/task.toml`. Official B200 SOL on the full group governs candidate ranking and promotion.
- Target NVIDIA B200 SM100. GB300 SM103 is for local correctness, compatibility and diagnosis. [ESTIMATE, B200 hardware ceilings from `prior/HARDWARE.md`] Use a normalized capacity ceiling of 1.0 for the applicable B200 instruction path. Budget shared memory at 48 KiB default or 227 KiB with opt-in per CTA and 228 KiB per SM, registers at 255 per thread and 65,536 per SM, residency at 64 warps, 2,048 threads and 32 CTAs per SM, and 1,024 threads per CTA. Bound concurrent TMEM at 512 columns per SM with B200 allocation granularity and total HBM at 180,000,000,000 bytes including allocator and harness headroom. The portable cluster cap is 8 CTAs. Cap persistent work, split heuristics and per-SM scratch by the smaller of the queried SM count and `FK_TARGET_SMS` when set (148 locally). Use the queried count on the grader when the override is absent.

## 1. Problem contract (Math Spec)

| Field | Shape and type |
|---|---|
| Query and output | `[batch, query_head, head_dim]`, BF16 |
| Key and value caches | `[pages, page_size, kv_head, head_dim]`, BF16 |
| Page offsets and IDs | `kv_indptr[batch + 1]` and `kv_indices[index_count]`, int32 |
| Scale and log-sum-exp | FP32 scalar `sm_scale` and FP32 `lse[batch, query_head]` |

- For each batch row, its consecutive offsets delimit the page IDs in the index tensor. Each query head uses the corresponding KV head given by its query-head group. Across that row's indexed tokens, the logits are scaled query–key inner products. The output is the softmax-weighted value sum and LSE is the base-two log of the sum of exponentiated logits. An empty sequence writes zero output and negative-infinity LSE.
- Preserve the card's destination-passing signature, layout, dtypes and input immutability. The precision path is BF16 input with FP32 accumulation and statistics. The integer arrays hold indexing metadata.

## 2. Decision DAG + phase order

- **M0 — architecture and runnable version.** D0.3 defines the dataflow and resource topology. Close M0 with the standalone `M0-gate` before any M1+ decision executes. Later decisions must list D0.3 as a prerequisite and tune within the accepted topology.
- **Reference evidence for M0.** Join `problem.json` group entries and official results by workload UUID across the full group. Match axes, workload payload and per-call B200 CUPTI span at the card's clocks. Keep per-workload `T_b` and candidate `T_k` readings with their sources. `arch_baseline.json` contains timings, with empty NCU and kernel records. Use the analytic launch/workspace model in D0.3 and check it against SM100 compiler metadata and a runtime launch trace. Record which device collected each artifact. A GB300 trace is local diagnostic evidence.

## 3. Decision details

### D0.3 Resource-topology contract

- **Action:** Establish and certify the seed's direct and producer–merge dispatch regimes against the matched B200 workload set. [VERIFY: ncu-direct] Use compiler and runtime observables for launch and allocation.
- **Purpose:** Make launch ownership, temporary-buffer lifetime and peak residency explicit for each regime so M0 catches an invalid SM100 path before tuning.
- **Trigger condition:** The first runnable version needs a topology ruling. Replay the strongest incomplete official trial's misses first with their original offset/index payload, dtype, strides and allocator shifts. Read the live campaign result for the exact source before treating a trial as covering those cases.
- **Cost:** [ESTIMATE] Direct dispatch carries private per-CTA state and writes the destinations directly. Split and packed dispatch add a producer–merge launch boundary and FP32 global scratch. Producer and merge share the same-stream lifetime of scratch. The live-set peak and compiler-rounded SM residency bound each launch independently. Archive chosen settings, the launch trace and resource report with the source hash.
- **Depends on:** None. The measured board timing baseline and card contract are authoring inputs.

| Contract item | D0.3 ruling and observable |
|---|---|
| Work ownership and launch footprint | [ESTIMATE, `prior/submission.py` as topology seed] Use head-owned tiny direct work, grouped direct work, sequence-local split work, or packed chunks with grouped KV ownership. Dispatch on general input properties. A direct call has one decode launch, writes both output tensors, and allocates zero partial slots. A split or packed call has one producer and one merge, with grids derived from the launched slot and head ownership. Compare observed launch order, grid, block sizes and scratch allocation with the selected regime. |
| Handoff and empty slots | [ESTIMATE, seed ABI] The producer writes an FP32 normalized partial vector and FP32 base-two LSE per consumed slot and query head. Sequence-local storage is batch/head/split and packed storage is slot/head. The caller allocates scratch. The producer initializes each slot the merge reads, using zero vector and negative-infinity LSE for empty work. The merge reads after producer completion on the same stream and writes both destinations. Check scratch bytes as allocated slot–head pairs times the sum of the FP32 vector and scalar sizes. |
| Feed and live ranges | [GATHER: serial] [ESTIMATE, seed dependency] Batch the indices within each tile. The tile's page IDs precede its dependent K/V loads, with independent lanes and resident CTAs covering latency. The Q state and running FP32 max, denominator and numerator carry across tiles. Score and index temporaries expire after their final use. End the FP32 score/weight temporary's live range at the weight handoff. Finish the value accumulation before reusing its operand space. A tile's consumer waits for that tile's operands. [SYNC: none] [PHASE: none] No dedicated supply role or staggered consumer warpgroups are prescribed. |
| Intermediate consumption-path ledger and shared memory | [ESTIMATE] The grouped producer's value dot consumes the weight fragment derived from the score dot. Record the producer orientation, consumer operand orientation and layout bijection for each SM100 specialization. The compiled operand path determines the register-residency ruling or the endorsed smem exchange buffer. For each endorsed buffer record owner, lifetime, bytes and the observed write/read access families. Tiny direct and the merge have no dot-to-dot intermediate. Verify the fragment path and spill from compilation and a probe. Treat unobserved access atoms as open evidence and avoid freezing a speculative staging buffer. |
| B200 live-set and residency budget | [ESTIMATE, hardware ceilings in §0] Record coexisting non-accumulator fragments at index/KV issue, score/softmax and value accumulation. Bound each segment by the effective register budget after reserving persistent state and accumulators. Bound active CTAs by the minimum of the register, smem, TMEM, thread, warp and CTA limits after target allocation rounding. Use the compiled per-CTA resources, including padding and all stages, then require zero spill and at least one resident CTA per SM. If the peak exceeds budget, first shorten temporary lifetimes, then remove redundant live copies and remeasure. If the same peak still spills, return the topology to meta with the failing specialization and compiler report. |

### M0 Gate

- [ ] **Entry — whole-machine smoke certificate.** [VERIFY: correctness] Every selected specialization must lower for SM100 and complete its local launch on the card inputs, including the previously missed UUIDs with the untouched runtime prerequisites. Use the exact candidate tree for the smoke, resource reports and official receipt.
- [ ] **Correctness and timing activity.** [VERIFY: correctness] Require the board's full workload group to pass and have a finite positive official B200 device span on every UUID. Record each matched `T_b` and `T_k`. For producer–merge regimes, verify both outputs respond to input changes. This is a coverage and continuity check. The global time goal is in §0.
- [ ] **Mechanism-verification line — launch footprint and residency.** [VERIFY: ncu-direct] [ESTIMATE, D0.3 launch and storage model] The direct regimes have one launch and no partial workspace. The split and packed regimes have two ordered launches and the predicted FP32 scratch footprint. Use per-workload launch traces plus the SM100 compile and allocation reports to confirm grid ownership, resource bounds and zero spill. A footprint or budget mismatch falsifies the corresponding D0.3 ruling even when the recorded time is favorable.
- [ ] **Mechanism-verification line — indexed feed.** [VERIFY: correctness] Require a passing launch probe with boundary and empty ranges and with remapped valid page IDs, checking that each tile's dependent K and V reads follow the same page map and leave masked lanes inactive. [VERIFY: ncu-direct] If matched B200 NCU profiles of the declared reference and candidate become available, also compare `stall_long_sb` with the measured same-workload reference, using [ESTIMATE, template reference band] an upper bound of 1.25 times that reading. The board archive supplies device spans and the probe supplies the feed check for the current collection path.

**Gate rulings**

| State | Evidence and effect |
|---|---|
| PASS | Record one line per item with `[MEASURED, job or official submission]` and the observed value. Close the gate only after the applicable D0.3 predicates pass. |
| DEFERRED | Require measured reference reachability in the same resource envelope, measured local lever non-response with attribution, and a named later receiver and falsification test. D0.3 structure and correctness must close in M0. At a receiving gate, settle the line or escalate it as INFEASIBLE if the test falsifies the mechanism. Settle every deferred line by the last gate. |
| INFEASIBLE | Follow §6 after an objective miss and a metric-by-metric comparison. |
| N/A | Remove a structurally inapplicable metric only when the collection incompatibility surfaces at runtime. A pending or incomplete official result leaves M0 open. |

## 4. Known dead ends

- [MEASURED, official submission 107599] `prior/B200_CAMPAIGN.json` records runtime errors on the UUIDs in the Worked Example. Diagnostic hypothesis is open. The collection record in `prior/baseline-b200.json` timed three of those cases with a separate source, and reports timing activity missing for the other. Keep the error and timing records keyed by both UUID and source.
- [MEASURED, official receipt 107707 at patch input] The fixed-loop direct/packed trial is in flight. Its result must be read against the same UUIDs before repeating that experiment or closing M0 on its source.

## 5. Global correctness / performance gate

- Apply the unmodified SOL-ExecBench card's per-output correctness, integrity and timing protocol to the full group. [ESTIMATE, card tolerance specification] The absolute and relative tolerances default to 0.01, with a 0.99 required matched ratio per output and matching negative infinities allowed by these workloads.
- For performance, apply §0 to the full-group geometric mean in the device window. Rank eligible sources by official B200 SOL. Use the official score and full coverage when comparing with the campaign leader in `prior/B200_CAMPAIGN.json`.
- Triage missing device activity by checking dispatch, actual launch completion and the timing record before making a numerical or throughput attribution. For resource overruns, inspect compiler-rounded register and smem allocations, live ranges and partial slots. For elevated long-scoreboard stalls, inspect the dependent page-index chain and independent work available at the measured occupancy. Local timings and counters are diagnostic.

## 6. Rules

- Deliver decisions at any commit granularity. In build, a sub-step compiles and uses a probe for its local contract, with the whole-machine reading at the gate. Mount high-risk runtime mechanisms individually with a smoke certificate. Submit the closing gate as a separate row, or use a driver-supported close that files a distinct gate row on the same measured tree. Freeze the signature and accepted topology at M0 closure.
- Measure each commit once under the harness, except build-phase NEUTRAL deliveries. Preserve the performance watermark after first green within measurement noise. A bundled delivery joins its IDs with `+`, states shared budgets and knobs in the ledger, and receives one joint reading and ruling.
- [MEASURED] identifies an observation and its source. [ESTIMATE] identifies a prediction or budget and its basis.
- The student may read the card contract, public documentation, approved hardware KB and the supplied prior under its licence. Oracle and sealed reference implementation bodies are out of bounds. The milestone gives decisions, parameters and interfaces. Keep online code out of the milestone, KB and probes. Apply the harness's plagiarism and integrity reject rules.
- To rule INFEASIBLE, give a metric-by-metric counter-proof against the matched reference and escalate to meta for `cause_class: INFEASIBLE` under the template's reachability and floor checks. A reference meeting the metric with the same resources is grounds to continue fixing.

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

- [MEASURED, frozen card metadata `problem.json`] Workloads `wl0`–`wl47` use 32 query heads, 8 KV heads, head dimension 128 and page size 1. In elements, contiguous query/output strides are `(4096,128,1)`, KV strides are `(1024,1024,128,1)`, LSE strides are `(32,1)`, and offset/index strides are `(1)`. [ESTIMATE, card allocator constants] Reproduce the card's 256-byte shifted-buffer alignment and 2,048-byte shift limit.
- [MEASURED, official submission 107599 and B200 board kernel 222] All four cases below reported `RUNTIME_ERROR` on the candidate. Their input dimensions and reference spans are from the frozen B200 card. Row length bounds are read from the card's actual offset tensors.

| Workload UUID | Batch / pages / offsets / indices | Row length range | B200 reference `T_b` (ms) |
|---|---:|---:|---:|
| `wl7` — `55b7d182-cd32-4c5c-b8e0-127a85c64e03` | 1 / 71 / 2 / 54 | 54 | 0.030544 |
| `wl16` — `39ca5ed6-85af-4435-a3aa-05933a316ac1` | 16 / 2708 / 17 / 2681 | 108–445 | 0.130993 |
| `wl28` — `0ea2f83b-bed0-449d-841f-6aebe3c34002` | 16 / 3044 / 17 / 3017 | 129–466 | 0.136977 |
| `wl31` — `ebe29c4a-2bbc-49df-88ea-02426250269e` | 16 / 1556 / 17 / 1529 | 36–373 | 0.1287525 |

- [ESTIMATE, seed launch choices] The `wl7` starting point uses a 64-token direct tile, two query heads per CTA, four warps and one stage. Predict 16 CTAs and zero partial bytes. Each of the packed examples starts with a 64-token chunk and token tile, four producer warps and one producer stage. The merge starts with four query heads per CTA, a 16-slot tile, two warps and three stages. These stage values are starting settings.
- [ESTIMATE, seed slot formula] For `wl16`, `wl28` and `wl31`, the slot count is the integer quotient of index count by chunk size plus the batch size. Respectively this is 57, 63 and 39 slots, yielding 456, 504 and 312 producer CTAs and 941,184, 1,040,256 and 643,968 partial bytes. Scratch uses one FP32 value vector and one FP32 LSE per slot and query head. The merge has 128 CTAs in each of these cases.
- [MEASURED, local GB300 job 1795818055] The original candidate's focused memcheck completed the four replays with zero sanitizer errors. The official B200 receipt and SM100 resource report for the delivered source are the evidence required at the gate.
