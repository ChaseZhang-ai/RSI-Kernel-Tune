# rsi-fb-012 milestone

## 0. Problem statement and target

- Batched grouped-query decode over a paged KV cache, with attention output and base-2 log-sum-exp written through the card's destination-passing entry point. The complete fixed workload table is the `group` in [the card](eval/leaderboard/problem.json). See Worked Example for the replay set.
- Architecture and scoring reference is SOL-ExecBench `T_b`. [MEASURED] Its B200 device-window geomean is `0.16180530406483898` ms over the full group, with `cupti_kernel_span` as its measurement basis. The run has a device-window baseline and no reference NCU counters. [Architecture baseline](arch_baseline.json)
- The definition's eager reference is the correctness golden. Use the card's `gpu_entry.sh`, `eval/bench.py`, `eval/leaderboard.py`, `eval/ncu_run.py`, and `window.toml` for their existing entry points and I/O boundary.
- Use the configured device-window threshold below. [ESTIMATE] Dividing the measured reference geomean by this threshold gives an implied throughput ratio of approximately 196.8965×. Official promotion requires full B200 coverage and SOL at or above the public leader, [MEASURED] `0.992633`. [Run target](student/governor_ledger.jsonl), [campaign record](prior/B200_CAMPAIGN.json)

target_ms: 0.0008217786
target_window: device

- The [B200 hardware profile](prior/HARDWARE.md) supplies the target limits. [ESTIMATE] Use SM100/SM100a and the B200 ceilings of 148 SMs, 48 KiB default or 227 KiB opt-in shared memory per CTA, 228 KiB shared memory per SM, 65,536 registers per SM and 255 per thread, 64 resident warps, 2,048 resident threads and 32 resident CTAs per SM, 1,024 threads per CTA, 512 TMEM columns per SM, and 180,000,000,000 HBM bytes including framework and native allocations. The cluster ceiling is 8 CTAs unless explicit SM100 support and opt-in justify up to 16. Check simultaneous residency using compiled metadata and actual allocator granularity. Use normalized B200 capacity at most 1.0 per operation and type. The seed's matrix path uses BF16 operands with FP32 accumulation, so FP4 throughput figures are outside this model. Use SM103 GB300 for correctness and diagnostics and cross-compile the exported source for SM100. Clamp the framework's `FK_TARGET_SMS` override by the queried device count, using the queried count when the override is absent.

## 1. Problem contract (Math Spec)

| Tensor | Logical shape and type |
|---|---|
| `q`, `output` | Batch × query heads × head width, BF16 |
| `k_cache`, `v_cache` | Pages × page size × KV heads × head width, BF16 |
| `kv_indptr` | Batch plus one, INT32 row boundaries |
| `kv_indices` | Flat page ID list, INT32 |
| `sm_scale` | FP32 scalar |
| `lse` | Batch × query heads, FP32 |

For row `b` and query head `h`, map `h` to the KV head by integer division by the query-to-KV head ratio. Each position `j` in the row's half-open `kv_indptr` interval addresses one K and V through `kv_indices[j]` in the card's cache layout. The score is `s_j = sm_scale × dot(q[b,h], k_j)`. The output is the BF16 rounding of `Σ_j softmax(s)_j × v_j`. The LSE is `ln(Σ_j exp(s_j)) / ln(2)`. An empty row gives zero output and negative-infinite LSE. Preserve the DPS signature `run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse)` and the card's contiguous logical layout.

## 2. Decision DAG + phase order

| Phase | Decisions | Goal | Closing gate |
|---|---|---|---|
| M0 | D0.1 | Establish a runnable B200 foundation from the retained seed and isolate the runtime coverage failure before performance tuning. | M0-gate |

D0.1 is the DAG root. Its starting architecture is the supplied seed. Its correctness and runtime coverage are settled at M0-gate before follow-on decisions can depend on it.

## 3. Decision details

### M0 — Seed architecture and runtime coverage

#### D0.1 Replay the exact official seed and repair the localized coverage failure

- **Action** — Replay the byte-identical retained seed on the official SM100 runtime for the failed workloads and their same-specialization passing controls, then make the smallest source correction supported by the first failing stage.
- **Purpose** — Distinguish a source or launch-contract failure from a runtime or timing failure and recover full official workload coverage. [MEASURED] Submission 106717 earned `0.841698` SOL with `45/48` timed. The latest completed trial 107771 earned `0.747190` with `40/48` timed. It timed the seed's failures while losing workloads on unchanged dispatch paths, so run the controls and a full-group replay before attributing the failure shift to the trial's segmented direct-path change. [Campaign record](prior/B200_CAMPAIGN.json)
- **Trigger condition** — The retained seed has official runtime errors and the prior local shifted-input replay passed. Start with the seed SHA-256 and the UUIDs in Worked Example. Apply a source repair when stage evidence identifies a source-controlled prerequisite or fault. If a repair affects dispatch, select it by the implicated general input or runtime property.
- **Cost** — Requires coordinator access to the official runtime or its stage logs, a targeted replay, and a full official evaluation of the candidate hash. Synchronization used to attribute asynchronous errors is confined to diagnostic runs. Keep the production timing path identical to the card. Verify SM100 compiled resource metadata, opt-in where required, and scratch size and lifetime before launch. Any repair that changes those costs must account for simultaneous SM residency and the full memory budget in §0.
- **Depends on** — None.

**Replay evidence [VERIFY: correctness]**

- Verify the unmodified entry-point source hash against Worked Example. Record source and package identities, CUDA, driver and Triton versions, device and launch metadata, UUID, input shape, stride, dtype, alignment and allocation conditions. Use the captured index inputs and original harness settings. Match compile-time specialization for every control.
- Have the coordinator run or obtain an SM100 stage replay. Log the first failure and the last completed stage per UUID, including the actual exception or CUDA status and the trial or job ID. Observe import/module load, input and scratch setup, JIT and specialization, kernel load and launch, synchronized device completion per kernel, reference comparison, then the unmodified warm-up and timing path. Start isolated UUIDs in fresh processes and also replay the official workload order to expose shared process state. Keep instrumentation external to the seed source and outside the timed call.
- An opaque receipt records which UUIDs failed. If the runtime gives only that receipt, record the stage as unknown and request stage logs through the coordinator. SM100 cross-compilation and SM103 runtime results can narrow the search. A complete official receipt on the original hash establishes that the errors did not reproduce in that trial and provides the coverage evidence for the seed itself.

**Seed topology contract for replay**

- The direct paths write destination buffers in one launch. The split path has a producer followed by a merge on the same stream. Its producer owns the live split records in FP32 global scratch. A record holds the weighted numerator, score peak and denominator for one query head, with the same tile and cap defining record ownership and merge consumption. The cap-terminal slot owns any remaining tokens. Merge reads only live records and writes destination buffers. [Seed source](prior/submission.py)
- The seed uses a scalar reduction for tiny rows and grouped BF16 matrix operands with FP32 accumulation for grouped direct and split paths. Within the matrix paths, the score fragment is live through softmax reduction and probability conversion. The BF16 probability operand and FP32 value accumulator are then live in the second product. FP32 split state may remain live across tiles in the terminal slot. The measured reference supplies neither an issue-order trace nor a segmented register bill. Use the seed's compiled launch and resource footprint as diagnostic evidence and the B200 bounds in §0 as limits.
- [SYNC: none] The source uses CTA-local Triton operations and a stream-ordered producer/merge boundary. [GATHER: serial] Each current tile's index load produces the addresses for that tile's K/V fetches. Tile-wide execution supplies lane parallelism. [PHASE: none] The source declares no independently phased consumer warpgroups.
- Intermediate consumption-path ledger. In grouped direct, token-by-head probabilities feed the right operand of the value product. The earlier cross-compilation in the campaign reports a CTA-local BF16 shared-memory exchange feeding a descriptor operand, with the corresponding seed shapes recorded below. [SOURCE: smem] In the split path, head-by-token probabilities feed the left operand. The realized fragment placement is compiler-selected and lacks a reference observation. Inspect SM100 lowering if stage evidence implicates this exchange, comparing the realized producer and consumer layouts before assigning an operand-source rule. [Campaign record](prior/B200_CAMPAIGN.json)

### M0-gate

- [ ] **Whole-machine smoke certificate** — Before submitting the gate row, obtain a passing smoke probe on the candidate lineage. Every delivery kernel must lower at its real workload shape, launch and complete. Record the job and source hash.
- [ ] **Architecture conformance** [VERIFY: correctness] — Demonstrate direct launch completion and split-producer/merge continuity from the replay and whole-machine correctness evidence. On split cases the merge must consume the records written for live splits and both outputs must respond to varied input under the unchanged card checks.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — Record the original seed's stage verdict for each replay UUID, with an observed exception and first failing stage for a reproduced failure or a completed timing verdict for a pass. For closure, use the candidate's official receipt to verify that zero of the replay UUIDs have runtime errors and that all of them time, including controls that already timed in 106717. The failure target is zero because every required workload must complete. The stage-to-receipt check is the runtime mechanism observable in this run.
- [ ] **Correctness and official coverage** [VERIFY: correctness] — Pass the whole-machine card evaluation and attach a matching-source official SM100 receipt with `48/48` timed, the submission ID, and its score [MEASURED]. The coverage count is the fixed card requirement. M0 has no absolute latency criterion.

**NCU analysis, advisory** — The reference has no NCU baseline in this run. [VERIFY: ncu-direct] If an architecture-reference NCU reading becomes available for a matching specialization, report `stall_long_sb` against that reference when investigating the tile's indirect feed. The stage verdict covers the runtime mechanism for this gate.

**Gate rulings** — Record each clean PASS on one line with its measured job or receipt. Remove a line as N/A only if runtime evidence establishes structural inapplicability. A DEFERRED line requires reference reachability in the same resource envelope, measured attempts showing that the local levers cannot move it with a mechanism explanation, and a named receiving gate and lever with a falsification test. Correctness, coverage and structural completion are binary. Rule every deferred line by the last gate, using PASS or the INFEASIBLE procedure in §6. A mechanism miss blocks closure even with an end-to-end pass.

## 4. Known dead ends

The current student ledger has no evaluated delivery. Submission 107771 is evidence of a changed failure set, with no stage or exception detail to attribute it to a source change. [Campaign record](prior/B200_CAMPAIGN.json)

## 5. Global correctness / performance gate

- Use the unchanged card evaluator for each workload and both outputs. [MEASURED] The card defaults require a matched fraction of at least `0.99` under `abs_error <= 0.01 + 0.01 × abs(reference)` per finite element. Paired negative infinities are allowed under this card's workload tolerance. The card also checks nonfinite values and all-zero output against a nonzero reference. [Evaluator](eval/leaderboard.py), [card](eval/leaderboard/problem.json)
- Use the full-group device-window geomean with the same timing basis as §0 for the driver's equivalence check. Use official complete B200 receipts for SOL ranking. Check that the timed-workload count equals the full card count and that the source hash and timing protocol are those of the candidate. GB300 diagnostic timings and partial official SOL are evidence for triage only.

## 6. Rules

- Deliver any dependency-respecting slice or bundle. Submit the gate row on its own. Each commit receives one measurement with job provenance after first green. Before green, record delivery as NEUTRAL and use a compile and GPU probe self-check. Record any multi-decision bundle under its joined decision IDs with the shared budgets and knobs. Attribute a reverted bundle only to the recorded combination.
- Refine or revert regressions beyond measurement noise unless the intermediate commit belongs to a declared companion group. Mount any newly introduced high-risk launch mechanism individually and run smoke after each mount. If the same multi-decision bundle fails whole-machine twice in a row, unbundle at the failure boundary, record any temporary conservative form as a placeholder, and record its restoration before gate closure.
- Label numbers with `[MEASURED]` and their source or `[ESTIMATE]` with their basis. Freeze the entry-point contract and accepted topology at M0 closure. Keep the card, evaluator, and timing protocol intact.
- Read the current-workspace seed and harness, the authorized `prior/` inputs, milestone, hardware KB, and local DSL documentation. Respect the prior source license when incorporating code. Keep oracle or equivalent reference implementations and cross-branch source exploration outside the student read boundary. Public technical sources are for mechanisms expressed independently. The L0 comparison rejects direct copies and equivalent transcriptions of a kernel body in the milestone, and the harness integrity check rejects changes to evaluation inputs or machinery.
- Before an INFEASIBLE ruling, compare each missed metric to the reference under the same resource constraints and document exhausted local levers. Stop only through the meta diagnosis `cause_class: INFEASIBLE` when the reachability counter-proof required by policy holds. Read the latest completed B200 receipt and best incomplete or full seed in the campaign record before selecting work. The coordinator owns official submissions and receipts.

**Template section B**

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

[MEASURED] The fixed card has query/KV heads `32/4`, head width `128`, page size `1`, batches `1, 16, 64`, `8–61,535` pages and `2–61,519` live page indices across `wl0–wl47`. The [card's group table](eval/leaderboard/problem.json) is authoritative for every row.

[MEASURED] Submission **106717**, retained seed `kernel.py` and `prior/submission.py` share SHA-256 `ee0dda1218fa6a81dac5e82fad0ef4339efc207ba389540edb9290b175662aa7`. The following axes and UUIDs come from the card, with control status from the official receipt and specialization from the prior replay.

| Workload | Exact UUID | Batch | Pages | Live indices | Seed role |
|---|---|---:|---:|---:|---|
| wl10 | `092f2c35-bc7c-4500-8d8b-bbab6db5faa4` | 1 | 9,317 | 72 | Grouped direct runtime error |
| wl13 | `cd278c2b-6d8f-4d0b-8be4-fdd9f6616a64` | 1 | 9,332 | 87 | Grouped direct runtime error |
| wl9 | `0bc37876-1ce8-4ffb-bbe3-355246307e21` | 1 | 9,347 | 102 | Grouped direct timed control |
| wl19 | `eaae4f8a-f881-4562-9f3b-07c4535ac6b1` | 64 | 35,359 | 35,343 | Large-batch split runtime error |
| wl18 | `75643386-e1af-43d9-82bf-badbf5a9b877` | 64 | 33,183 | 33,167 | Large-batch split timed control |
| wl20 | `2c578c41-ea03-4622-b8be-ebff894ee10c` | 64 | 37,535 | 37,519 | Large-batch split timed control |

- [MEASURED, job 1795829950] All six passed the prior GB300 shifted-input replay, with `max_diff=0.00390625`. Grouped direct used a 128-token tile, a 64-wide value tile, four warps and one starting stage. Large-batch split used a 128-token tile, four warps and one starting stage, with a 32-record merge tile and a 136-float record stride. The local split cap was 148 and the overflow specialization was active for all three split replay cases. [Replay log](../../../rsi-fb-012_261128-012535-2a88/operators/rsi-fb-012/.jobs/1795829950/log.txt), [seed source](prior/submission.py)
- [MEASURED] The campaign's earlier cross-compilation reported 64- and 128-token direct tiles writing the BF16 probability exchange with `STS.128` and smaller 16- and 32-token tiles with `STSM.16.M88.2`, read through the value MMA's shared-memory descriptor. [Campaign record](prior/B200_CAMPAIGN.json)
- [MEASURED] Submission **107771** reported runtime errors on `wl7`, `wl16`, `wl17`, `wl30`, `wl33`, `wl38`, `wl42` and `wl47`. Include these in the full-group check because their dispatch paths were unchanged by that trial's segmented single-row edit. The official record gives no exception detail. [Campaign record](prior/B200_CAMPAIGN.json)
