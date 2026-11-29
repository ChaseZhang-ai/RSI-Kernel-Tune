# Paged grouped-query decode milestone

## 0. Problem statement and target

- Compute batched grouped-query decode over a paged K/V cache. The timed boundary is the destination-passing `run` call in `window.toml`.
- The frozen workload manifest and eager numerical reference are in `eval/leaderboard/problem.json`. The workload axes are summarized in Worked Example. The frozen evaluator is `eval/bench.py --mode all`. The profiling entry is `eval/ncu_run.py` via `gpu_entry.sh ncu`.
- [MEASURED] The B200 SOL-ExecBench scoring reference in `arch_baseline.json` is **0.16180530406483898 ms** over the full workload group, using the CUPTI kernel-span device window. The architecture record has no kernel footprint or NCU metrics. This card disables driver NCU collection in `loop.toml`.
- [MEASURED] The governor ledger records the stop threshold below, set to the reference divided by 1.20. This is the full-group device-time goal. The M0 gate establishes the first correct architecture and records its timing.
- [MEASURED] Run hardware from the supplied device configuration: local GB300, SM103, 152 SMs, with graphics at 1500 MHz and memory at 3996 MHz. Official grading uses B200, SM100, 148 SMs. Query the active device for capability and SM count in resource-sensitive launch decisions. JIT on the active device and cross-check the delivery on SM100.

target_ms: 0.1348377533873658
target_window: device

## 1. Problem contract (Math Spec)

- ABI: `run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse)`. Write both supplied destinations and preserve the inputs.
- With batch size `B`, query heads `H_q`, KV heads `H_kv`, head width `D`, pages `P`, and page size `S`, `q` and `output` are BF16 `[B,H_q,D]`, K and V are BF16 `[P,S,H_kv,D]`, and `lse` is FP32 `[B,H_q]`. These are contiguous, last dimension fastest. The index tensors are flat INT32, and `sm_scale` is a scalar.
- Row `b` owns the half-open slice `kv_indptr[b]:kv_indptr[b+1]` of `kv_indices`. Each indexed page contributes its sole token for this card. Query head `h` uses KV head `floor(h / (H_q / H_kv))`.
- For each selected token `t`, let `s_t` be the dot product of the query head and indexed key head multiplied by `sm_scale`. `output` is the BF16 cast of the softmax-weighted sum of the selected values. `lse` is `ln(sum(exp(s_t))) / ln(2)`. An empty slice writes a zero output vector and negative-infinity LSE.

## 2. Decision DAG + phase order

- **M0** — `D0.1 → M0-gate`. The root has no predecessor. Freeze the entry ABI and the verified split/merge topology at closure.
- The existing workspace seed defines both Triton and native routes. Use its ordinary Triton split/merge decisions as the construction reference. The official prior record `prior/baseline-b200.json` reports runtime errors and missing timings, so each stage must earn launch evidence on this delivery.

## 3. Decision details

### M0 — First runnable architecture

#### D0.1 — Portable grouped split-KV and merge [VERIFY: correctness]

- **Action**: Route the destination-passing entry through a Triton KV-partition stage with a disjoint global partial-statistics record per live partition and query head, followed by a Triton merge stage that writes the two destinations.
- **Purpose**: Reuse a KV-head tile across its query-head group, expose independent partitions of a long row, and combine partitions in a numerically stable normalization.
- **Trigger condition**: Begin here when the milestone has no delivered foundation. Use the same split/merge ownership on every in-scope shape.
- **Cost**: [ESTIMATE] Separate partition and merge launches and an FP32 scratch round trip. Partition tasks reread the query tile, and the compact grid can launch padding slots. Worked Example gives starting launch parameters and the scratch bound.
- **Depends on**: None. Construction inputs are the frozen destination-passing ABI, the initial workspace seed, and a GPU runtime that compiles Triton for the active device.

**Construction prerequisites and topology**

- The split stage owns one row partition and one KV-head group per task. Apply the row bounds to every index and cache load. Keep the partition maximum, exponential sum, and unnormalized weighted-value vector in FP32 across the inter-kernel boundary. The merge stage owns one row/query-head pair, reads the live partition records, aligns them to a common maximum, and writes the normalized output and base-2 LSE. Padding slots carry no readable records. Empty rows must finish without reading a partial record.
- The consumption-path ledger has one cross-stage buffer, device-global partial records. The split stage writes it, the merge stage reads it in the same stream, and its lifetime ends after that merge. K/V gathers feed the split tile directly. The compiler owns any intra-CTA layout conversions or scratch. There is no manually managed shared-memory exchange, MMA operand placement pin, or cross-role pipeline.
- [SYNC: none] The stages communicate in stream order. [PHASE: none] Tasks have no separately scheduled consumer warpgroups.
- [GATHER: prefetched] Index issue order in the split stage is row/partition lookup, a masked batch of page IDs, then that tile's addressed K and V loads. The merge reads the row bounds, then fetches blocks of live records. There is no empty-buffer wait in either stage. Inspect compiled IR or disassembly as probe report evidence for the grouped index-load dependency. Gate the observed probe verdict.
- Use the starting values in Worked Example and the workspace seed's split/merge route as the construction reference. Run build self-checks for lowering and local correctness evidence. Keep the split and merge in the same callable smoke path so launch completion covers the partial-record handoff.

### M0-gate

- [ ] **Entry prerequisite — whole-machine smoke certificate.** On the submitted lineage, obtain a GPU `PROBE PASS` for the public entry at the frozen workload shapes. Both delivered stages must lower and complete in stream order, with a synchronization that surfaces asynchronous faults. Smoke checks launch completion. Run it on SM103 for the local gate and obtain real SM100 launch coverage for official delivery.
- [ ] **Correctness** [VERIFY: correctness]. Submit `M0-gate` alone and require PASS from the unmodified card across its full group for both outputs. Check the empty-row convention in a local probe if the group has no empty rows. Use §5 for the frozen tolerance.
- [ ] **Mechanism-verification line** [VERIFY: correctness]. [ESTIMATE] Require a warm GPU launch trace with exactly the two stage launches in order, matching the starting split/merge route described in `prior/submission.py`. On a real multi-partition workload, perturb the weighted-value vector of one live scratch record in a diagnostic probe, preserving its max and sum. The predicted change before BF16 rounding is the perturbation times the record's max-alignment factor divided by the merged exponential sum. Size the perturbation so the effect exceeds the comparison tolerance. The affected output must agree with that prediction within tolerance. Its LSE and all other rows and heads must stay within tolerance. The scoring reference supplies a time baseline only.
- [ ] **Indirect-feed mechanism** [VERIFY: correctness]. This card has no reference `stall_long_sb` band. Use a GPU probe with a captured compiled artifact and consistently permuted physical K/V pages and page IDs. Require a batched index load feeding the tile gathers in the artifact and equivalent destinations on the remapped input. A correct permutation test by itself establishes address semantics, so the artifact is required for feed form.

**Gate rulings** — Record each line separately. **PASS** requires measured job evidence and all mandatory checks. **N/A (workload-structural)** removes a line discovered to be structurally inapplicable. **DEFERRED** requires reference or first-principles reachability, measured local nonresponse, and a named later gate with a falsifiable receiving mechanism. Correctness, structural completion, and metrics controlled by M0 stay at M0. With only M0 scheduled, resolve every required line at closure. **INFEASIBLE** requires a metric-by-metric reference comparison and the reachability decision in §6. A good timing with a missed mechanism leaves the gate open until the evidence is reconciled.

## 4. Known dead ends

- None from the student trajectory. The run stopped before its first evaluation because this milestone was absent.

## 5. Global correctness / performance gate

- [MEASURED] Frozen SOL-ExecBench checker settings from `eval/leaderboard.py` and the manifest. For each output, the matching fraction is at least 0.99 under `abs(actual - expected) <= 0.01 + 0.01 * abs(expected)`. Matching negative infinities are allowed. Run the harness sanity checks and compare both destinations on every workload.
- Report the full-group device-time geometric mean from the same window as §0, with the covering workload list and device identity. Compare to the measured scoring reference and inherited stop threshold. Missing launches, incorrect workloads, and E2E or partial-group timings cannot establish the device goal. Official comparison uses the frozen B200 card.
- If the launch trace lacks a stage, inspect entry dispatch. If the trace passes and scratch perturbation fails, inspect live-slot accounting and max-rescaled merge weights. If the feed probe fails, inspect page-ID masking, gather operands, and KV-head mapping.

## 6. Rules

- Deliver build substeps with compile and local probe self-checks. Build commits are NEUTRAL until full correctness passes. Submit each gate as a separate row. After green, measure commits under the frozen window and keep the performance watermark within measurement noise. A notes-only gate can reuse the same tree's accepted reading, and a delivery marked `[CLOSES: M0-gate]` may file a separate gate row after green per policy.
- For a multi-decision commit, join the decision IDs with `+` and record the shared resources. Attribute a failed bundle to the combination. Mount any high-risk runtime mechanisms one at a time and smoke each mount. If the same multi-decision bundle FAILs twice in a row, unbundle it. A temporary conservative form in that failure path requires `[PLACEHOLDER: D<x>.<y> → <real form>]` and a `[RESTORED: D<x>.<y>]` record before the gate closes.
- Mark readings `[MEASURED]` with their job or supplied record. Mark proposed values and expected costs `[ESTIMATE]`.
- Read the workspace, licensed priors, frozen harness and designated hardware KB. Use the existing workspace seed and read the supplied prior for architecture evidence. Its manifest records an unknown license, so any separate source transplant requires verified permission. Keep implementation bodies and hardware-interface recipes out of the milestone. Keep optimized oracle code and prohibited reference paths outside the student read set. Public material may inform mechanisms in original words. Copied public code in the milestone, KB or probe voids the delivery. Certify any external mechanism used on the GPU under the KB rules.
- An INFEASIBLE stop requires a metric-by-metric comparison and a meta diagnosis with reachability BLOCKED. [ESTIMATE] The policy reachability margin is `floor_opt > target × 1.20`. A reference that meets the line in the same envelope defeats that ruling.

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

[MEASURED] Frozen card axes from `eval/leaderboard/problem.json`. The exact workload combinations are the `group` rows in that file.

| Axis | Frozen value or group range |
|---|---|
| Workloads | 48 (`wl0` through `wl47`) |
| Query heads / KV heads / head width | 32 / 4 / 128 |
| Tokens per page | 1 |
| Batch size | 1–64 |
| Allocated pages | 8–61,535 |
| Indptr length | 2–65, always batch size plus one |
| Number of page IDs | 2–61,519 |

[ESTIMATE] Starting M0 values from the seed's standard Triton split/merge path. Use a token partition tile `N = 128`, four warps in each stage, one partition task per KV-head group, and a merge tile of up to 32 partition records. The live partition count for a row of length `L` is `ceil(L/N)`. A row starting at `start` begins at scratch slot `floor(start/N) + row`. Allocate `floor(T/N) + B` slots for `T` total page IDs. The split grid is `(slots, H_kv)` and the merge grid is `(B, H_q)`. A record stores `D + 2` FP32 values at an initial stride of 136 FP32 elements. This is `slots × H_q × 136 × 4` bytes of scratch. Launch settings are construction starting values. The ownership and record semantics are the topology contract.

[MEASURED] `wl0` has batch size 1 and seven page IDs. `wl20` has batch size 64 and 37,519 page IDs. Use these as short-row and multi-partition probe cases alongside launch coverage of the full frozen group.
