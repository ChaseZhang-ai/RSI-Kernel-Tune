# Ragged causal grouped-query attention milestone

## 0. Problem statement and target

Build the first runnable Triton baseline for the card's B200 (SM100) workload group. The definition in `eval/leaderboard/problem.json` judges the destination-passing entry on both outputs. `window.toml` defines the matching reference and student call boundaries.

target_ms: 0.0001624965
target_window: device

The target is the configured stop threshold [ESTIMATE, board SOL proxy]. The scoring reference is the board's same-group `T_b` [MEASURED, `arch_baseline.json`]. Apply the stop threshold to the full-group device geomean on the recorded `cupti_kernel_span` basis after correctness passes. The reference, target ratio, and workload dimensions are in Worked Example.

## 1. Problem contract (Math Spec)

- ABI: `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` writes the preallocated destinations. Q, K, V and output are BF16, offsets are INT32, and LSE and the scalar scale are FP32. Output has the shape of Q and LSE has one scalar per query token and query head.
- For sequence `b`, the two offset arrays define independent half-open query and KV intervals of lengths `Lq` and `Lkv`. Query head `h` uses KV head `floor(h / (Hq / Hkv))`. A local query `i` sees exactly the local keys `0 ≤ j < Lkv` with `j ≤ i + Lkv − Lq`.
- Each visible score is `sm_scale × dot(q[i,h], k[j,kv_head])`. Output is the softmax-weighted sum of the visible values, rounded to BF16. LSE is `log₂(sum(exp(score)))` in FP32. No query rows are written for an empty query interval. An empty KV interval yields zero output and negative-infinite LSE. For nonempty KV and an entirely masked row, the definition yields negative-infinite LSE and an undefined softmax (NaN in the definition). The workload group in Worked Example has a visible key for every query.

## 2. Decision DAG + phase order

| Phase | Goal | Dependencies | Closing gate |
| --- | --- | --- | --- |
| M0 | Submit the first measurable fused baseline with the delivered ABI and workload coverage | D0.1 → D0.2 → D0.3 → D0.4 | M0-gate |

The ABI and causal indexing determine which work can be fused. That fused dataflow determines tile ownership and the launch footprint. Start from the working tree's existing `kernel.py`, verified byte-identical to `prior/kernel.py`. If it realizes D0.1 through D0.3, record the adopted baseline under their IDs and verify the compiled operand path in D0.4 before submitting the separate M0-gate. The architecture archive contains an aggregate time and no kernel footprint or NCU counters. The M0 launch predicates are starter-derived [ESTIMATE] criteria and require a GPU reading.

## 3. Decision details

### D0.1 — Destination-passing ABI and numerical contract

- **Action**: Use the card's direct destination-passing ABI, grouped head mapping, right-aligned ragged causal bounds, FP32 row statistics and accumulation, and base-two LSE from the same normalization as the output.
- **Purpose**: Keep both outputs within the board contract while sharing each KV head across its query group without creating expanded KV tensors.
- **Trigger condition**: Every invocation, including partial query tiles and heterogeneous sequence lengths.
- **Cost**: FP32 row state and accumulation consume CTA-local storage. The final output cast and LSE store have separate destination types.
- **Depends on**: None.
- **Verification**: [VERIFY: correctness] Both outputs, including shapes and dtypes, pass the unchanged definition-based board judge.

### D0.2 — Fused ownership and dispatch

- **Action**: Adopt the starter's mutually exclusive dispatch families in Worked Example. Use direct reductions for the tiny single-sequence regimes and a fused tensor-core path for the others. Each call writes both destinations within a single launch [ESTIMATE, starter source].
- **Purpose**: Keep score, normalization, and value accumulation local to the CTA and avoid device-wide intermediates and merge launches.
- **Trigger condition**: Select the family from invocation metadata. For ragged batches, resolve sequence ownership from offsets on device and restrict each tile to one sequence. The streaming family uses unmasked fully visible prefix tiles and masked boundary tiles.
- **Cost**: Dispatch specialization adds compiled variants. Query tiling can reread K/V across CTAs. Ragged ownership resolution adds offset metadata reads, amortized across the tile.
- **Depends on**: ⇐ D0.1.
- **Rulings**: [SYNC: none] Each program owns its pipeline without a separate producer role. [GATHER: none] Offsets delimit contiguous sequence spans. Within a selected span, Q/K/V are read by affine token and head offsets. [PHASE: none] No separately scheduled same-role consumer warpgroups.
- **Verification**: [VERIFY: ncu-direct] Read the launch footprint through the alternative GPU trace in M0-gate while NCU is unavailable.

### D0.3 — CTA tiling and resource ownership

- **Action**: Use the per-family tile and warp mappings in Worked Example, with full feature coverage and neighboring query heads that share a KV head packed into the same tensor-core tile.
- **Purpose**: Reuse KV operands within the CTA and give each active output element a unique owner.
- **Trigger condition**: Once D0.2 selects its family. Mask partial tiles by their actual sequence bounds and skip empty ownership slots.
- **Cost**: Packed tiles trade padding and accumulator storage for operand reuse. A streaming CTA keeps its query fragment, row max and normalizer, and FP32 output accumulator live across key blocks. QK feeds normalization, then the probability fragment feeds PV before the next block's row state is committed. The FP32 score fragment's live range ends at normalization and packing. A spill report calls for checking extra live copies and inactive rows, then reporting the measured resource pressure if it persists.
- **Depends on**: ⇐ D0.2.
- **Verification**: [VERIFY: ncu-direct] Check the executed block geometry and selected family by GPU launch trace or runtime launch metadata. Compiler registers and shared bytes are diagnostic readings.
- **Intermediate consumption-path ledger**:

| Producer → consumer | Logical ownership and operand | Ruling and cost | Falsification |
| --- | --- | --- | --- |
| QK → normalization → PV in the tensor-core families | Score and weight fragments both use query/head rows × key columns. PV consumes the normalized weight fragment as its A operand. | [SOURCE: smem] [ESTIMATE] CTA-local exchange is compiler-managed, with shared backing if the dot layouts require cross-lane exchange. The source does not establish a register-fragment alias. Exchange can cost shared storage and a layout conversion. Reserve no explicit exchange allocation or cross-CTA buffer. Direct families have no MMA-to-MMA edge. | Record compiler shared bytes and observed layout conversion if available. Evidence of a direct fragment path or extra staging returns the physical placement ruling to meta. The baseline has no measured access atoms or wavefront band. |

### D0.4 — QK-to-PV operand-path verification

- **Action**: Resolve D0.3's provisional shared-memory placement with a target-GPU fragment-mapping probe and the corresponding compiled kernel, and record the measured student path per distinct tensor-core lowering.
- **Purpose**: Establish how normalized QK values reach the PV A operand before M0 freezes the topology.
- **Trigger condition**: After D0.3, before M0-gate. Cover the short and streaming tensor-core families, including each distinct prefix or boundary lowering. Record direct families as structurally inapplicable to this edge.
- **Cost**: The probe requires a GPU job and inspection of the exact specialization it ran. Shared staging adds a write/read exchange and any required synchronization. Register continuation extends fragment liveness and calls for checking local spill loads and stores.
- **Depends on**: ⇐ D0.3.
- **Verification**: [VERIFY: correctness] The GPU layout probe must match the expected coordinate at every active PV A fragment slot. Report the matching compiled operand path alongside the verdict.
- **Fragment evidence**: Use distinguishable logical row/key coordinates in a layout probe that reproduces the producer and consumer layouts, and check their mapping at PV A against the expected coordinates. Tie the verdict to the full kernel's compiled layouts and SASS for the same specialization. Record the actual QK accumulator and PV A orientations and their thread, lane, and fragment-slot assignments, including any movement of the probability values between them. Cite the tree, specialization, and job ID with each [MEASURED] reading.
- **Placement candidates**: [ESTIMATE] Same-thread register continuation is a candidate when the orientations agree. Require a same-thread slot bijection through normalization and packing, with the compiled probability path showing no cross-lane exchange or shared round trip. If the compiled path stages probabilities in shared memory, trace their write and consumption through the same shared region. Record the write and read instruction families separately from the SASS, including a descriptor-fed PV read where applicable. A register A operand can still be supplied by a shared reload. If the trace shows another path, record it explicitly and return the topology ruling to meta. Aggregate shared bytes are diagnostic.
- **Reference reconciliation**: **UNRESOLVED** while reference SASS is unavailable. The measured student ruling settles its local operand path. Reconcile it with the reference only when equivalent producer-to-consumer evidence is available.

### M0 Gate — M0-gate

- [ ] **Smoke prerequisite** [VERIFY: correctness]: Before submitting the gate row, obtain a whole-machine GPU `PROBE PASS` for this tree. Materialize inputs and destinations before the call, exercise every dispatch family at real workload shapes, synchronize after each invocation, and record the workload name and selected kernel. Smoke covers the full group, including the archived runtime-error cases in Worked Example.
- [ ] **Correctness** [VERIFY: correctness]: Run the unchanged full-group board judge on both destinations using §5. Smoke settles launchability. The judge settles values.
- [ ] **Architecture conformance** [VERIFY: ncu-direct]: From the smoke job's isolated device launch trace or runtime launch metadata, confirm the selected family and warp-derived block size for each family against Worked Example [ESTIMATE, starter source]. Record observed geometry with a job ID.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct]: The isolated CUDA activity trace after warmup shows exactly one student compute kernel per nonempty call [ESTIMATE, starter fused dataflow], with no extra preprocessing or reduction kernel. Use the card's CUDA activity collector as the NCU substitute and keep input creation, destination setup, and warmup outside the trace window. Record counts by workload with the probe verdict. Zero events fail this line even if outputs pass, as do extra launches.
- [ ] **Operand-path mechanism verification** [VERIFY: correctness]: Require a target-GPU `PROBE PASS` for the D0.4 fragment mapping across the applicable tensor-core lowerings, with [MEASURED, GPU job ID] evidence of each observed path. For shared staging, the report must identify both instruction families on the probability edge. Attach the SASS transcription as report evidence. Missing student mapping or an untraced side of a shared exchange leaves this line open. Record reference reconciliation separately under D0.4.
- [ ] **Reference-relative reading**: Record the full-group `device_median_ms` geomean, timing basis, and `T_student / T_b` against the [MEASURED] reference in Worked Example. The first green establishes the student baseline. The absolute target in §0 is the run stop threshold, with M0 acceptance governed by the preceding checks.

**Gate rulings**

- **PASS** records one line with [MEASURED, GPU job ID] per passing check. A timing pass with a missing mechanism check leaves M0 open.
- **N/A** removes a structurally inapplicable line discovered at runtime. A missing tool or failed job is an observation failure.
- **DEFERRED** requires a measured same-envelope reference (or the template's marked first-principles substitute when unavailable), measured non-response to local levers with a mechanism explanation, and a named later gate whose change would falsify that explanation if the metric stayed red. Correctness and structural completion are rigid. M0 is the last gate here and has no deferral receiver.
- **INFEASIBLE** follows §6 after metric-by-metric comparison. Finalize every outstanding line under the four-state rules. A false architecture predicate with no receiver goes back to meta with its trace and resource evidence.

## 4. Known dead ends

The student ledger has no rows. The run log records an iteration-zero exit caused by the missing milestone. The NCU preflight could not load the workload input dependency `packaging` (job 1796479178). Classify a recurrence during a smoke or evaluation as a job-environment failure with its traceback. There is no student hardware result from this run.

## 5. Global correctness / performance gate

- Use `eval/leaderboard.py` and the workload-specific `tolerance` in `eval/leaderboard/problem.json`. In this group the finite-value predicate is `|actual − ref| ≤ 0.01 + 0.01 × |ref|` with matched ratio at least `0.99` per output [MEASURED, harness configuration readback]. Negative infinity is accepted where the reference agrees. Preserve the harness shape, dtype, runtime, and integrity checks.
- A healthy result gives valid timing activity and a positive finite device reading for every workload. Partial group timings and a different timing basis cannot establish the target ratio. Retain per-workload data for attribution and use the full-group geomean for performance.
- If the trace is empty or incomplete, distinguish a launch failure from a failed timing collector before changing the kernel. If the trace contains extra launches, inspect preprocess and merge stages. If a launch passes but the values fail, inspect LSE and output independently to distinguish causal bounds or scale errors from value accumulation and writeback errors.

## 6. Rules

- Delivery granularity is the student's choice. Sub-decisions have build self-checks, and only the closing gate has acceptance. Submit M0-gate on its own. Before first green, NEUTRAL commits record local probes. After green, measure each change once or reuse the same tree's last KEEP reading for a notes-only gate. Mark every reading [MEASURED, source] and every projection [ESTIMATE].
- Revert clear regressions beyond noise. Bundle records join constituent IDs with `+` and state shared register, shared-memory, synchronization, and tile budgets. Each bundle has one measurement and one verdict. A reverted bundle supplies evidence against the combination. Unbundle to attribute a failure to its members.
- Mount high-risk runtime mechanisms individually with smoke between mounts. If the same multi-decision bundle FAILs whole-machine twice in a row, unbundle it and identify the failing slice before retrying.
- The ABI and topology freeze when M0 passes. Treat stage depths in Worked Example as starting settings. Any later tuning must have an explicit decision in the graph.
- Read the working tree's `kernel.py`, the declared local `prior/` sources subject to their file licenses, the milestone, the read-only harness, and the authorized hardware KB. Keep the starter's SPDX notice if reusing its Apache-2.0 code. Original optimized reference sources, equivalent upstream implementations, other branches, and copied online code are forbidden. The milestone carries contracts and decisions. The submission is subject to the harness source, import, and integrity checks, and a violation voids it.
- Before declaring INFEASIBLE, provide a metric-by-metric reference and resource comparison plus a reachability counter-proof. A metric the ref meets in the same envelope cannot prove infeasibility. Only a meta diagnosis with `cause_class: INFEASIBLE` and BLOCKED reachability with `floor_opt > target × 1.20` can stop on that basis [ESTIMATE, policy cutoff].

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

- [MEASURED, card input readback] The group is `wl0`–`wl20` with 32 query heads, 8 KV heads, 128 features, and 4 query heads per KV head. All group Q/KV sequence lengths match by segment. The batch spans 1–36 sequences, concatenated lengths span 1–13,557, and the longest segment has 2,665 tokens. Use both actual offset arrays when a call has multiple sequences.
- [MEASURED, `arch_baseline.json` and `window.toml`] Board `T_b` is 0.0960649399 ms device geomean over all 21 workloads. [ESTIMATE, governor ledger and board per-workload SOL values] The configured 0.0001624965 ms target is about 0.16915% of that reference time. The proxy does not certify attainability.

Dispatch in the following order [ESTIMATE, source readback of the initialized `kernel.py`; geometry awaits a GPU trace].

| Family | Selection | CTA ownership and tile | Warps (threads) and starting stages | Smoke case |
| --- | --- | --- | --- | --- |
| One-token direct | Batch = total Q = total KV = 1 | One query head per CTA for each of two disjoint output roles, value copy or LSE reduction | 1 (32), 1 | wl1 |
| Short SIMT | Batch = 1, total Q ≤ 35, 0 < total KV ≤ 8 | One query token and head per CTA, key extent padded to the next power of two | 1 (32), 1 | wl0 |
| Short tensor-core | Total Q ≤ 128, 0 < total KV ≤ 128 | 16 MMA rows, 4 query heads sharing one KV head. Padded KV widths 16/32/64/128 give 4/2/2/4 query tokens per CTA for a single sequence, and 4 tokens per CTA for ragged batches | 2/2/2/4 (64/64/64/128), 1 | wl2, wl20 |
| Streaming tensor-core | Remaining group inputs | 64 packed rows from 16 query tokens and 4 heads, with later causal tiles dispatched first within each sequence. Mean KV length below 256 uses prefix/boundary widths 64/32, otherwise 128/64 | 4 (128), starting stages 2 below 256 and 1 otherwise | wl16, wl4 |

[MEASURED, `prior/official-feedback.json`] Archived official submission 107940 timed 17/21 and reported runtime errors on wl3, wl8, wl14, and wl19. The highest-scoring incomplete archived submission 107655 scored 0.852834 and timed 20/21, with a runtime error on wl2. Include all of these in the first smoke, then use the full-group correctness gate before accepting the baseline. The archived failures do not establish which mechanism failed in the current starter.
