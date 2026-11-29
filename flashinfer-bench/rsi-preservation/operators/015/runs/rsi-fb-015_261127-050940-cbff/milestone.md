# Paged causal GQA prefill milestone

## 0. Problem statement and target

- Operator — batched grouped-query attention prefill over ragged queries and a paged KV cache. The fixed dimensions and the complete frozen workload group are in Worked Example.
- Equivalence judge — the destination-passing `run` entry and the eager FP32 definition reference in `eval/leaderboard/problem.json`. The frozen judge and timer run via `eval/bench.py` and `eval/leaderboard.py`. The profiling entry is `eval/ncu_run.py`.
- Timing reference — the SOL-ExecBench board's B200 scoring baseline `T_b` from `arch_baseline.json`, **0.546704142 ms [MEASURED]** geometric mean over the complete group. Both sides start with the inputs in `window.toml` and return the two definition outputs. Time the CUPTI span of one call with L2 flushed before the call, including the span across any internal launches. The card allocates the destination tensors before the call.
- Target — the governor's reference-to-target ratio of **1.20 [ESTIMATE, policy factor]**, giving **0.455586785 ms [ESTIMATE, measured reference divided by the factor]** in the device window.
- Hardware — official B200 at SM100/SM100a with 148 SMs, and local GB300 at SM103 with 152 SMs [MEASURED, run device context]. The card locks graphics at 1500 MHz and verifies memory at 3996 MHz [MEASURED, locked local preflight job 1795756276]. The B200 device profile lists 8 TB/s nominal memory bandwidth [ESTIMATE, nameplate ceiling]. Locked sustained bandwidth and BF16 throughput are unavailable for this run. Query device properties for resource-sensitive launch decisions and compile portable Triton source for the active device.

target_ms: 0.455586785
target_window: device

## 1. Problem contract (Math Spec)

Use the following contiguous tensor ABI, with axes in storage order. Let `Q` be the total query count, `Hq` and `Hkv` the query and KV head counts, `D` the head dimension, `P` the page count, `S` the page size, `I` the length of the page-index array, and `B` the request count.

| Name | Shape | Dtype |
|---|---|---|
| `q` | `[Q, Hq, D]` | BF16 |
| `k_cache`, `v_cache` | `[P, S, Hkv, D]` | BF16 |
| `qo_indptr`, `kv_indptr` | `[B + 1]` | int32 |
| `kv_indices` | `[I]` | int32 |
| `sm_scale` | scalar | FP32 |
| `output` | `[Q, Hq, D]` | BF16 |
| `lse` | `[Q, Hq]` | FP32 |

For each request, let `Lq` and `Lk` be its query and logical KV token counts. A query at local position `i` sees the first `clamp(i + 1 + Lk - Lq, 0, Lk)` logical tokens of that request. Resolve each logical token through that request's segment of `kv_indices`, retaining its slot within the physical page. Query head `h` uses KV head `floor(h / (Hq / Hkv))`.

For a visible token `j`, its logit `x_j` is `sm_scale` times the dot product of that query and the corresponding key. The output row is the softmax-weighted sum of the corresponding values, rounded to BF16. The LSE is `ln(sum(exp(x_j))) / ln(2)`. An empty visible set has an exactly zero output vector and negative-infinite LSE. The entry takes arguments in the listed order and writes both supplied destinations on the calling stream.

## 2. Decision DAG + phase order

| Phase | Delivery order | Closure |
|---|---|---|
| M0 — runnable architecture | D0.1 → D0.2 → D0.3 | M0-gate |

- Build the destination ownership and output path first, then verify the grouped compute topology, then settle the long-context producer/merge handoff. Start from the checked-in `kernel.py`, whose SHA-256 matches `prior/submission.py` in `prior/SOURCES.json`.
- The seed is a source of starting decisions. The manifest records its license as unknown, so use its in-tree mechanisms without copying source into the milestone or a probe. The board baseline provides the timing anchor. It contains no NCU signature. The available GB300 preflight covers the seed's representative short route only.

## 3. Decision details

### M0 — foundation

#### D0.1 — Destination ownership and empty-prefix writes

- **Action:** Keep disjoint owners for the empty query prefix and active suffix of each request in the seed's main launch, and make every empty-prefix tile use the existing predicated contiguous store path for both destinations. Update the output paths reachable from both host launch routes and retire descriptor construction for empty writes. Preserve direct active writes and the split route's merger ownership.
- **Purpose:** Close the DPS data flow for ragged requests and give both targets a common empty-output path. The empty writer can cover the leading rows without touching Q, K or V.
- **Trigger condition:** First delivery on the seeded tree. Apply the empty-row contract whenever the right-aligned visible set is empty, including requests with no KV tokens and tiles spanning request boundaries.
- **Cost:** The ordinary store path issues per-element stores over empty tiles. Removing descriptor setup also removes its separate output-store instruction path. The latency difference is unmeasured.
- **Depends on:** root

[VERIFY: correctness] Run the current entry through the smoke probe on the short, grouped and split fixtures in Worked Example. A separate correctness probe can prefill the destinations with sentinels, then require exact zero output and negative-infinite LSE on empty rows and observe a written active row.

#### D0.2 — Grouped active attention

- **Action:** Retain the seed's work assignment by active query tile and KV head, with a direct FP32 reduction for the very short regime and a CTA-local grouped online reduction otherwise. Keep the query tile stationary and stream visible KV tiles. Use the starting geometry in Worked Example.
- **Purpose:** Share each gathered KV tile across its query-head group and keep score weights and partial statistics local to the CTA.
- **Trigger condition:** The direct reduction applies at or below the short dispatch bound in Worked Example. The grouped reduction applies above that bound and is also the producer core of the long route.
- **Cost:** Grouped compute keeps Q, the FP32 accumulator and FP32 row statistics live across the key scan. BF16 weights enter the second dot, introducing operand rounding. The exchange buffer and staging consume shared memory.
- **Depends on:** ⇐ D0.1

[SYNC: none] [PHASE: none] [GATHER: serial]

- Feed and issue order — read the current tile's logical page IDs before forming K and V addresses. Vectorize over the tile and reuse the page IDs for both operands. This is a demand gather with parallel lanes inside a tile. Its address dependency lies before that tile's compute, and independent CTAs provide latency cover. There is no explicit producer warp, lookahead stage or inter-consumer handoff in this topology.
- Precision and live set — keep the running maximum, weight sum and value numerator in FP32 with base-two logit units. Convert the scale on the host once. During the score segment, Q and running state coexist with the current K and FP32 scores. During normalization the FP32 score face ends at the BF16 weight conversion. During the value segment, keep the BF16 weight face, current V and the running state. The nonpersistent live set is bounded by one key tile of addresses, K or V, and one score or weight face, plus row temporaries [ESTIMATE, source-level lifetimes]. Release obsolete score/address temporaries before increasing overlap. Report spill that persists after tightening these lifetimes to meta before changing topology.

| Consumer | Producer orientation → required operand | Exchange ruling and lifetime | Access atoms and falsifier |
|---|---|---|---|
| Weight × V dot | Query-head rows × key tile in the score accumulator → query-head rows × key tile in dot-A fragment ownership | [SOURCE: smem] Compiler-managed CTA-local BF16 weight face, live from conversion through the current value dot. The compile reading shows a layout conversion through shared memory. | `stmatrix` write and `ldmatrix` read [MEASURED, compile-only reading of the seed's grouped direct forms]. A final compiled form without the corresponding weight-face allocation/load falsifies this transcription. |
| Score and value dot input staging | Current Q, K or V tile → compiler's distributed dot operand layout | [SOURCE: smem] Compiler-owned input staging as required by lowering, with no source-owned supply ring or allocation carried across CTAs. | Matrix reads appear in the grouped compile reading. Per-input write-atom attribution is [ESTIMATE] where the reading is incomplete. Confirm with the final compilation report before imposing an atom or shared-memory band. |

[VERIFY: correctness] Verify actual page indirection by permuting physical page rows and updating the page IDs to preserve the same logical history. The output and LSE should agree before and after permutation. Record the grouped compiled lowering on both targets with the launch signature and compute parameters used by the delivery.

#### D0.3 — Long-context split handoff

- **Action:** Retain the seed's conditional split of long KV histories for requests with few active rows. Feed FP32 per-split state to a same-stream merger, and size the resident worker pool using the active device's queried SM count in place of the literal wave floor.
- **Purpose:** Expose parallel work in the long, low-query regime while allowing other requests in the same batch to write directly. Keep the producer/merge ABI stable across devices.
- **Trigger condition:** Use the long dispatch and per-request split predicates in Worked Example. Submit split tasks only for rows in the active suffix, and direct-write each eligible unsplit row from the producer.
- **Cost:** The long route adds a launch, FP32 scratch writes and reads, and partial-state rescaling. The persistent worker pool can have tail imbalance. Bound the launch by enumerated work and the seed's shape-derived guard.
- **Depends on:** ⇐ D0.2

[SYNC: none] [PHASE: none] [GATHER: serial]

- The producer uses D0.2's within-CTA issue order. Request boundaries and logical page IDs are read on demand. The same stream orders the producer and merge launches. The merger uses FP32 for rescaling the partials to a common maximum, summing numerator and denominator, and producing the final output and base-two LSE.

| Intermediate | Producer | Storage and ownership | Consumer and ordering |
|---|---|---|---|
| Split value numerator, maximum and weight sum | Long-route attention CTA for a particular split, request, active local row and query head | Host-allocated device FP32 scratch indexed by those logical coordinates. Each assigned slot is fully overwritten by its producer. Unused padding and out-of-domain slots may remain uninitialized. A split with no visible values supplies neutral weight and numerator. Physical stride is in Worked Example. | The same-stream merger reads only slots for a participating request and its assigned splits after the producer launch. It writes the final split-owned rows. A valid read of an unassigned slot or a stale output on a perturbed active row falsifies the handoff. |

[VERIFY: correctness] Exercise split and unsplit requests in the same call, check both destinations against the frozen judge, and verify the split-produced output responds to a change in the referenced V values.

### M0 Gate

- [ ] **Whole-machine smoke certificate** [VERIFY: correctness] — before submitting the gate row, use the existing GPU probe channel to run the current entry at the real short, grouped and long fixtures in Worked Example. Synchronize and record `PROBE PASS max_diff=n/a` once every delivered launch completes.
- [ ] **Full-group correctness** [VERIFY: correctness] — the frozen board judge passes both destination tensors for every workload. Run `M0-gate` as a standalone row using the frozen card.
- [ ] **Mechanism-verification line — output ownership and page feed** [VERIFY: correctness] — the sentinel probe finds exact empty-row zero and negative-infinite LSE, the page-remapping probe preserves both outputs, and a perturbation of referenced V changes the corresponding split-owned output while leaving LSE and empty rows intact. Record the actual probe verdicts on the delivery tree. An end-to-end PASS with a failed mechanism check leaves M0 open.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] — check the expected main-only and producer-then-merger launch sequences in the delivery's profiler or CUDA trace. Use the preflight launch footprint in Worked Example for the representative short route and the source-derived two-launch expectation for the split fixture. Check grouped dot lowering and its CTA-local exchange in the compile report. Treat the preflight's resource counts as observations and use spill and resource limits for attribution.
- [ ] **Indirect-feed diagnostic** [VERIFY: ncu-direct] — record `stall_long_sb` for the gather route if profiling is available. The architecture reference has no stall signature, so the reference-band comparison is structurally unavailable. The page-remapping correctness probe supplies the binding mechanism check. The seed preflight's observed short-route range in Worked Example is advisory on that route only.
- [ ] **Timing coverage** — require positive finite device timings for every frozen workload in `performance.workloads` and the `cupti_kernel_span` basis. Record the complete geometric mean in the gate ledger [MEASURED, gate job]. The global target in §0 controls the run's stop condition. M0 closes on correctness, conformance, mechanism and timing coverage.

Per-line rulings:

| Ruling | Evidence and closure |
|---|---|
| PASS | Record the job or probe and its passing observation in one line. |
| N/A | Remove a structurally inapplicable line when runtime scope or toolchain evidence establishes inapplicability. |
| DEFERRED | For an applicable performance mechanism only, require a same-resource reference reading, measured local nonresponse with its explanation, and a named later gate and receiver with a falsification test. Correctness and structural completion are binary. |
| INFEASIBLE | At the last structural gate, resolve every deferred line as PASS or report INFEASIBLE with the Rules evidence and stop through the meta diagnosis channel. M0 is currently the last gate. |

## 4. Known dead ends

| Decision | Observed student failure | Retry precondition |
|---|---|---|
| — | Student ledger empty at iteration 0 [MEASURED, run log and `student/status.jsonl`]. | — |

The archived seed's standalone B200 record timed 33 of 38 workloads [MEASURED, `prior/baseline-b200.json`]. Its collection record separately flags missing timing activity on the two fixtures identified in Worked Example. These records establish incomplete coverage. The cause remains unmeasured.

## 5. Global correctness / performance gate

- Use `eval/leaderboard.py` and each workload's frozen tolerance. The card defaults are `max_atol = 1e-2`, `max_rtol = 1e-2`, and matched fraction at least `0.99` [MEASURED, frozen judge and workload metadata]. A finite element matches if its absolute error is within `max_atol + max_rtol × |reference|`. The card allows matching negative infinities. NaNs and unmatched infinities fail the sanity check. Use both fixed output shapes and dtypes.
- Compare performance using the full-group geometric mean in the device window. The reference and derived target are in §0. Use the locked local metric for comparative development and B200 for official coverage and scoring.
- If timing coverage is incomplete, start with the named workload and inspect the card's launch and activity records. For a correctness miss, localize empty-prefix ownership, the right-aligned cutoff, physical page resolution, or split slot initialization before changing accumulation precision. Diagnose `stall_long_sb` in the gather path and use local-memory sectors to diagnose spill when those counters are available.

## 6. Rules

- Deliver within the DAG and preserve the frozen entry, judge and timing boundaries. Intermediate build commits use compilation and local GPU probes, and are recorded as NEUTRAL through the build phase. After green, record one reading per code commit and its provenance. Submit each gate on its own row.
- Revert a clear regression above measurement noise. For a declared companion group, intermediate states have coarse hygiene after green and performance is settled at the closing gate. Join the IDs of bundled decisions with `+` and name their shared budgets and knobs. A REVERT applies to the bundle; record the composite ID and unbundle to attribute a member.
- Smoke every newly mounted high-risk launch mechanism separately. If the same bundle fails the whole machine twice, unbundle before retrying. If a temporary form is needed after those failures, record `[PLACEHOLDER: D<x>.<y> → <real form>]` and record `[RESTORED: D<x>.<y>]` on restoration. Close the placeholder ledger before a gate. If coupled restoration is later declared, deliver it as a step package, with `part k of n` first in each change and `n ≤ 4` [ESTIMATE, policy cap].
- Mark GPU readings [MEASURED] with their source and expected quantities [ESTIMATE] with their derivation. Fixed ABI and workload dimensions are card metadata.
- Read the current workspace, frozen card, in-tree prior, hardware KB and policy-permitted installed DSL sources. Reference implementation trees outside the card, other branches, upstream equivalents and oracle code are forbidden by the card's L0 fence. The harness rejects fence and tampering violations. Keep kernel bodies out of milestone text and hardware interface examples in the KB. Any reused code must have permission in its license.
- An INFEASIBLE ruling requires a metric-by-metric reference comparison and a reachability counter-proof. A metric met by the reference within the same resource envelope is insufficient. The driver stops only through meta's `cause_class: INFEASIBLE` with reachability BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, policy factor].

**Template §B — tightness rules for performance metric lines**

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

Fixed dimensions from the card definition are `Hq = 32`, `Hkv = 8`, `D = 128`, and `S = 1`, so each group has four query heads and each page is one KV token. The trace shapes below are the exact frozen `eval/leaderboard/problem.json` group [MEASURED, card metadata].

| Workload | len_indptr | total_q | num_kv_indices | num_pages |
|---|---:|---:|---:|---:|
| wl0 | 2 | 34 | 1 | 2 |
| wl1 | 2 | 1 | 34 | 51 |
| wl2 | 29 | 13515 | 28 | 2 |
| wl3 | 33 | 12734 | 33 | 86 |
| wl4 | 2 | 16 | 3 | 87 |
| wl5 | 3 | 78 | 4 | 13719 |
| wl6 | 53 | 10749 | 99 | 20585 |
| wl7 | 12 | 8981 | 16 | 20585 |
| wl8 | 31 | 4803 | 66 | 111721 |
| wl9 | 41 | 8140 | 104 | 136181 |
| wl10 | 4 | 202 | 7 | 174706 |
| wl11 | 44 | 6558 | 101 | 175078 |
| wl12 | 13 | 1286 | 35 | 178800 |
| wl13 | 2 | 178 | 3 | 59402 |
| wl14 | 5 | 70 | 13 | 222053 |
| wl15 | 13 | 7009 | 30 | 70149 |
| wl16 | 2 | 16384 | 3 | 25634 |
| wl17 | 2 | 42 | 3 | 13719 |
| wl18 | 2 | 398 | 3 | 14547 |
| wl19 | 3 | 14 | 4 | 181871 |
| wl20 | 17 | 6102 | 41 | 256226 |
| wl21 | 8 | 7419 | 25 | 270692 |
| wl22 | 2 | 2 | 3 | 13469 |
| wl23 | 5 | 134 | 10 | 383616 |
| wl24 | 39 | 7140 | 97 | 399096 |
| wl25 | 2 | 10447 | 1 | 2 |
| wl26 | 4 | 123 | 12 | 135698 |
| wl27 | 27 | 7786 | 74 | 397053 |
| wl28 | 2 | 2473 | 2 | 176551 |
| wl29 | 21 | 2002 | 67 | 508530 |
| wl30 | 2 | 30 | 1 | 2 |
| wl31 | 8 | 10393 | 17 | 395233 |
| wl32 | 11 | 4950 | 25 | 296392 |
| wl33 | 2 | 1171 | 4 | 439455 |
| wl34 | 2 | 5 | 2 | 682 |
| wl35 | 42 | 8298 | 143 | 605498 |
| wl36 | 2 | 17 | 2 | 552310 |
| wl37 | 18 | 3478 | 2560 | 716370 |

| Contract item | Starting value or verification fixture |
|---|---|
| D0.1 empty stores | Retain tiles of four query rows at `total_q ≥ 512` and one row below that boundary [ESTIMATE, seed dispatch]. The affine masked store handles full and partial tiles. |
| D0.2 direct and grouped routes | Direct FP32 for at most four page indices in the full call, with one query head per CTA. Otherwise tile four query rows × four linked heads by a full feature dimension. Start with 32 keys per beat, or 64 if `total_q ≤ 2` in the ordinary grouped dispatch. Start with four warps per CTA [ESTIMATE, seed parameters]. The grouped direct forms compile for both targets to BF16-input / FP32-accumulator `mma.sync`, with 13,312 and 22,528 bytes of compiler shared memory for 32 and 64 keys respectively [MEASURED, compile-only on the seed's one-request forms]. |
| D0.3 long route | At least 512 page indices in the full call selects the long launch route. Split a request with at least 512 KV tokens and at most 16 active rows. A split covers up to 128 keys with a 64-key beat. Unsplit requests in the long route keep a 32-key beat. Scratch axes are `[max_parts, requests, 16, 32, 132]`, with 128 FP32 numerator elements, maximum, weight sum and two padding elements per slot [ESTIMATE, seed parameters]. Bound resident query tiles with the existing shape guards and substitute `ceil(2 × queried SMs / Hkv)` for the literal floor [ESTIMATE, seed-equivalent 37 tile groups on B200 and 38 on GB300 before the shape guards]. |
| Short and grouped smoke | `wl0` has 33 empty rows and one active row. `wl1` exercises the 64-key grouped direct form with one query against 34 KV tokens. `wl8` exercises the 32-key grouped direct form and multiple ragged requests [MEASURED, frozen indptrs and seed dispatch]. The seed preflight recorded one kernel per `wl0` call, block size 128 and grid size 66. Its local `stall_long_sb` ranged from 9.79 to 12.54 in the raw NCU units [MEASURED, job 1795756276]. |
| Split smoke and continuity | `wl37` includes a request with one query against 2509 KV tokens, alongside unsplit requests [MEASURED, frozen indptrs]. Expect one main launch followed by one merge launch [ESTIMATE, seed dispatch]. |
| Timing coverage cross-check | `wl5` and `wl8` were marked with missing timing activity in the archived B200 collection [MEASURED, `prior/baseline-b200.json`]. Require their new readings along with all other frozen workloads. |
