# Ragged causal GQA milestone

## 0. Problem statement and target

- Compute batched ragged causal grouped-query attention prefill and per-query, per-head base-2 log-sum-exp. The fixed workload group is in the Worked Example.
- Correctness uses the card’s eager definition reference. The architecture/scoring baseline is the board’s `T_b` [MEASURED] 0.09891694713202798 ms geometric mean on B200, archived in `arch_baseline.json`. Use `eval/bench.py`, `eval/ncu_run.py`, and the unchanged call boundary in `window.toml`.
- `target_ms: 0.0001097120` and `target_window: device` are set by the run configuration. [ESTIMATE] The equivalent ratio is approximately 901.61 from the archived scoring baseline divided by this stop line.
- Official objective [MEASURED] At least the public B200 leader’s SOL of 0.965848 with the entire workload group timed. Official results determine promotion. The local stop line uses the card’s device window.
- Hardware [ESTIMATE] B200 specification bounds apply to every candidate. Use SM100/SM100a, 148 SMs, a normalized ceiling of 1.0, and the diagnosis’s dense BF16 peak of 2.25 PFLOP/s per B200. Use GB300/SM103 for correctness, compatibility and diagnostic profiling.
- Resource ceilings [ESTIMATE] 48 KiB default or 227 KiB opt-in shared memory per CTA and 228 KiB per SM. Count padding and all pipeline buffers. Respect 65,536 registers per SM, 255 per thread, 64 warps, 2,048 threads and 32 CTAs per SM, 1,024 threads per CTA, a portable cluster limit of 8 CTAs, and 512 TMEM columns per SM at the target allocation granularity. Include concurrent CTAs. Budget all HBM allocations within 180,000,000,000 bytes including native workspaces and runtime headroom. For persistent grids, split counts and per-SM workspaces, clamp `FK_TARGET_SMS` to the queried SM count and use the queried count when the override is absent. Derive the device architecture at runtime.

## 1. Problem contract (Math Spec)

- Destination-passing interface `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)`.
- `q` and `output` have logical shape `[total_q, H_q, D]`. `k` and `v` have logical shape `[total_kv, H_kv, D]`. These tensors are BF16. The INT32 offset vectors partition the token axes into corresponding requests. `sm_scale` is an FP32 scalar and `lse` is FP32 with logical shape `[total_q, H_q]`.
- For a request of query length \(Q\) and KV length \(K\), query row \(i\) sees key positions \(j < i+1+K-Q\) within that request. Each query head uses KV head \(\lfloor h/(H_q/H_{kv})\rfloor\). The logit is the scaled Q·K dot product. The output is the softmax-weighted sum of V, and LSE is the natural log-sum-exp of the valid logits divided by \(\ln 2\). An empty query segment has no output rows. An empty KV segment yields zero output and negative-infinity LSE per the definition.

## 2. Decision DAG + phase order

- **M0** → `D0.1` → `M0-gate`. The seed supplies the runnable topology. Close short-request coverage before using this foundation for speed decisions.
- **Starting tree** [MEASURED] `kernel.py` and Apache-2.0 `prior/submission.py` match the source hash of official seed 107416 in `prior/B200_CAMPAIGN.json`.
- **Gate baseline** [MEASURED] The frozen B200 reference has a positive device latency for every row in the card. The archived baseline has timing coverage and no per-kernel NCU counters. The M0 mechanism line uses full reference-equivalent coverage and positive, matched call activity as its lower-bound check.

## 3. Decision details

### D0.1 Replay and repair short single-request coverage

- **Action** — Replay the reported failure cases and same-shape controls from the verified seed using the two checks below, then evaluate a separately sourced, shape-gated ATen path on official B200.
  - For each Worked Example replay row, run the card’s `eval/bench.py --mode correctness` in a fresh process scoped by `FK_LB_WORKLOAD_SCOPE`. Use the card’s generated tensors and recorded offsets and scale. Record UUID, source hash, selected route, shapes, strides, dtype, alignment, offset metadata, device/stream and runtime prerequisites. Capture the first-call and synchronized verdicts for both outputs.
  - In a separate fresh process per row, run `eval/bench.py --mode perf` with the same scope. Record whether its correctness setup reaches timing, then track the selected timer, warmup, activity discovery, timed sequence matching and positive device spans. Preserve the card’s integrity checks. Use B300 results to diagnose the failed stage.
  - Test an [ESTIMATE] ATen candidate selected by the bounded, nonempty single-request predicate in the Worked Example. Preserve the seed routes outside that predicate. Use GPU arithmetic for the causal grouped result and base-2 LSE and write both caller-provided destinations on the current stream. Replay the same cases on an independent candidate commit, run the full card, and have the coordinator evaluate it as a distinct official B200 trial against the verified seed. Record the official timed count and per-UUID outcomes.
- **Purpose** — Isolate correctness or launch failure from loss of timed device activity and test whether replacing the tiny custom launch route repairs full B200 coverage.
- **Trigger condition** — The best incomplete seed and latest completed trial each report a short-request runtime failure with empty detail and have timed same-shape controls. See the official submission records in the Worked Example. The ATen trial tests this reported failure pattern even if it does not reproduce locally.
- **Cost** — [ESTIMATE] ATen introduces multiple launches and bounded global temporaries. Their device span can grow through launch gaps and extra memory traffic. Inspect compiled resource metadata where available and account for ATen/native workspace within the B200 ceilings above. Any missing or invalid official workload falsifies the coverage hypothesis. A slower full-coverage official result loses promotion to a faster verified full-coverage artifact.
- **Depends on** — None. This is the root decision.
- **Verification** — [VERIFY: correctness] Both destinations pass the card judge. Use the timing and smoke evidence at M0 Gate to verify the route and activity.

**M0 topology contract for the affected route**

| Scope | Ownership, precision and lifetime | Evidence |
|---|---|---|
| Seed short route | One Triton launch per call, with direct one-key or tiny reductions and no MMA-to-MMA intermediate. The kernel owns its per-query results through the destination stores. | Seed source and recorded MMA operand ledger in `prior/submission.py`. |
| ATen candidate | The call owns the FP32 short-request temporaries. FP32 scores with the causal mask feed normalization and LSE. FP32 probabilities feed the value reduction. The BF16 output and FP32 LSE write into the caller’s destinations. The call allocates local temporaries, fully defines them before consumption, and orders their producers and consumers on the current stream. Shared-memory and TMEM use inside library kernels is governed by their SM100 implementations. | [ESTIMATE] Verify launch sequence, destination writes, scratch and build compatibility. |
| Outside the candidate predicate | The verified seed supplies the existing dispatch, CTA mapping, resource inventory and intermediate storage. | Source-hash match and full-card smoke. |

- [SYNC: none] [GATHER: none] [PHASE: none] The changed dispatch and short-request arithmetic add no custom cross-role handoff, indexed feed stream or same-role consumer warpgroup schedule. The ATen intermediates cross library launches through global tensors. The changed route introduces no custom register-resident or shared-memory MMA exchange.

### M0 Gate

- **Prerequisite** [VERIFY: ncu-direct] Obtain a passing whole-machine smoke certificate. Every delivered route lowers at a real card input and completes its launch, with the bounded short route and its same-shape controls exercised.
- **Correctness** [VERIFY: correctness] Both output tensors pass the unchanged full-card judge. Confirm data-flow continuity with the card’s fresh inputs and both destination writes.
- **Architecture conformance** [VERIFY: ncu-direct] Check the replay’s launch trace for the candidate branch on eligible inputs and the seed branch outside the predicate. Confirm the branch’s SM100 compatibility and applicable B200 resource ceilings from build metadata and the resource ledger.
- **Mechanism-verification line** [VERIFY: ncu-direct] Match a nonempty candidate activity sequence in each timed replay call and record its positive device span. Require the unscoped gate evaluation to match the archived reference’s full workload coverage [MEASURED]. Missing replay rows or unmatched timed calls leave this line open. Official promotion requires full timed coverage in the B200 report.

Gate rulings apply by line. **PASS** records the measured reading in one line. **DEFERRED** requires a same-envelope reference reading, measured nonresponse of the current levers with mechanism attribution, and a named receiving milestone with a falsification test. **INFEASIBLE** requires the metric-by-metric reference comparison in Rules. **N/A** removes a structurally inapplicable line with its reason. Correctness and architecture completion are binary. M0 is the only phase here and must resolve its mechanism line at closure.

## 4. Known dead ends

- The current student trajectory is empty. The prior official short-path variants motivate the replay controls in the Worked Example.

## 5. Global correctness / performance gate

- Use the card’s SOL judge on BF16 output and FP32 LSE. [MEASURED] The frozen harness applies `atol = 0.01`, `rtol = 0.01`, and `required_matched_ratio = 0.99` per output. Matching negative infinities are allowed. Use the saved card inputs and every official workload.
- Track correctness, launch completion, activity discovery and timed-sequence matching. Time only the card’s declared window. Official full-coverage B200 SOL determines campaign ranking. M0 has a coverage and mechanism gate.

## 6. Rules

- A delivery commit may contain any dependency-legal slice. During build, a sub-step uses a compile check and a contract probe and is recorded NEUTRAL. Submit the gate as its own ledger row. After first whole-machine PASS, record one whole-machine reading per functional commit and preserve the best verified result within measurement noise. Record shared budgets and composite decision IDs for any bundled delivery. Mount high-risk runtime mechanisms individually with a smoke check on each mount.
- If the same multi-decision bundle FAILs whole-machine twice in a row, unbundle it before retrying. A temporary conservative implementation requires a `[PLACEHOLDER: …]` ledger entry and a subsequent `[RESTORED: …]` entry before gate acceptance.
- Label readings `[MEASURED]` with a job, probe, card or official result and predictions `[ESTIMATE]` with their basis. Preserve the calling signature, timed window and all integrity checks. Freeze the selected M0 contract after its gate.
- Read the card, permitted workspace and prior sources, and certified `hw_kb/` entries. Follow source licenses for reuse. Public material may inform mechanism descriptions in original words. Keep online code, hidden oracle or competitor bodies, and kernel implementation bodies out of the milestone and probes. Reject copied code or harness modifications during review.
- An INFEASIBLE ruling needs a same-envelope metric-by-metric comparison to the reference and a reachability counter-proof. Only the driver’s diagnosis path can stop the run. Its configured disproof rule is [ESTIMATE] `floor_opt > 1.20 × target` in the same timed window.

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

[MEASURED] Frozen card geometry in `eval/leaderboard/problem.json` uses 32 query heads, 4 KV heads and head dimension 128 throughout.

| Workloads | Requests | Total queries | Total KV tokens |
|---|---:|---:|---:|
| wl0, wl6, wl10 | 1 | 6 | 6 |
| wl1, wl7, wl11 | 1 | 1 | 1 |
| wl2, wl8, wl9, wl12, wl13 | 1 | 34 | 34 |
| wl3 | 3 | 172 | 172 |
| wl4 | 33 | 16294 | 16294 |
| wl5 | 27 | 12251 | 12251 |
| wl14 | 15 | 969 | 969 |

[MEASURED] Official B200 seed **107416** reported **0.857106**, with **14/15** timed and `wl0` at `RUNTIME_ERROR`. The latest completed trial **107836** reported **0.849695**, with **14/15** timed and `wl1` at `RUNTIME_ERROR` after it rerouted the short multi-key case to the BF16 matrix route. Both failures had empty detail. The timed same-shape peers motivate a per-UUID replay of the seed, followed by a library-route candidate in place of another scalar or BF16 tile change. Source [B200 campaign record](prior/B200_CAMPAIGN.json).

[MEASURED] B300 preflight job 1795841142 captured a warmed `wl0` kernel launch in NCU. Fresh-process correctness and timed activity on official B200 remain the open checks.

| Replay role | Scope | UUID |
|---|---|---|
| Failure in 107416 | wl0 | `ebf7188b-4b31-4746-b57b-fa25b53f5e3e` |
| Same-shape control | wl6 | `bc3eb7f5-4695-4087-9683-146d3864843a` |
| Same-shape control | wl10 | `53aaac2c-44a8-478e-ad97-96cb90372730` |
| Failure in 107836 | wl1 | `9350509c-c2da-4d5e-9585-dec9aff01725` |
| Same-shape control | wl7 | `3860876f-aa97-4b4c-8016-592689ef76ef` |
| Same-shape control | wl11 | `121a7fdc-3a6a-4c84-8481-233af59214d6` |

- [ESTIMATE] Candidate predicate: one request and `0 < total_q <= total_kv <= 8`, with the card’s valid tensor contract. The KV cap comes from the seed’s tiny-key regime. This domain includes both reported failures and all replay controls. Drive the predicate from input metadata. At the cap, budget up to 1 MiB of explicit call-local tensors based on FP32 head-expanded Q/K/V, scores, probabilities and value reduction, plus output conversion. Account for library workspace and allocator overhead within the overall B200 HBM budget.
