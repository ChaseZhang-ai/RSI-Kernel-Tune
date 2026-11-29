# rsi-fb-016 milestone

## 0. Problem statement and target

target_ms: 0.000109712  # [ESTIMATE] configured governor target from student/governor_ledger.jsonl
target_window: device

- **Operator** — Batched grouped-query attention prefill over ragged query and KV sequences with a bottom-right causal mask. The frozen card in `eval/leaderboard/problem.json` defines the workload group in the Worked Example.
- **Timing reference** — SOL-ExecBench T_b on B200 in `arch_baseline.json`, **0.09891694713202798 ms** device geomean [MEASURED, frozen board baseline]. The configured target is about **0.001109×** T_b [ESTIMATE, configured target divided by measured T_b]. Target reachability is open. `window.toml` defines the matched call boundary and `eval/bench.py` reports the device window over the full group.
- **Correctness reference** — The FP32 PyTorch definition embedded in the frozen card, judged by `eval/bench.py` with the official SOL tolerances. `eval/ncu_run.py` provides the single-workload NCU entry point where enabled.
- **Hardware and compiler** — `prior/HARDWARE.md` records local GB300 (`sm_103a`, stock Triton 3.6.0 and PyTorch 2.10.0) and official B200 (`sm_100a`, fbtriton 3.7.1 and PyTorch 2.9.0) [MEASURED, supplied profiles]. The local job preflight verified the graphics and memory clock lock of 1500 / 3996 MHz [MEASURED, job 1795757043]. B200 has nominal HBM bandwidth of 8 TB/s [ESTIMATE, target hardware specification]. Query the active compute capability and any SM count used for launch sizing. Use the local profile to establish comparability and the official B200 profile to qualify the ranked submission.

## 1. Problem contract (Math Spec)

- **DPS interface** — `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)`. The caller allocates the outputs. `q` and `output` are BF16 `[total_q, Hq, D]`, `k` and `v` are BF16 `[total_kv, Hkv, D]`, and `lse` is FP32 `[total_q, Hq]`, with axes in physical token/head/feature order when contiguous. Each INT32 offset vector has `batch + 1` entries and delimits its flattened token axis. `sm_scale` is an FP32 scalar.
- **Head and sequence mapping** — For each sequence, let its lengths be `Lq` and `Lkv`, and let `i` and `j` be its local query and KV positions. Query head `h` uses KV head `floor(h / (Hq / Hkv))`. The visible set is `J(i) = {j | 0 ≤ j < Lkv and j ≤ i + Lkv − Lq}`.
- **Outputs** — For `j ∈ J(i)`, the natural-domain score `s_j` is `sm_scale` times the dot product of the query and its mapped key. The output is the BF16 cast of `Σ_j exp(s_j) V_j / Σ_j exp(s_j)`. `lse = ln(Σ_j exp(s_j)) / ln(2)` is the FP32 base-2 log normalizer. The reference leaves zero output and negative-infinite LSE for empty KV segments. For a nonempty KV segment with an all-masked row the reference returns NaN output and negative-infinite LSE. The frozen card uses equal per-sequence query and KV lengths and its finite-value rules apply there.

## 2. Decision DAG + phase order

- **M0** — D0.1 (algorithm contract and first build) → D0.2 (hardware architecture and build self-check) → M0-gate (standalone acceptance). The entry contract fixes tile ownership and route eligibility before hardware paths are qualified.
- **Evidence anchors** — `arch_baseline.json` supplies board time and has an empty NCU signature. `loop.toml` disables NCU collection for the gate. The starting-source NCU preflight covers the tiny path only. It recorded one kernel per call with the block and grid in the Worked Example [MEASURED, job 1795757043]. Use direct GPU activity and compiled-kernel probe readings for the M0 conformance checks. The preflight serves as local corroboration.
- **Starting point** — `kernel.py` matches the Apache-2.0 `prior/submission.py` staged by the card. `prior/baseline-b200.json` reports timing for 14 of the 15 standalone cases [MEASURED, archived board record]. Full-group launch and timing coverage require fresh evidence on the delivered tree.

## 3. Decision details

### D0.1 Algorithm contract and qualified DPS dispatch

- **Action** — Qualify `kernel.py::run` against both declared target profiles and make the existing portable Triton route reachable when the accelerated Gluon API or target is unavailable. Preserve the inherited one-launch route families, grouped-head ownership and output contract.
- **Purpose** — Deliver an executable first build for the frozen ragged card. A call owns both outputs in one device launch, with no cross-kernel intermediate. On the packed paths a CTA owns a query tile and a KV head, keeps row state local and streams that sequence's KV tiles. Use FP32 logits, row statistics and accumulators, BF16 matrix operands where used, and the card's base-2 LSE.
- **Trigger condition** — Start here when the decision ledger is empty. Use the short specializations for their metadata regimes and the accelerated packed path only when its layout and target/compiler requirements hold. Qualify capability and API availability before dispatch. Keep the portable route usable when a supported target lacks the Gluon specialization, including when the optional Gluon imports are unavailable. Use live shape, stride and scalar metadata for dispatch and read ragged bounds from the supplied offsets on device.
- **Cost** — Each call checks route metadata. Packed CTAs pay for offset lookup and tile ownership. First use compiles the selected specialization on the active target.
- **Depends on** — None. ⇒ D0.2

[VERIFY: correctness] Build self-check — lower and launch the selected entry on a real frozen input for each route. Exercise the portable route under its compatibility condition as well. Preserve the standard `run` entry and write both caller-owned outputs.

### D0.2 CTA ownership and exchange topology

- **Action** — Qualify the inherited CTA geometry, operand paths and issue dependencies for each dispatch family at the starting values in the Worked Example.
- **Purpose** — Keep causal ragged tiles independent, reuse K/V across the grouped heads of a query tile, and keep score, probability, and partial-output exchange CTA-local.
- **Trigger condition** — D0.1's entry and route eligibility are available. Apply the Gluon topology to eligible contiguous batched inputs and use the inherited compiler-managed layouts for the ordinary Triton routes.
- **Cost** — The Gluon route holds one resident Q tile and a staged K/V pair ring in shared memory, with score, probability and output state in tensor memory. The softmax role carries FP32 row statistics and transient score/probability fragments in registers. The ordinary routes use compiler allocation for registers and operand staging.
- **Depends on** — ⇐ D0.1

[VERIFY: ncu-direct] Build self-check — record compiled launch metadata for each selected route and verify the CTA grid agrees with the Worked Example. Record a whole-machine smoke verdict on the delivered tree.

- **Orchestration** — Gluon streaming supply uses `[SYNC: mbarrier-pipeline]`. The ordinary Triton routes have no explicit cross-role handoff `[SYNC: none]`. For the packed routes, offsets are read once per CTA to obtain the sequence's KV interval `[GATHER: serial]`. Its start/end lookup precedes operand supply and is amortized across the tile stream. Within that interval K/V tile addresses are affine. The single-sequence specializations derive their bounds from input metadata `[GATHER: none]`. There is one softmax consumer group per Gluon CTA and no peer-consumer phase contract `[PHASE: none]`.

**Intermediate consumption-path ledger and buffer inventory**

| Consumer | Producer orientation and operand view | Ruling, access atoms and lifetime |
|---|---|---|
| Gluon score MMA, Q operand | Query token × grouped query head × feature maps to query rows × feature | [SOURCE: smem] Q descriptor bulk landing → shared-descriptor MMA read. CTA-owned and resident through its last score MMA [ESTIMATE, supplied source topology]. |
| Gluon score MMA, K operand | KV token × feature is viewed as feature × KV column | [SOURCE: smem] K descriptor bulk landing → shared-descriptor MMA read. Ring slot remains owned until consumption and the stage-release handoff [ESTIMATE, supplied source topology]. |
| Gluon value MMA, V operand | KV token × feature is viewed as KV column × feature | [SOURCE: smem] V descriptor bulk landing → shared-descriptor MMA read. The paired K/V slot is released after the value MMA consumes it [ESTIMATE, supplied source topology]. |

- **Score-to-probability exchange** — Scores are `query row × KV column` in FP32 tensor memory, consumed by scalar softmax. The resulting BF16 probabilities have that same orientation and live in tensor memory as the value MMA's A operand. Softmax produces a new operand, so this exchange does not alias the score accumulator into an MMA source. The compiler owns layouts and staging for the ordinary routes [ESTIMATE, supplied source topology].
- **Issue order and live sets** — Q readiness precedes the score prologue. A steady-state issue beat starts the current score MMA before the preceding tile's value MMA and waits on the preceding tile's probability publication for that value MMA. The softmax role consumes the current score, then waits on the previous value result before any required rescale and current probability publication. Prior score reads finish before score-buffer reuse. Drain the final value result before normalization and the two stores. During softmax, the logical non-accumulator live set is one current score/probability tile, a row-statistic set and addressing/mask temporaries. End the FP32 fragment's live range when its BF16 probability representation is published. Output rescale may hold one output fragment and row correction factors. Use the source-derived byte budget in the Worked Example for shared operand buffers. If the compiled live set spills, check duplicate layout-conversion fragments and post-publication lifetimes before reporting the budget falsified [ESTIMATE, source-derived schedule and live-set bounds].
- **Topology falsification** — A different per-route launch count or CTA ownership, extra staging kernel, per-key-tile offset chase, or missing ready/release handoff falsifies the corresponding contract. Recheck the first diverging route or handoff against compiled artifacts and a focused probe.

### M0 Gate

1. **Whole-machine smoke checkpoint** — Before submitting `M0-gate`, obtain `PROBE PASS` on the delivery tree. Use `PROBE_REQUEST: notes/m0_smoke.py` to load the frozen card with `eval/leaderboard.py`, generate real inputs for every workload view, call `kernel.py::run` with the normal DPS outputs, and synchronize after each call. Record the workload and selected kernel for every nonempty call. Include a real-shape invocation of each delivered kernel route, including the portable compatibility route if it was not selected naturally. This checkpoint establishes successful lowering and completed launches without comparing values.
2. **Full-card correctness** [VERIFY: correctness] — Submit `M0-gate` alone with the whole frozen group selected. Both outputs pass the official judge on every workload under §5.
3. **Mechanism-verification line** [VERIFY: ncu-direct] — Direct launch footprint `kernel_count = 1` per nonempty call, with the route and grid matching the Worked Example [ESTIMATE, one fused DPS producer for each call]. Use CUDA kernel activity from a warmed, synchronized card invocation with inputs and outputs prepared outside the capture. This distinguishes the fused delivery from extra setup or output kernels. The local tiny-path preflight observed the same one-launch footprint [MEASURED, job 1795757043]. Record the per-workload activity in the smoke probe and act on the first mismatch even if correctness passes.
4. **Supply and feed verification** [VERIFY: ncu-direct] — This run has no same-route `stall_barrier`, `stall_long_sb` or `tensor_pct` reference band for the packed routes. Use the smoke probe together with compiled artifacts to check that the accelerated path retains the ready/release handoff and matrix operations for the score and value chains, and that the packed offset lookup sits outside the key-tile loop. Attach the observations to the probe verdict. Use the stall counters for attribution only if a comparable scoped reading becomes available.

**Four-state ruling**

- **PASS** — Record one line per satisfied gate item with measured job evidence.
- **DEFERRED** — Requires a measured reference meeting the metric in the same envelope, measured local nonresponse with attribution, and a named later gate with a mechanism and falsification condition. Correctness and structural completion are rigid. M0 is the last structural phase of this patch and must settle every applicable item.
- **INFEASIBLE** — Give a metric-by-metric reference comparison and the reachability counter-proof in §6 for a line that cannot close.
- **N/A** — Remove a line only when runtime evidence reveals it is structurally inapplicable to the workload. Resolve a missed applicable line before closing the milestone.

## 4. Known dead ends

| Decision | Measured symptom | Retry precondition |
|---|---|---|
| — | Empty student trajectory | — |

## 5. Global correctness / performance gate

- **Correctness** — The frozen SOL judge uses per-output, per-round matched ratio ≥ 0.99 under `|actual − reference| ≤ 1e-2 + 1e-2 × |reference|`, along with matching shape and dtype. The workload tolerance admits corresponding negative infinities and the judge rejects NaNs and other unmatched nonfinite results. These are the pinned `eval/leaderboard.py` and card settings.
- **Performance** — Report the gate's full-group geometric mean `device_median_ms` and its timing basis. The ratio uses the archived board T_b for the same group. Require a positive, complete set of per-workload device timings before forming the aggregate. M0 has architecture and correctness acceptance with timing recorded for later attribution.
- **Attribution** — On correctness failure inspect the first workload's paired offsets, head mapping, causal boundary, and both output checks. On launch-count or grid mismatch check dispatch and CTA ownership. On a missing timing activity first inspect the per-workload launch record and clock basis. Keep board and local timing records tied to their device and compiler profiles.

## 6. Rules

- **Delivery granularity** — Deliver one or more dependency-ready decisions per commit. Build substeps compile and self-check with GPU probes. Submit the closing gate as its own row after the smoke checkpoint. Freeze the DPS signature and resource topology at M0. A later declared decision may tune lever values with measurements.
- **Measurement and evidence** — Record one reading per evaluated tree and use `[MEASURED, job N]` for observed results and `[ESTIMATE]` for derived expectations. Pre-green build substeps are NEUTRAL when the driver skips evaluation. After a correctness PASS, preserve the watermark outside a declared companion group and treat differences within the driver's noise tolerance as parity.
- **Bundle ledger** — Join bundled decision IDs with `+` and record shared tile, resource and synchronization budgets. Attribute and revert a failed bundle under its composite ID. Require changed conditions for an unchanged-bundle retry and use narrower retries to isolate members.
- **Build failures** — When mounting a new high-risk runtime mechanism, mount it independently and obtain whole-machine smoke before mounting another. If the same bundle FAILs whole-machine twice in a row, unbundle it before resubmission. A temporary conservative form uses `[PLACEHOLDER: D<x>.<y> → <real form>]` and clears with `[RESTORED: D<x>.<y>]` before submitting the gate.
- **Source boundary** — Read the current workspace kernel, the staged `prior/`, card and harness, and the same-architecture `hw_kb/` and local DSL sources allowed by the harness. Reuse prior code under its source license. Public material may inform a mechanism in original words. Oracle source, other operator branches and unstaged equivalent kernel implementations are outside the student read set. Reject copied online code in a milestone, KB or probe and reject kernel implementation bodies in this milestone. Certify any hardware-interface KB example on GPU.
- **INFEASIBLE** — Give a metric-by-metric reference comparison. A reference meeting the metric with the same envelope defeats the claim. The measured and justified optimistic floor must exceed the target by the policy margin (`floor_opt > target × 1.20`) and reachability must be BLOCKED before a meta diagnosis of `INFEASIBLE` can stop the run.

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

Frozen axes transcribed from `eval/leaderboard/problem.json`. `Hq = 32`, `Hkv = 4`, `D = 128`, with eight query heads per KV head. Workloads grouped in a table row are distinct card cases.

| Workloads | Batch | Total Q | Total KV | Inherited route on the supported profile |
|---|---:|---:|---:|---|
| wl0, wl6, wl10 | 1 | 6 | 6 | Tiny reduction |
| wl1, wl7, wl11 | 1 | 1 | 1 | One-key reduction |
| wl2, wl8, wl9, wl12, wl13 | 1 | 34 | 34 | Single-sequence matrix tile |
| wl3 | 3 | 172 | 172 | Portable packed Triton |
| wl4 | 33 | 16294 | 16294 | Contiguous Gluon packed, long KV tile |
| wl5 | 27 | 12251 | 12251 | Contiguous Gluon packed, long KV tile |
| wl14 | 15 | 969 | 969 | Contiguous Gluon packed, medium KV tile |

| Route | Source-derived starting parameters [ESTIMATE] | Expected grid |
|---|---|---|
| One key | `batch = total_q = total_kv = 1`, one warp and one CTA per query head | `(Hq,)` |
| Tiny single sequence | `total_q ≤ 64`, `0 < total_kv ≤ 8`, one warp per query/head and next-power-of-two KV reduction | `(total_q, Hq)` |
| Other short single sequence | `total_q ≤ 64`, `0 < total_kv ≤ 64`, Q tile 16, KV tile `max(16, next_power_of_2(total_kv))`, four warps, initial stage count 1 | `(ceil(total_q / 16), Hq)` |
| Contiguous Gluon packed | `total_q ≥ 512`, `total_kv > 0`, Q tile 16 tokens × eight grouped heads, KV tile 64 below 4096 queries and 128 otherwise. Four softmax warps, one supply warp and one matrix warp. Initial ring depth 2. | `(packed_tiles × Hkv,)` |
| Portable packed Triton | Q tile 2 below 512 total queries, 8 below 4096, and 16 otherwise. KV tile 64, four warps, initial stage count 1 below 512 and 3 otherwise. | `(packed_tiles, Hkv)` |

- **Packed grid and buffer budget** — `packed_tiles = floor((total_q + (tile_q − 1) × batch) / tile_q)`. Device offsets determine actual tile ownership. Visible KV extent is bounded by the last active query in the tile. Gluon shared operand bytes are `2 × D × (tile_q × (Hq/Hkv) + 2 × stages × tile_kv)`, or **98,304 / 163,840 bytes** for the medium / long starting tiles, before barrier metadata and alignment [ESTIMATE, BF16 operand accounting]. Stage counts are starting values.
- **Local preflight evidence** — For wl0 the existing tiny reduction launched block `(32, 1, 1)` and grid `(6, 32, 1)` in job 1795757043 [MEASURED].

