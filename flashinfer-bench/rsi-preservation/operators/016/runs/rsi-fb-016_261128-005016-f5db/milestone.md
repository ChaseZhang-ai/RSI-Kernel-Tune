# Ragged causal grouped-query attention milestone

## 0. Problem statement and target

target_ms: 0.000109712
target_window: device

- Deliver the frozen SOL-ExecBench ragged causal grouped-query attention card with full official B200 coverage and SOL competitive with the public leader. The eager card definition is the correctness judge. The official B200 scoring baseline `T_b` is **0.09891694713202798 ms** for the device-window group geomean [MEASURED, `arch_baseline.json`]. The configured stop threshold is inherited from `task/task.toml` and the governor ledger [ESTIMATE, configured target].
- Use B200 SM100 as the resource envelope, GB300 SM103 for correctness and diagnostics, and official B200 results for ranking. Apply `prior/HARDWARE.md` to both targets. For SM-scaled grids, split counts or workspaces, use the queried SM count capped by `FK_TARGET_SMS` when set.

## 1. Problem contract (Math Spec)

- `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` writes both destinations. Q, K, V and output are token-major BF16, request offsets are I32, and LSE is token-major FP32 with one value per query head. Contiguous query-head groups share a KV head.
- Within a request, query row \(i\) sees keys \(j\) with \(0 \le j < L_{kv}\) and \(j \le i + L_{kv} - L_q\). Apply `sm_scale` to each visible QK dot product. Output is the softmax-weighted sum of V. LSE is \(\log_2\sum_j \exp(s_j)\) over the visible scaled scores.
- Empty KV leaves zero output and negative-infinite LSE. A fully masked row within a nonempty KV request has NaN output and negative-infinite LSE. Empty Q writes no elements.

## 2. Decision DAG + phase order

| Phase | Goal and decisions | Closing gate |
|---|---|---|
| M0 | D0.1 establishes the dispatch, resource topology and runnable contract. D0.2 tests an existing route for the unresolved coverage miss. | M0-gate |

- **Architecture parity unverified.** The B200 reference supplies device timing and workload coverage. Its `kernels` and `ncu` fields are empty [MEASURED, `arch_baseline.json`]. Launch topology, resource footprints, operand paths, synchronization and stall bands require workload-matched reference evidence. Candidate launch and binary records establish candidate conformance.

## 3. Decision details

### M0 — Runnable dispatch and resource topology

#### D0.1 Certify the fused dispatch resource topology [VERIFY: correctness] [VERIFY: ncu-direct]

- **Action** — Specify and verify CTA ownership, operand exchange and resource lifetimes for each existing dispatch route by pairing exact-input launches with their matching SM100 lowerings.
- **Purpose** — Establish a single fused compute launch for nonempty Q that writes both outputs with CTA-local intermediates and no operator workspace. Localize official coverage failures before tuning.
- **Trigger condition** — Before closing M0, replay the strongest incomplete export's failing workload and then the next prioritized export's failing workload in Worked Example. Match the source hash, workload UUID, frozen input generator and offset tensors. On SM100, record the earliest observable failure stage across import or lowering, launch setup and prerequisites, first synchronized launch, both-output correctness and the warm timed replay. Capture the error text and route if the evaluator exposes them. Record shapes, strides, dtypes, alignment, compiler/runtime versions, grid, block and SMEM/TMEM/scratch. Run the cross-export passing controls in Worked Example to test whether the error follows the source, route or workload [ESTIMATE, paired replay]. A route mismatch, resource overrun, synchronization error or output mismatch falsifies the relevant conformance predicate. If replay isolates a failing route prerequisite, evaluate a repair or an existing compatible route selected by the same general input property [ESTIMATE, candidate pending the replay].
- **Cost** — Scalar routes use warp reductions and keep the current tile's live values in registers. Short tensor routes spend shared memory on operand and layout exchange. Larger packed routes add async shared stages and TMEM. Descriptor routes add a shared ring, barriers and dedicated warp roles. Charge padding, compiler-reserved space, local frame, scratch and concurrently active TMEM to the matching specialization. Run evidence collection outside the timed call.
- **Depends on** — Frozen card ABI, workload group and B200 resource envelope.

**Dispatch and intermediate consumption ledger** [MEASURED, route launches, lowered artifacts and source identities in Worked Example]

- Empty Q bypasses launch. Long descriptor-eligible input takes the descriptor route. Remaining calls select singleton, tiny one-request, short one-request or packed ragged in that order by general input properties. Ragged CTAs resolve the request at entry and stream affine spans within it [GATHER: none]. The descriptor path has one softmax consumer group [PHASE: none]. The scalar and conventional tensor routes have no dedicated cross-role supply handoff [SYNC: none].
- Scalar scores and reductions use FP32. Tensor paths use BF16 inputs and FP32 QK/PV accumulation with BF16 probabilities. The compiled SM100 paths use BF16 HMMA or TCGEN05. Packed INT4, native INT4 and NVFP4 are absent in the sampled binaries.

| Route and consumer | CTA ownership and intermediate | Shared inventory and access atoms |
|---|---|---|
| Singleton and tiny | One query head per CTA. Singleton owns one row. The current tiny delivery owns adjacent rows and shares a masked K/V tile within the warp, with separate causal limits, reductions and destinations per row. | No shared operand exchange or MMA intermediate on the sampled launches. |
| Short single-sequence and short packed, PV | Query-row tiles per query head on single-sequence and per KV group on packed. QK produces FP32 scores in registers with query rows on M and keys on N. PV consumes BF16 probabilities with queries on M and keys on its reduction axis. Different lane assignments use shared exchange [SOURCE: smem]. Short packed keeps FP32 PV C in registers. | Q/K use vector shared stores followed by matrix loads. V uses the transposed matrix load. Probabilities use matrix store and matrix load. Scalar shared stores and loads serve row reductions. Matrix stores and vector loads reorder the output. |
| Larger packed, full-prefix and masked PV | One request tile and KV group. PV takes BF16 A from TMEM after QK score readback and softmax, with queries including heads on M and keys on the reduction axis. FP32 PV C persists in TMEM with register readback for rescale and output. | Vector shared stores stage Q and asynchronous global-to-shared copies stage K/V for TCGEN05 shared descriptors. Count reduction and output-layout scratch. Output reorder uses vector stores and matrix loads, with matrix store and load for the LSE reorder where emitted. |
| Descriptor-backed, stream and drain PV [SYNC: mbarrier-pipeline] | One request tile and KV group with supply, matrix and softmax roles. Both PV segments take BF16 A from TMEM in the larger packed orientation. Separate TMEM allocations hold FP32 QK scores and PV C. | Rank-specific TMA bulk loads stage Q and K/V into shared TCGEN05 descriptor operands. Count Q completion, K/V ready/free and score/probability/output barriers, partition arguments and scalar shared predicate exchange. |

**Issue order and segmented live set** [MEASURED, route source and matched lowering/disassembly records in Worked Example]

| Route | Wait targets, coexisting state and release points |
|---|---|
| Singleton and tiny | Reduce QK before consuming its score. Singleton needs the reduction state and V. Tiny keeps the common masked K/V tile live across its adjacent query rows. A row's Q, scores and normalization state retire after its output and LSE. |
| Short single-sequence and short packed | Complete QK before softmax, BF16 packing and current PV. Scores die at normalization and packing. Current operands and row state coexist with carried PV C on packed, where prior PV completes before C rescale. |
| Larger packed | Prime K before first QK. Prefix lookahead may stage next K during current QK. Complete QK before score consumption. Retire prior PV before rescaling C and reusing the probability slot. Keep current and lookahead stages, addressing, row state and score-conversion state through their consumers. Drain outstanding async reads before boundary-stage reuse and final PV before readback. |
| Descriptor-backed | Prime Q and the initial K/V slots. Matrix waits for the current K/V tile and previous score readback before overwriting scores. It consumes the previous probability/V tile in the stream and the last tile in the drain. Softmax can update row statistics after current scores arrive while prior PV is in flight. Prior PV must finish before C rescale, probability reuse or freeing the previous K/V slot. Final PV completion precedes output readback. |

- Budget each segment for the overlapping operands, address and mask state, reductions and accumulator readbacks above. The compiled register allocation plus stack words can bound per-thread working words conservatively [ESTIMATE, B200 resource accounting]. Charge shared and TMEM separately across concurrent CTAs and tighten the bound only with matched liveness evidence. Report compiler stage metadata, register allocation and instruction forms as evidence. Stage counts are measured starting values.

#### D0.2 Test the short BF16 route for tiny multi-key requests [VERIFY: correctness]

- **Action** — On a separate trial based on the hash-verified official seed in Worked Example, dispatch tiny single-request inputs with multiple KV tokens to the existing short single-sequence BF16 route. Restrict the change to that dispatch choice and preserve the seed export for comparison.
- **Purpose** — Test whether changing the route restores official B200 coverage when the scalar route's runtime failure stage is still unknown [ESTIMATE, coverage hypothesis]. Reuse the existing fused launch, output ABI and short-route operand exchange.
- **Trigger condition** — Run when the seed still has an official runtime miss after its failing signature compiles for SM100 and passes synchronized GB300 replay. Use the seed's tiny eligibility bounds and short-route launch policy in Worked Example. Replay the failed workload and its same-shape passing controls with their frozen inputs, record the selected route, and check both outputs. Run the full card locally, then submit the exact candidate export for official B200 evaluation. Record its hash, submission ID, timed count, failing UUIDs and SOL.
- **Cost** — The tensor route pays for padded QK/PV work and shared probability exchange in place of scalar reductions [ESTIMATE, existing short-route topology]. Check the matching SM100 compile metadata against the B200 bounds in Worked Example, including rounded register and shared-memory occupancy and scratch. Use local runs for correctness and route evidence. Judge the trial by official B200 coverage and SOL.
- **Depends on** — ⇐ D0.1 for the dispatch contract and replay evidence. The trial source is the exact official seed in Worked Example.

#### M0 Gate — M0-gate

1. **Entry prerequisite** [VERIFY: correctness] — Attach a passing whole-machine smoke certificate on the gate tree. Lower and synchronize each delivered route on frozen card inputs, including descriptor-ineligible packed controls. Keep the SM100 compile report, the SM103 synchronized launch report and any actual SM100 runtime verdict distinct.
2. **Correctness** [VERIFY: correctness] — Pass both outputs and the frozen integrity checks across the full card. Every workload must have a finite positive device timing [MEASURED, workload coverage and window in `arch_baseline.json` and `window.toml`]. Record the group device timing on the gate row and use the exact export's official verdict to establish B200 coverage.
3. **Architecture conformance** [VERIFY: ncu-direct] — Match launch count, grid, block and shared footprint to the route and starting configuration in Worked Example. When NCU is unavailable, use the observed launcher arguments, launch completion and matching compiled metadata. Check SM100 TMEM and scratch bills against the B200 limits including concurrent CTAs.
4. **Mechanism-verification line** [VERIFY: correctness] — Require the synchronized route probe verdict and matched SM100 operand-handoff evidence before closing. Verify scalar warp reduction, shared probability exchange on short tensor routes, and TMEM A on larger tensor routes including the descriptor stream and drain. A missing route, handoff or synchronized launch verdict keeps the affected line open.
5. **Mechanism-verification line** [VERIFY: ncu-direct] — On available matching local scopes, expect zero tensor activity for scalar routes and positive activity for tensor routes [ESTIMATE, route instruction class and scoped observations in Worked Example]. Report descriptor `stall_barrier` on the same specialization as a handoff diagnostic. The official reference supplies no stall band. Use the synchronized handoff probe to establish candidate conformance.
6. **Mechanism-verification line** [VERIFY: correctness] — For D0.2, require a synchronized probe showing the short BF16 launch on the failed case and its same-shape controls, both outputs passing, and matching SM100 lowering evidence. Declare coverage restored only when that exact candidate export has an official B200 verdict with all reference workloads timed and passing the card checks [MEASURED, expected workload count from `arch_baseline.json` and verdict from the candidate submission]. Any remaining miss fails the coverage trial.

**Four-state ruling**

- **PASS** — Record the measured job or probe and result on one line.
- **DEFERRED** — Require measured reference reachability within the same resource envelope, measured local non-response with a mechanism explanation, and a named later gate with a falsification test. Resolve every deferred line by the last structural gate. Correctness and topology conformance are rigid.
- **INFEASIBLE** — Apply the metric-by-metric comparison and counter-proof in §6.
- **N/A** — Remove a line only when runtime evidence establishes structural inapplicability.

## 4. Known dead ends

- GB300 success and SM100 compile-only success leave the official runtime errors unresolved. Earlier tiny head-pair and one-visible-key variants are already priced by the official results in `prior/B200_CAMPAIGN.json`. Use the matched failing exports in Worked Example for coverage diagnosis.

## 5. Global correctness / performance gate

- Use the frozen card tolerances, both outputs, full workload group, integrity checks and `window.toml` device timing protocol. Use the B200 reference and configured stop threshold in §0. Tie official SOL and coverage to the exact export and require full coverage for promotion.
- Attribute high shared-memory traffic with elevated bank conflicts to the layout. When bank-conflict counters are clean, check repeated staging, redundant stores and scalarization. Check route-matched local load/store sectors for spill attribution and descriptor handoffs when tensor activity disappears.

## 6. Rules

- Choose delivery granularity within the DAG and file the gate on its own row. Before first green, deliver with compilation and local GPU probe self-checks and record NEUTRAL. Smoke-test each newly mounted high-risk mechanism separately. If the same bundle fails whole-machine twice in a row, unbundle and use the triggered placeholder and restoration ledger in POLICY §3.
- After green, attach one whole-machine reading per code delivery. A notes-only gate row can reuse the same tree's KEEP reading. Record shared budgets and joined IDs for multi-decision deliveries and settle companion-group performance at the closing gate. Freeze the signature and resource topology on M0 acceptance.
- Mark observed values [MEASURED] with their job, artifact or baseline, and derived bounds [ESTIMATE] with their basis. Read supplied card and workspace sources, licensed prior material and certified hardware KB. Keep hidden optimized source sealed, reject copied online code and preserve the card and official integrity checks.
- For INFEASIBLE, provide a metric-by-metric reference comparison and reachability counter-proof in the diagnosis. The driver stops on an INFEASIBLE diagnosis with BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, template A.6 margin].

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

- The frozen card uses 32 query heads, 4 KV heads and head dimension 128 [MEASURED, `eval/leaderboard/problem.json`]. Use the frozen per-workload tolerance and nonfinite handling in `eval/leaderboard.py`.
- **Official SM100 replay priority** [MEASURED, `prior/B200_CAMPAIGN.json`, live official feedback and card UUIDs]. Preserve the original timed protocol and input construction for each export.

| Priority | Exact official export | Official result and replay case |
|---|---|---|
| First | **107416**, SHA-256 `f44f2ccd344665c47a7f03dd98a2189deef6350610bc79a1f8709d9c32c667d4` | Strongest incomplete score **0.857106 SOL**, **14/15** timed. Replay **wl0** (`ebf7188b-4b31-4746-b57b-fa25b53f5e3e`), the sole `RUNTIME_ERROR`. |
| Second | **107727**, SHA-256 `f6b4b0ac5a28650562da7228bf41f68e30f98d0955ea6c6fd51e1be34f556a60` | **0.853691 SOL**, **14/15** timed. Replay **wl3** (`1f97930e-1a06-4e84-9875-09a22fff8a7c`), the sole `RUNTIME_ERROR`. |
| Follow-up | **107798**, latest completed result in live feedback | **0.788136 SOL**, **13/15** timed. Once the export hash is identified, replay the recurring **wl3** error and **wl5** (`5c51d2e8-4c3e-42db-8f9c-73c09ab81e29`) to check the packed and descriptor routes independently. |

- Pair wl0 on 107416 with wl0 on 107727, and wl3 on 107727 with wl3 on 107416. The other workload timed on each reciprocal export [MEASURED, official failure lists]. An official runtime error establishes a coverage miss. The priority records leave the first failing stage unknown. The public leader is **0.965848 SOL**, and the campaign has no verified full B200 score [MEASURED, campaign and live feedback].
- Local replays of the exact two priority exports synchronized and passed the card's two-output judge for the failing signatures on GB300. Both signatures compiled for SM100 with Triton 3.6.0 [MEASURED, `/tmp/rsi-d01-coverage.8fHKyON6/107416/{sm103.log,sm100.log,sm100-wl0.resources}` for 107416 wl0 and `/tmp/rsi-d01-coverage.8fHKyON6/{sm103.log,sm100.log,sm100-wl3.resources}` for 107727 wl3]. For both, Q/output strides were `(4096,128,1)`, K/V `(512,128,1)`, LSE `(32,1)` and offsets `(1,)`. The sampled tensor pointers were aligned modulo 16. wl0 used Q/KV indptr `[0,6]` and wl3 used `[0,17,79,172]` for both. Match the received SM100 signatures against these records and record any differences before attribution.
- 107416 wl0 selected the tiny scalar route with grid `(6,32)`, 32 threads, 3 compiler stages, 45 SM100 registers/thread and no shared, stack or TMEM allocation. 107727 wl3 used the short packed HMMA row below [MEASURED, the matching launch and cubin artifacts above]. Verify request-bound resolution and shared probability exchange on the latter replay. The former is a control for the scalar path's grouped-head addressing, masks and supplied destinations. The runtime error causes remain open.
- **D0.2 coverage trial.** Start from `prior/submission.py` after checking its hash against the 107416 row above [MEASURED, local SHA-256]. Apply the trial to one request with positive Q length up to 64 and KV length 2 through 8 [MEASURED, 107416 tiny dispatch bounds restricted to multi-key inputs]. Use the seed's existing short-route 16 × 16 query × key tile, 4 warps and 1 compiler stage for this key range [MEASURED, seed short-route launch configuration]. On the trial shape the expected grid is `(1,32)` with 128 threads [ESTIMATE, tile and head count]. Use at most 48 KiB total shared memory per CTA, zero TMEM and zero operator workspace [ESTIMATE, trial bounds under `prior/HARDWARE.md`]. Confirm the BF16 tensor path and the resource bill on the exact SM100 build.
- Replay wl0 with wl6 (`bc3eb7f5-4695-4087-9683-146d3864843a`) and wl10 (`53aaac2c-44a8-478e-ad97-96cb90372730`). Each has one request with six Q and six KV tokens, and both controls timed on 107416 [MEASURED, frozen card and official failure list]. Use each workload's own input generator, offset tensors and scale. Include wl3 and wl5 in the full-card replay as other-route controls. Both timed on 107416 and returned `RUNTIME_ERROR` on 107798 [MEASURED, campaign and live official results]. The trial requires an official 15/15 on its own export [MEASURED, group size from `arch_baseline.json`]. Record any misses against the seed and controls. The failure stage remains unresolved unless a replay or the evaluator exposes it.
- Current local KEEP `c228c4e`, SHA-256 `e1e54cac36b855487558fb80ae556407f29247015a8ac2daa4be2517d7fdd23b`, passed the full group at **0.0089 ms** device geomean [MEASURED, job 1795827449 and `student/status.jsonl`]. The matched replay synchronized and passed the two-output judge on all 15 frozen cases and two value-identical strided-Q controls on GB300. All 17 signatures compiled for SM100 with Triton 3.6.0 [MEASURED, `/tmp/rsi-d01-topology.bN0IFK4E/{sm103.log,sm100.log,sm100-*.resources}`]. On SM103, wl0 had zero local load/store sectors [MEASURED, job 1795827677]. The fixture-shaped seed memcheck was clean [MEASURED, job 1795827181].

**Route/resource observations** [MEASURED, current KEEP replay above]. Shared figures separate extra cubin allocation and dynamic bytes. Register and frame values are observations.

| Workloads | Requests / Q / KV | Route and starting query × key tile | Warps / compiler stages | Grid | Extra + dynamic shared B/CTA | TMEM columns/CTA | SM100 registers / stack B per thread |
|---|---:|---|---:|---|---:|---:|---:|
| wl1, wl7, wl11 | 1 / 1 / 1 | Singleton | 1 / 3 | 32 | 0 + 0 | 0 | 20 / 0 |
| wl0, wl6, wl10 | 1 / 6 / 6 | Current tiny, 2 × 8 per head | 1 / 1 | 3 × 32 | 0 + 0 | 0 | 72 / 0 |
| wl2, wl8, wl9, wl12, wl13 | 1 / 34 / 34 | Single-sequence, 16 × 64 per head | 4 / 1 | 3 × 32 | 1,024 + 20,480 | 0 | 64 / 0 |
| wl3 | 3 / 172 / 172 | Short packed, 2 × 64 per KV group | 4 / 1 | 87 × 4 | 1,024 + 22,528 | 0 | 146 / 0 |
| wl14, strided Q | 15 / 969 / 969 | Larger packed, 8 × 64 per KV group | 4 / 3 | 134 × 4 | 1,024 + 115,712 | 256 | 240 / 0 |
| wl5, strided Q | 27 / 12,251 / 12,251 | Larger packed, 16 × 64 per KV group | 4 / 3 | 791 × 4 | 1,024 + 132,096 | 256 | 255 / 136 |
| wl14 | 15 / 969 / 969 | Descriptor, 16 × 64 per KV group | 8 / 3 | 296 | 1,024 + 98,620 | 256 | 255 / 0 |
| wl4 and wl5 | 33 / 16,294 / 16,294 and 27 / 12,251 / 12,251 | Descriptor, 16 × 128 per KV group | 8 / 3 | 4,196 and 3,164 | 1,024 + 164,156 | 512 | 255 / 64 |

- The descriptor entry checks contiguity, positive KV, Q/K/V base alignment to 16 bytes, a Blackwell runtime and at least 161 KiB of opt-in SMEM. Its measured start has two K/V slots, four softmax warps and a logical supply warp and matrix warp [MEASURED, delivered source and matched descriptor cubins]. The descriptor capture used one CTA per cluster and zero global and profiler scratch [MEASURED, SM100 metadata]. Charge 48 KiB default/static and 227 KiB opt-in per CTA, 228 KiB shared and 512 TMEM columns per SM, 65,536 registers per SM and 255 per thread, 64 warps, 2,048 resident threads and 32 resident CTAs, 1,024 threads per CTA, the portable eight-CTA cluster limit, the 148-SM scheduling cap and 180,000,000,000-byte HBM budget including allocator headroom [ESTIMATE, B200 envelope from `prior/HARDWARE.md`]. The sampled descriptor routes permit at most one resident CTA per SM after rounded register and shared/TMEM accounting [ESTIMATE, matching cubin bills].
- Scoped GB300 NCU reported zero tensor activity for scalar scopes and positive activity for short packed and descriptor scopes. On 107727, wl3 recorded 3.36% tensor activity and 0.47 barrier stalls per active issue. Descriptor wl4, wl5 and wl14 recorded 2.01, 2.00 and 4.86 barrier stalls per active issue [MEASURED, `/tmp/rsi-d01-coverage.8fHKyON6/{ncu.csv,ncu.log}` and current tiny job 1795827677]. These observations support route identification and diagnosis. Official B200 architecture parity remains unverified.
