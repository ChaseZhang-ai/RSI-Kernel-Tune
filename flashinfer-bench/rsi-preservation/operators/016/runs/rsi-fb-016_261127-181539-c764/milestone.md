# Ragged causal grouped-query attention milestone

## 0. Problem statement and target

target_ms: 0.000109712
target_window: device

- The device target is the configured stop value from the current run's `student/governor_ledger.jsonl` and `task.toml` [ESTIMATE, configured threshold]. M0 closes on correctness, architecture and mechanism evidence.
- The official B200 architecture timing anchor is the SOL-ExecBench scoring baseline, **0.09891694713202798 ms** geometric mean in the one-call CUPTI kernel-span window [MEASURED, `arch_baseline.json`]. The archive provides timing. Its kernel and NCU signature fields are empty.
- The card's eager definition in `eval/leaderboard/problem.json` is the correctness reference. `eval/bench.py --mode all` runs the full local gate. Official B200 SOL and complete official timing coverage govern campaign comparisons. The recorded leader is **0.965848** [MEASURED, `prior/B200_CAMPAIGN.json`].
- Target B200 SM100/SM100a. Use GB300 SM103 for locked-clock correctness, compilation and mechanism checks. Apply `prior/HARDWARE.md` to all candidates, including allocation granularity and concurrent CTAs. Cap SM-sized scheduling resources at the smaller of `FK_TARGET_SMS` and the queried count when the override is set.

## 1. Problem contract (Math Spec)

- `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` writes both destinations. Q, K, V and output are token-major BF16. The I32 prefix offsets pair Q and KV spans. The scale is FP32. LSE is FP32 per query token and Q head.
- A query head maps to the KV head for its contiguous head group. At local query position `i`, key position `j` is visible within the same request when `0 ≤ j < L_kv` and `j ≤ i + L_kv − L_q`. Apply `sm_scale` to each visible Q–K dot product. Output is the softmax-weighted sum of visible V vectors. LSE is the base-two logarithm of the sum of the natural exponentials of the scaled logits.
- Use the card's empty-request and fully masked-row semantics. Empty KV leaves zero output and negative-infinite LSE. A fully masked query with a nonempty KV span has NaN output and negative-infinite LSE in the definition.

## 2. Decision DAG + phase order

| Phase | Decisions in dependency order | Closing gate |
|---|---|---|
| M0 | D0.1 delivers fused dispatch → D0.2 certifies the long-ragged resource topology on the delivered routes. | M0-gate |

## 3. Decision details

### M0 — Runnable dispatch and resource topology

#### D0.1 Deliver the fused destination-passing routes [VERIFY: correctness]

- **Action** — Route eligible long ragged batches with a warp-sized offset scan through the packed Triton path, with the other inputs handled by the existing direct, packed or descriptor-backed paths according to their launch predicates.
- **Purpose** — Keep each output row owned by its fused attention launch while covering the card's long-ragged and singleton failure cases.
- **Trigger condition** — Select the route at the card entry point using request count, token extents and layout eligibility. Use the recorded starting regimes in Worked Example.
- **Cost** — The packed route pays for request lookup and CTA-local staging. Its dispatcher keeps both output destinations and has no cross-kernel intermediate ABI.
- **Depends on** — Card ABI and target resource envelope.

#### D0.2 Certify D0.1 long-ragged resource topology [VERIFY: ncu-direct]

- **Action** — Certify each long-ragged route's launch geometry, shared and tensor memory, register residency and MMA consumption paths from a workload-scoped profile and its compiled specialization.
- **Purpose** — Establish the topology of the long-ragged delivery before closing M0. The KEEP profile sampled the scalar tiny path. Use the matched local profiles for topology conformance and the official reference for the device-time comparison.
- **Trigger condition** — After D0.1 is launchable, profile the official long-ragged inputs in Worked Example separately through `run` using `FK_LB_WORKLOAD_SCOPE` with the card's `ncu` task, on the same candidate tree and locked clocks. Confirm the launched kernel and CTA geometry before attributing metrics. Reproduce the matching specialization for SM100 and check its compiled allocations and paths. Include the historical long-ragged runtime-error case.
- **Cost** — Scoped profiler replays and compiled resource inspection. Charge all simultaneous CTA-owned buffers and completion state, padding, compiler scratch, TMEM and the effective register allocation to the B200 residency bill. Resource verification adds no kernel storage or launches to the timed call.
- **Depends on** — ⇐ D0.1

**Long-ragged consumption-path ledger** — A CTA owns the query tile for one request and one KV head group. Q stays resident across the causal stream. K and V remain live through their respective QK and PV consumers. The score and persistent output accumulators and row statistics use FP32. BF16 probabilities feed PV. `P` has the same logical query/head rows and key positions as the score tile. The compiled PV A layout reads `P` from TMEM after the score readback, row update and BF16 conversion. The accumulated output stays in TMEM across KV tiles, with a register readback during rescaling and the epilogue. [MEASURED, matched SM100/SM103 compilation in Worked Example]

| Route | CTA-owned exchange and consumer | Write → read and lifetime |
|---|---|---|
| Packed | Q shared face, QK A [SOURCE: smem] | Vector shared store → TCGEN05 shared descriptor. Retain Q across the full prefix and masked boundary. |
| Packed | K and V shared stages, QK B and PV B [SOURCE: smem] | Async global-to-shared staging → TCGEN05 shared descriptors. Account for each live stage and completion word. Retire the prefix before reusing its staging for the boundary. |
| Packed | Score → `P` → PV A, in both full-prefix and masked-boundary consumers | QK writes score TMEM, softmax reads it into registers and writes BF16 `P` to TMEM, then TCGEN05 reads `P` from TMEM. Preserve the slot until PV completion. |
| Packed | Shared exchange for CTA reductions and layout scratch [SOURCE: smem] | Scalar shared stores → shared loads. Charge the reused area at peak alongside the live staged tensors. |
| Descriptor-backed | Q, K and V shared faces, QK A/B and PV B [SOURCE: smem] | TMA bulk global-to-shared → TCGEN05 shared descriptors. Retain Q for the stream and release a K/V stage after its value consumer retires. |
| Descriptor-backed | Score → `P` → PV A, including the drain | QK writes score TMEM, softmax reads it into registers and publishes BF16 `P` to TMEM, then TCGEN05 reads `P` from TMEM. Preserve the slot until PV completion. |
| Descriptor-backed | Warp-partition arguments and reduction scratch [SOURCE: smem] | Scalar or vector shared stores → shared loads. Argument storage survives through the warp partitions' reads. Reduction scratch is transient. |

**Issue and live-set contract**

- Packed [MEASURED, matched compiled IR]. Prime current K, start current V and QK, then issue lookahead K before the current score wait. While QK is in flight, the previous probability tile can finish its FP32 row-sum update. Wait for the current score before reading it and the previous PV before publishing the current probability into its slot and rescaling the output. Drain both consumers before the staged prefix-to-boundary reuse and before final writeback. Keep row statistics, current and lookahead address/mask state, the preceding probability reduction and the current score-to-probability conversion in that segment's live-set bill. The FP32 score dies during conversion. The FP32 probability can survive to finish its row sum. Use the B200 register cap and the matched spill counters to verify the budget, with the measured allocation reported as evidence.
- Descriptor-backed [MEASURED, matched compiled IR]. The TMA role publishes current Q and the current K/V slot. Before reuse it waits for the previous owner of that slot to finish PV. The matrix role waits for current K/V and the previous score readback ahead of the next QK, then waits for the preceding probability tile before launching its PV. The softmax role updates the current score while earlier value work may still be active. Before output rescale or probability publication, it waits for the previous PV. Its working set is the current score-to-probability conversion, row statistics and address/mask state, with a transient output fragment at rescale. Finish final PV before output readback. Record the Q, stage-ready/free and score/probability/output completion state in the occupancy bill.
- The packed specialization has compiler-managed intra-CTA synchronization [SYNC: none]. The descriptor route has explicit producer and consumer handoffs [SYNC: mbarrier-pipeline]. Both resolve request offsets at CTA entry and then stream contiguous KV spans [GATHER: none]. Each CTA has one softmax consumer group [PHASE: none]. The starting stage counts in Worked Example describe the measured launch. An alternative stage, tile or handoff remains an [ESTIMATE] candidate for priced evaluation.
- Falsification — A different consumer path, unmatched buffer, premature reuse, unexpected spill or over-budget allocation leaves the route contract open. Locate the offending specialization and live range. For a spill, first check address/mask lifetimes, then inspect retention of converted score/probability and output fragments. Escalate a remaining topology mismatch with the scoped measurements.

#### M0 Gate — M0-gate

1. **Entry prerequisite** — Obtain a passing whole-machine smoke certificate on the gate tree. Lower and synchronize each delivered kernel at the real card shapes, including the historical failed cases in Worked Example. Record the dispatch route for each and check SM100 export lowering.
2. **Correctness** [VERIFY: correctness] — The unscoped card judge passes both destinations, integrity checks and full official workload coverage locally. Record the whole-group device-time reading separately on `M0-gate`.
3. **Architecture conformance** [VERIFY: ncu-direct] — For each scoped long-ragged case, match its kernel, block/grid and one operator launch per call [ESTIMATE, D0.1 dispatch and compiled launch geometry]. Match the measured shared and tensor-memory allocations at the starting settings and meet the B200 envelope in Worked Example. Require zero spill load and store sectors [ESTIMATE, spill-free topology bound]. Attach the matched SM100 resource bill. The effective B200 register ceiling is the register bound for acceptance.
4. **Mechanism-verification line** [VERIFY: ncu-direct] — Compare `tensor_pct` against the matched route's lower bound in Worked Example and `stall_barrier` against the descriptor route's handoff band. These are GB300 mechanism checks. Missing or mismatched scoped evidence keeps this line open even if whole-card correctness and timing are available.
5. **Consumption-path mechanism-verification line** [VERIFY: correctness] — Record a passing route-matched probe that checks the compiled shared write/read families, TMEM `P` feed for both PV consumer sites and the completion dependencies in the ledger. Check both the profiled launch's binary and SM100 export lowering. A contradictory or unidentified exchange or wait target fails the probe.

**Four-state ruling**

- **PASS** — Record a passing line once with its measured job and value.
- **DEFERRED** — Require measured reference reachability in the same resource envelope, measured local non-response with a mechanism explanation, and a named receiving gate and falsification test. Correctness and topology completion are rigid.
- **INFEASIBLE** — Apply §6 after the metric-by-metric comparison and reachability counter-proof. Give every deferral a final ruling by the last structural gate.
- **N/A** — Remove a line only when runtime evidence proves structural inapplicability.

## 4. Known dead ends

- Trial 106746 timed 13 of 15 official workloads and reported runtime errors with empty detail on the two priority cases in Worked Example [MEASURED, `prior/B200_CAMPAIGN.json`]. The failure cause remains open. Judge the current export's official coverage using its matching source SHA-256.

## 5. Global correctness / performance gate

- Use the frozen card tolerances and integrity checks through `eval/bench.py --mode all` with the full workload group. `window.toml` defines the device-time call boundary. The whole-group performance comparison uses §0's reference and device target. Official timings and SOL require the coordinator's matching B200 evaluation.
- For abnormal shared traffic, check layout or swizzle when bank conflicts rise. If wavefronts rise with clean bank conflicts, inspect scalarization, repeated landing and redundant staging. Attribute lowered tensor activity on the matched route using its operand traffic and completion dependencies.

## 6. Rules

- Use any delivery granularity permitted by the DAG. Submit the gate as a separate row. Before first green, use compilation and GPU probe self-checks for delivery rows and record them as NEUTRAL. Mount each new high-risk launch mechanism with a separate smoke. If the same bundle fails whole-machine twice in a row, unbundle before retrying and use the triggered placeholder and restoration ledger of POLICY §3.
- After green, measure one whole-machine reading per code delivery. A notes-only row can reuse the same tree's KEEP reading. Measure hardware claims with `[MEASURED]` and a job, submission or baseline citation. Mark derived expectations `[ESTIMATE]` with their basis. Revert regressions beyond noise outside declared companion groups. Record shared budgets and joined IDs for multi-decision deliveries and settle companion performance at the closing gate. Freeze the signature and resource topology on M0 acceptance.
- Read the supplied workspace kernel, card, licensed prior materials and certified hardware KB. Keep hidden optimized sources sealed. Reject copied online code and preserve all harness and official integrity checks. Milestone entries carry decisions and contracts.
- For INFEASIBLE, provide the metric-by-metric comparison and reachability counter-proof in the diagnosis. The driver stops on an INFEASIBLE diagnosis with BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, template A.6 margin].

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

- [MEASURED, card definitions] The fixed group has 32 Q heads, 4 KV heads and head dimension 128. The judge uses `0.01 + 0.01 × abs(reference)` and a matched ratio of `0.99` for each output, with the card's nonfinite and integrity rules [ESTIMATE, frozen acceptance constants].

| Card workload IDs | (Requests, Q tokens, KV tokens) [MEASURED, `eval/leaderboard/problem.json`] | D0.1 route [ESTIMATE, dispatch at the KEEP tree] |
|---|---:|---|
| wl0, wl6, wl10 | (1, 6, 6) | Scalar `_tiny` |
| wl1, wl7, wl11 | (1, 1, 1) | `_one_key` |
| wl2, wl8, wl9, wl12, wl13 | (1, 34, 34) | `_single_sequence` |
| wl3 | (3, 172, 172) | Short `_packed` |
| wl4 | (33, 16,294, 16,294) | Descriptor-backed `_gluon_long` |
| wl5 | (27, 12,251, 12,251) | Long-ragged `_packed` |
| wl14 | (15, 969, 969) | Medium descriptor-backed `_gluon_long` |

- [MEASURED, D0.1 source and KEEP at `8b2f4f91e8fe7938186761a7e5fc0e722565918e`] The long-ragged packed branch begins at `Q ≥ 4096` with 2–32 requests. Its starting configuration is 8 query tokens per KV group, 64 keys, 4 warps and 2 stages, with a reversed CTA tile order and full-prefix/masked-boundary split. The eligible long descriptor launch uses 16 query tokens per KV group, 128 keys and 2 stages, with 4 softmax warps and additional TMA and matrix roles.
- [MEASURED, job 1795805027] The D0.1 tree passed and timed all 15 local workloads. Its whole-group device geometric mean was 0.0083 ms. The scoped default profile in job 1795805888 captured `_tiny` on wl0 (32 threads, grid 6 × 32, no shared allocation and 0% tensor activity).
- [MEASURED, card `T_b` and job 1795805027] The official B200 `T_b` times for wl4 and wl5 are 3.93559 ms and 2.8822765 ms. The KEEP's GB300 device times were 0.5252 ms and 0.5625 ms, respectively. Both sources carry timing in the device window. Use the scoped profile below for route mechanisms.
- [MEASURED, official trial 106746 and card UUID mapping] The priority smoke cases are wl5 (`5c51d2e8-4c3e-42db-8f9c-73c09ab81e29`) and wl7 (`3860876f-aa97-4b4c-8016-592689ef76ef`). Official trial 107416 is recorded as queued in the campaign snapshot.
- [ESTIMATE, `prior/HARDWARE.md`] B200 has 148 SMs. Enforce 48 KiB static/default SMEM per CTA, 227 KiB per CTA with opt-in and 228 KiB per SM in aggregate. Enforce 255 registers per thread, 65,536 registers per SM, 1,024 threads per CTA, 2,048 threads, 64 warps and 32 CTAs per SM, and 512 TMEM columns per SM. Enforce the portable 8-CTA cluster limit, unless greater size is explicitly supported and opted in. Include headroom in the 180,000,000,000-byte HBM budget.

**Route-matched resource readings**

| Locked GB300 NCU workload | Kernel, threads / block, grid | Static / dynamic shared bytes | Spill load / store sectors | `tensor_pct` | `stall_barrier` |
|---|---|---:|---:|---:|---:|
| wl4 | `_gluon_long`, 256, 4,196 × 1 × 1 | 0 / 164,156 | 0 / 0 | 28.32% | 2.24 |
| wl5 | `_packed`, 128, 1,555 × 4 × 1 | 0 / 82,944 | 0 / 0 | 33.62% | 0.70 |

- [MEASURED, D0.1 scoped GB300 NCU, `/tmp/rsi-d01-long-route.a_28lkpg/{wl4,wl5}-scoped/ncu.log`] The wl4 run used GPU 3 and the wl5 run used GPU 1. Both used locked clocks (SM 1500 MHz, memory 3996 MHz) and recorded one operator launch per call across eight calls. NCU reports the static application allocation. The SM103 cache metadata agrees with the offline resource accounting.
- [ESTIMATE, 80% of each matched checkpoint rounded down] Use `tensor_pct ≥ 22.65%` on wl4 and `tensor_pct ≥ 26.89%` on wl5 to catch a substantial loss of tensor activity while allowing ordinary replay variation. [ESTIMATE, 1.25× the matched descriptor handoff reading per POLICY §9] Use `stall_barrier ≤ 2.80` on wl4.

| Scoped workload and kernel | Dynamic shared bytes / CTA | TMEM columns / CTA | Cubin registers / thread (observed) |
|---|---:|---:|---:|
| wl4 `_gluon_long` | 164,156 | 512 | 255 |
| wl5 `_packed` | 82,944 | 256 | 242 |

- [MEASURED, D0.1 SM100 and SM103 compile-only, `/tmp/rsi-d01-long-route.a_28lkpg`] The resource values in the table come from matched compiler metadata and cubin inspection. Both cubin reports list 1,024 shared bytes and zero local or stack bytes. The compiler-generated exchange instructions are report evidence for the route probe.
- [MEASURED, packed SM100/SM103 cubin live-range reports] The packed binary peaks at 194 simultaneously live general registers per thread around the masked-path output rescale writeback. This includes accumulator fragments and is a conservative upper bound for the non-accumulator general register live set. Use the hardware allocation cap for the descriptor route's working-set bound [ESTIMATE, `prior/HARDWARE.md`].
- [ESTIMATE, B200 topology bill] Both routes require dynamic shared-memory opt-in. Packed can budget at most two CTAs per SM using 167,936 combined shared bytes, 512 TMEM columns and 61,952 registers before allocation rounding. Descriptor-backed can budget at most one CTA per SM using 165,180 combined shared bytes, 512 TMEM columns and at most 65,280 unrounded registers using the cubin register count across all threads. Check effective allocations and residency on the actual binaries, including the warp-specialized launch and any allocation rounding.
