# rsi-fb-016 milestone

## 0. Problem statement and target

- Compute bottom-right causal grouped-query attention over ragged query and KV segments. The destination-passing entry is `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)`. The frozen workload group and the eager numerical reference are in `eval/leaderboard/problem.json`.
- The official FlashInfer-track judge is the SOL-ExecBench card in `eval/leaderboard.py`. The device window is the CUPTI activity span of one call with cold L2 and preallocated outputs, aggregated by geometric mean over the complete group. The official SOL score aggregates the board's per-workload scores.
- [MEASURED] The frozen B200 scoring baseline `T_b` has a device geometric mean of 0.098916947132 ms (`arch_baseline.json`). The local architecture reference for M0 mechanism checks is the supplied starting tree. Its GB300 launch and NCU readings are in the Worked Example.
- [ESTIMATE] The configured stop value is the geometric mean of the card's theoretical per-workload `T_SOL` values, rounded to the value in `task/task.toml`. This is about 901.6× throughput relative to `T_b`. It is the run's equivalence threshold. Achievability remains open.
- [MEASURED] The frozen B200 snapshot gives a public leading SOL of 0.965848 (submission 102864). The seed's standalone submission 106245 timed 14 of 15 workloads and has no verified SOL. Use full official B200 results for the comparison (`prior/baseline-b200.json`).

target_ms: 0.000109712
target_window: device

**B200 envelope.** [ESTIMATE, supplied hardware specification] Grade on SM100/SM100a with 148 SMs, 8.0 TB/s HBM bandwidth, and a rated dense FP8 tensor peak of 5.0 PFLOP/s (`target/B200.json`). Use the frozen card's BF16-workload `T_SOL` values for its compute and traffic reference. Local GB300 results give directional evidence under the card's clock lock.

| Resource | B200 ceiling [ESTIMATE, supplied hardware specification] |
| --- | --- |
| Shared memory | 48 KiB static/default per CTA, 227 KiB per CTA with opt-in, 228 KiB total per SM, including padding and compiler scratch. |
| Registers and residency | 65,536 32-bit registers per SM, 255 per thread, 64 warps, 2,048 threads and 32 CTAs per SM. At most 1,024 threads per CTA. Portable cluster limit 8 CTAs. Larger clusters require explicit SM100 support and opt-in. |
| Tensor memory | 512 columns (256 KiB) per SM, summed across resident allocations after allocation rounding. |
| HBM | 180,000,000,000 bytes for the whole process, including the card, PyTorch and native allocations, with runtime headroom. |

Use the strictest effective residency constraint. Any persistent grid, split count or per-SM workspace must use the queried SM count clamped by `FK_TARGET_SMS` when set. [ESTIMATE, run configuration] The local override is 148. Derive architecture at runtime and cross-check submission source for SM100. Use SM103 for local builds.

## 1. Problem contract (Math Spec)

| Argument | Contract |
| --- | --- |
| `q` | BF16, packed token × query head × channel. |
| `k`, `v` | BF16, packed KV token × KV head × channel. |
| `qo_indptr`, `kv_indptr` | INT32, packed segment offsets of length batch size plus one, with the final offset equal to the corresponding token total. |
| `sm_scale` | FP32 scalar logit scale. |
| `output`, `lse` | Preallocated BF16 query token × query head × channel and FP32 query token × query head, respectively. |

- For query head h, use KV head g = floor(h / (Hq / Hkv)). In a segment with query length Q and KV length K, query row i sees the local key rows j satisfying 0 ≤ j < K and j < i + 1 + K − Q.
- For each visible key j, multiply the dot product of the query at (i, h) and key at (j, g) by sm_scale to get logit s_j. Output is the softmax-weighted sum of the values at (j, g). LSE is log₂(Σⱼ exp(s_j)) over visible keys.
- A segment with an empty KV slice leaves its output zero and LSE negative infinity. A nonempty KV slice with a fully masked row follows the definition's masked softmax behavior. A segment with no queries owns no output rows. The frozen judge governs nonfinite checks.

## 2. Decision DAG + phase order

| Phase | Ordered delivery | Closing gate |
| --- | --- | --- |
| M0 | D0.1 certify the inherited tree → D0.2 adopt its algorithm and dispatch contract → D0.3 adopt its hardware topology → D0.4 certify its long-path wait targets and live-set caps. | M0-gate, a separate whole-card verdict. |

The board performance baseline and the starting-tree launch reference are authoring inputs. M0 is the authorized phase for this patch.

## 3. Decision details

### M0 — architecture fixed and first runnable version

#### D0.1 Certify the current starting tree

- **Action**: Start by issuing a `PROBE_REQUEST` for a whole-card launch smoke on the workspace's current `kernel.py`.
- **Purpose**: Give the existing delivery an executable first step and establish a launch certificate on the active lineage.
- **Trigger condition**: The recovered milestone is the first executable plan and the ledger has no student evaluation or smoke certificate.
- **Cost**: One GPU probe over the frozen group. Load cases through the card, allocate its destinations, run the actual destination-passing entry and synchronize each real workload. Record workload, completed compute activity and compiled resource metadata where available. Emit `PROBE PASS max_diff=n/a` only after all cases complete.
- **Depends on**: None.

[VERIFY: correctness] Use the driver's launch-only probe verdict. After PASS, record the inherited delivery under D0.1 with the probe job. A notes-only record can acknowledge an inherited contract. Local authoring smoke evidence in the Worked Example establishes a starting point for the lineage probe.

#### D0.2 Adopt the existing algorithm and dispatch contract

- **Action**: Use the current destination-passing dispatch from singleton reductions through grouped streaming tiles and preserve its direct output ownership.
- **Purpose**: Avoid materializing repeated KV heads or a global attention matrix, while keeping the direct reduction path for the smallest segments.
- **Trigger condition**: D0.1 has a launch certificate. Select the supplied branch by request count, token extents and contiguity as recorded in the Worked Example.
- **Cost**: A nonempty official call has one compute launch [MEASURED, GB300 seed smoke]. Each query tile owns its output and LSE. The streamed paths keep Q tile-stationary and carry FP32 row statistics and output accumulators across KV tiles. The tensor paths convert probabilities to BF16 for PV, retaining FP32 normalization and accumulation. The base-2 log domain uses host-folded logit scale, with BF16 output and FP32 base-2 LSE as the only cross-call results. There is no inter-kernel scratch ABI.
- **Depends on**: ⇐ D0.1.

[VERIFY: correctness] Use the card checks on both destinations for every workload. The singleton path has the direct identity `output = grouped V` with LSE equal to the scaled dot product in base-2 units. Pending numeric attribution, inspect grouped head mapping, bottom-right causal boundaries and LSE units.

#### D0.3 Adopt the existing hardware topology

- **Action**: Keep the seed's direct and tiled Triton paths and the contiguous long path's TMA supply, tcgen05 matrix role and Gluon softmax role.
- **Purpose**: Preserve the tested launch decomposition and the long-path overlap between matrix work and softmax.
- **Trigger condition**: D0.2 has fixed query-tile ownership and branch eligibility. Use the matching physical tile and resource inventory in the Worked Example.
- **Cost**: Keep Q tile-stationary and put streamed K/V in a bounded shared-memory ring. The long path carries a score tile, a probability tile and the running output in TMEM, with row state and one working fragment set in registers. Check compiled allocation, padding and spills against the B200 envelope and the reference footprints. Use the supply stage count and existing swizzle as starting settings. A stage represents one consumed KV tile.
- **Depends on**: ⇐ D0.2.

[VERIFY: ncu-direct] Use the launch footprint and scoped long-branch NCU in the Worked Example. For inherited code, record the applicable architecture evidence under D0.2 and D0.3. If the GPU evidence falsifies a contract, isolate that case and bring the starting tree into the stated contract before repeating the smoke.

- [SYNC: mbarrier-pipeline] The long branch uses per-stage ready and free handoffs for K/V and tile-specific matrix/softmax handoffs. The direct and plain Triton paths have no explicit cross-role supply handoff.
- [GATHER: none] Ragged metadata resolves a segment and its K/V base once per CTA. Payload rows within that segment are affine.
- [PHASE: none] One softmax role participates in the long pipeline, with no second same-role consumer group.

| Intermediate or exchange face | Orientation and access ruling | Live-set budget and falsifier |
| --- | --- | --- |
| Long Q, K and V staging | Shared memory is the supplied input staging path. TMA writes the descriptor tiles and the matrix role reads those tiles through shared descriptors. K has the descriptor view required for QK. Q stays resident and the K/V ring has the stage depth in the Worked Example. | The ring slot is reusable after the previous PV consuming its V tile completes. A shared allocation outside the envelope or a read of an unready slot falsifies the contract. |
| Long QK score → softmax → PV operand | The score has query-head rows × key columns. The softmax produces a new BF16 probability fragment with the same row/key orientation for PV, using a TMEM score read and a TMEM probability write. PV consumes the probability tile from TMEM. The raw score is consumed by softmax. | Release the score face after the current score read. End the FP32 working fragment's live range on publication of the BF16 probability tile. A duplicated full score or probability working set or a shared-memory round trip between the two faces falsifies the seed topology. |
| Long PV output accumulator → rescale and epilogue | FP32 output TMEM holds the running result. The softmax role uses a temporary register fragment for rescale or final conversion. | The prior PV must complete before its output is rescaled. End the rescale fragment's lifetime after the TMEM store. Keep the row maximum and denominator across iterations. An allocation exceeding the column bound or a rescale racing unfinished PV falsifies the contract. |
| Plain Triton matrix paths | QK feeds elementwise normalization. Its FP32 score is not itself an MMA operand. The BF16 probability fragment is produced by normalization. Triton owns the local operand layout and any lowering scratch. | Carry one query tile and its row state and output accumulator. Reuse KV tile storage across streamed iterations. Verify compiled resources and both destinations. |

The long path primes the first KV tile and the resident Q tile. On each trip, the matrix role waits for the current KV slot, issues current QK after releasing the previous score face, and waits on the previous probability before issuing previous PV. Softmax reads the current score and can normalize it while previous PV is in flight. It waits for previous output before rescaling and publishing current probability. The drain consumes the final probability and waits for its output before the epilogue. Maintain the pairing between these wait targets and the segmented live set above.

#### D0.4 Certify the long-path schedule and segmented live set

- **Action**: Pair D0.3's long-path tile waits with measured per-segment caps on the softmax role's non-accumulator working set.
- **Purpose**: Preserve the window where current-tile normalization can overlap prior-tile PV and bound the register pressure where current probability and the rescale fragment coexist.
- **Trigger condition**: D0.3 is recorded and the long path is ready for its M0 self-check. Cover every supplied long-path specialization in the Worked Example before submitting M0-gate.
- **Cost**: One scoped `PROBE_REQUEST` on the delivered binaries. Record the wait targets, live fragments, peak register and live local-memory words per segment, and compiled spill metadata. Charge FP32 register views of TMEM tiles as temporary working words. Keep resident score and output accumulators in TMEM and account for them separately under the B200 column bound.
- **Depends on**: ⇐ D0.3.

[MEASURED, locked-clock GB300 seed launch and compiled schedule in the Worked Example] Let `t` be the current KV tile. The prologue primes resident Q and the first KV tile and issues the first QK without a preceding PV. For ring reuse, supply waits for the earlier PV that frees the prior owner of the same slot. In the steady state the matrix role waits for KV `t` and the completed softmax score read for `t−1` from the previous beat. It issues QK `t`, then waits for the previous beat's probability `t−1` and issues PV `t−1` in this matrix beat. Supply and matrix keep tile payloads in shared memory and TMEM and use registers for descriptors, addresses and handoff state.

| Softmax segment | Wait target and allowed live fragments | Lifetime end |
| --- | --- | --- |
| Score read and normalization | Wait for QK `t` issued in this matrix beat. The FP32 score, causal predicates and row-reduction scratch may coexist with running row maximum and denominator, scale and index state. Current FP32 probability takes over the score workspace. Normalization can run while PV `t−1` from this matrix beat is outstanding. | Release the score face after all softmax reads finish. End the raw score and mask ranges after their last normalization use. |
| Prior output rescale | Wait for PV `t−1` issued in this matrix beat. On a correction, current FP32 probability, row state and correction factor may coexist with one temporary FP32 output view and control state. | End the output view at the rescaled TMEM store. |
| Probability pack and publish | After the prior output handoff and any rescale, the current FP32 probability being consumed, its packed BF16 result, row state and handoff state may coexist. The prologue's first tile has no prior-output wait. | Packing ends each element's FP32 probability live range. Publish the BF16 face only after its TMEM write completes. |
| Drain and epilogue | The matrix drain waits for the final probability from the final softmax beat and issues its PV. The epilogue waits for that PV from the drain. The output view, row normalization and LSE state, transient BF16 output and store addresses may coexist. | End each FP32 output element at final conversion and release the packed value after its store. |

[VERIFY: ncu-direct] Use the scoped probe verdict for segment order and caps, and compiled spill metadata and scoped local load/store sectors for spill attribution. Report the disassembly as evidence. Require the register and combined register-plus-live-local caps in the Worked Example and no increase in compiled spill words over the scoped seed. A new coexisting tile fragment, an incorrect tile handoff, or a cap overrun fails the probe. The existing tensor activity floor checks that the overlap survives on GPU.

- **Spill response**. If the probe exceeds a cap or confirms spill, first shorten the lifetimes of mask and address temporaries before rescale. If spill persists, [ESTIMATE] price packing current probability after its FP32 row sum and before the output view is loaded, while keeping probability publication after the prior PV and its rescale. Check that lowering shortens the FP32 live range and compare against the same tree for correctness, spill, tensor activity and device time. If the candidate still spills or loses overlap, return the segment's live-set and wait evidence for pricing before changing the topology.

#### M0-gate — Gate

- [ ] **Entry prerequisite.** The lineage holds a passing whole-machine smoke certificate on the delivered tree. Every dispatched kernel variant lowers and finishes its launch at its real workload shape. The smoke leaves numerical judgment to the gate.
- [ ] **Correctness** [VERIFY: correctness]. Submit the separate whole-card gate and require the frozen judge to pass both destinations on every official workload. Require a valid device-window activity span per workload and record the full-group geomean against `T_b` for attribution.
- [ ] **Mechanism-verification line** [VERIFY: correctness]. The synchronized per-workload GPU activity probe reproduces the seed's one compute dispatch and the expected family for each workload in the Worked Example, with no auxiliary launch [MEASURED, GB300 seed smoke]. A valid aggregate time with a missing or extra launch or an unexpected family requires launch attribution before closure.
- [ ] **Architecture conformance** [VERIFY: ncu-direct]. Check the long branch's compiled block size and scoped CTA grid against the Worked Example. Compiled resources including allocation rounding must stay within the B200 ceiling. Record shared memory, registers and spill for attribution.
- [ ] **Long-pipeline mechanism** [VERIFY: ncu-direct]. Request the card's NCU task through the runner, using `FK_LB_WORKLOAD_SCOPE` for each scope in the Worked Example's NCU table. Use the listed [ESTIMATE] `stall_barrier` and `tensor_pct` bounds against the measured local seed. The former catches extra cross-role waiting and the latter catches loss of overlap. Attribute a missed mechanism before closing, including when the whole-card time improves.
- [ ] **Long-path live-set conformance** [VERIFY: ncu-direct]. Require the delivered tree's D0.4 probe to pass the tile-target and live-set checks. Record the compiled spill words and scoped NCU local load/store sectors with the probe so a smaller register count cannot mask new spilling.

**Per-line ruling**

- **PASS** requires the gate check and [MEASURED] job evidence.
- **N/A** removes a line only when structural inapplicability first becomes apparent at runtime. It has no receiving gate.
- **DEFERRED** requires same-envelope ref reachability evidence, measured local nonresponse with attribution, and a named later gate with a falsifiable receiving mechanism. A ref-free estimate needs a receiving falsification experiment. Correctness and structural completion are rigid. M0 currently has no receiving gate, so every applicable line must close or receive a final ruling.
- **INFEASIBLE** requires the metric-by-metric comparison in §6. Close or rule on every outstanding deferred line at the last gate.

## 4. Known dead ends

- [MEASURED, run log] Iteration 0 exhausted before evaluation because the milestone was absent. There are no student GPU trials or rejected optimization decisions in this lineage.

## 5. Global correctness / performance gate

- Preserve the card's shapes, input generation, destination allocation and numerical judge. [MEASURED, frozen card configuration] For each tensor the matched ratio must be at least 0.99 under `abs_error <= 0.01 + 0.01 * abs(reference)`, with matching negative infinities permitted. Apply the card's sanity and dtype/shape checks.
- Require complete timing coverage in the frozen device window. Record the whole-group geometric mean and per-workload comparisons to `T_b`. Compare only official, full-coverage B200 SOL results to the public leader. M0 uses the performance readings as evidence and has no absolute time gate.
- For dispatch failure inspect shape predicates and destination ownership. For long-path tensor or barrier misses inspect same-tile versus prior-tile dependencies and slot reuse. For local-memory traffic inspect which fragments remain live during normalization and rescale. The seed's largest scoped profile already shows spill traffic.

## 6. Rules

- Deliver in phase order. Sub-step build checks compile and use a GPU probe as needed. The driver records build sub-steps as NEUTRAL until the separate M0 gate. After green, measure each code delivery once and reuse an existing same-tree reading for a notes-only gate. Respect the performance watermark within the runner's measurement noise. A bundle names each decision joined by `+` and records shared resources. Its verdict and dead-end entry apply to the bundle as a unit.
- Smoke newly mounted launch-sensitive mechanisms one at a time. If the same bundle FAILs twice in a row, unbundle it before retrying and smoke the affected mechanism separately. If a temporary form is needed in that failure response, file its `[PLACEHOLDER: D<x>.<y> → <real form>]` record, restore with `[RESTORED: D<x>.<y>]` and refresh smoke before submitting a gate.
- Freeze the destination-passing signature and the verified M0 topology upon closure. Any lever tuning requires a later planned decision. Preserve the B200 envelope in implementation and sweeps.
- Use `[MEASURED]` with job or frozen record provenance and `[ESTIMATE]` with its basis. Record smoke, numerics, profiling and timing under the window and device that produced them.
- Allowed reading includes the workspace starting tree, the card, licensed sources in `prior/`, the operator-agnostic hardware KB and public documentation. Keep the seed's Apache-2.0 notice and attribution. Forbidden reading includes hidden reference or oracle implementation bodies, sealed/source-pricing trees and sibling runs. External code copying is forbidden. Kernel implementation bodies in the milestone or copied from the oracle void the delivery under L0.
- For INFEASIBLE, compare each missed metric to the same-envelope reference or a justified bound. A ref that meets the metric on the same resources supplies no basis for INFEASIBLE. The driver stops only on an accepted meta diagnosis with a measured or justified reachability counter-proof meeting the [ESTIMATE, policy criterion] `floor_opt > target × 1.20` condition.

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

[MEASURED, frozen card and GB300 seed smoke] The card fixes 32 query heads, 4 KV heads and a head dimension of 128, so each KV head serves 8 query heads. The seed is the current `kernel.py`, byte-identical to the Apache-2.0 `prior/submission.py`. The locked-clock GPU smoke used the frozen inputs and observed one completed compute launch for each of the 15 workloads.

| Workloads | Indptr length | Total Q | Total KV | Observed entry |
| --- | ---: | ---: | ---: | --- |
| wl1, wl7, wl11 | 2 | 1 | 1 | `_one_key` |
| wl0, wl6, wl10 | 2 | 6 | 6 | `_tiny` |
| wl2, wl8, wl9, wl12, wl13 | 2 | 34 | 34 | `_single_sequence` |
| wl3 | 4 | 172 | 172 | `_packed` |
| wl14 | 16 | 969 | 969 | `_gluon_long` |
| wl5 | 28 | 12,251 | 12,251 | `_gluon_long` |
| wl4 | 34 | 16,294 | 16,294 | `_gluon_long` |

[ESTIMATE, starting parameters transcribed from supplied seed] Use the dispatch order below. On nonempty cases, each branch owns both final destinations.

| Branch | Eligibility in order | Tile and launch settings |
| --- | --- | --- |
| Singleton | One request, Q = KV = 1. | One warp per query head. |
| Tiny | One request, total Q ≤ 64, 0 < total KV ≤ 8. | One warp per query row/head with keys padded to the next power of two. |
| Single sequence | One request, total Q ≤ 64, 0 < total KV ≤ 64 after the preceding branches. | 16 query rows per head, at least 16 keys and padded to the next power of two, 4 warps, 1 starting stage. |
| Contiguous long | Total Q ≥ 512, total KV positive, contiguous attention inputs and destinations. | 16 query tokens × 8 associated heads, 64 keys below total Q = 4,096 and 128 keys otherwise. Reverse the tile bucket order in the smaller regime. Start with 2 K/V stages, a 128-byte shared swizzle and an 8.0 base-2 maximum margin. Logical role split is 4 softmax warps and 1 warp each for supply and MMA, with launch rounding visible in the compiled footprint. |
| Packed | Remaining cases with positive total Q. | A tile over one KV group. Query tokens per tile are 2 below total Q = 512, 8 below 4,096 and 16 thereafter. Use 64 keys, 4 warps and starting stages 1 for the smallest regime and 3 otherwise. Dispatch in reverse order for the largest regime. |

- [ESTIMATE, source inventory] Long-path Q uses 32 KiB and each paired K/V stage uses 32 KiB or 64 KiB in the starting configurations above. Account separately for handoffs, scratch and padding. The long path uses a nonpersistent CTA grid with a query-tile count derived from request extents. It has no explicit per-SM workspace or split count.
- [MEASURED, locked-clock GB300 seed NCU and Triton metadata, 2026-11-27 05:42 UTC] Eight launches per scope on the inherited `_gluon_long`, median NCU metrics. The compiled block size is 256 threads in both regimes. At the observed SMEM and rounded TMEM footprint, the B200 ceilings allow at most two CTAs per SM in the smaller regime and one in the larger regime before accounting for registers or other occupancy limits. The larger regime exhausts the per-SM TMEM budget at one CTA. Allocation and spill readings are descriptive.

| Scope | Grid CTAs | Dynamic SMEM bytes | Rounded TMEM columns | `stall_barrier` | `tensor_pct` | Local load / store sectors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| wl14 | 296 | 98,620 | 256 | 4.775 | 5.060 | 0 / 0 |
| wl4 | 4,196 | 164,156 | 512 | 2.010 | 24.475 | 7,393,792 / 6,103,944 |

- [ESTIMATE, seed profile × 1.25 upper and × 0.80 lower] On wl14 require `stall_barrier ≤ 5.96875` and `tensor_pct ≥ 4.048`. On wl4 require `stall_barrier ≤ 2.5125` and `tensor_pct ≥ 19.58`. The bounds allow cross-job variation and catch substantial loss of the reference's pipeline activity. These are local mechanism checks on the stated scopes.
- [MEASURED, locked-clock GB300 card precheck, 2026-11-27 05:43 UTC] The seed passed correctness and produced a CUPTI span on all 15 workloads. The reported device geometric mean is 0.0083 ms and the local SOL score mean is 0.9206. The separate timer-consistency diagnostic was unavailable. These precheck results are outside the student ledger and B200 evaluation.

[MEASURED, locked-clock GB300 card-entry probe, 2026-11-27 06:08 UTC] All three long-path scopes launched and synchronized. The SM103a binaries for wl14, wl4 and wl5 have SHA-256 prefixes `ecf9ae760d03`, `7e694d875aca` and `0c373c6d0dbc`, respectively. Across the load, matrix and softmax roles, the compiled score and output completions and the slot-free handoff agree with D0.4's current- and prior-tile alignment. The seed's prologue needs one KV beat before steady-state overlap.

The table gives the D0.4 caps in 32-bit words per softmax thread. Each cell is the maximum live scalar register words / maximum live scalar register plus live spill-slot words. Count the maxima separately by def-use over disassembled control flow, including loop back edges, and treat predicated writes as potential preserves. Segment boundaries follow the score-ready wait, prior-output wait, rescaled TMEM store and final-output wait through the epilogue stores. Persistent TMEM accumulators, uniform registers and predicates are outside this count. The transient register copies of score, probability and output are included. The combined counts track spill pressure and the register counts remain subject to §0.

| Softmax segment | 64 keys, wl14 [MEASURED] | 128 keys, wl4 and wl5 [MEASURED] |
| --- | ---: | ---: |
| Score read and normalization | 95 / 95 | 154 / 159 |
| Prior output rescale | 207 / 207 | 252 / 267 |
| Probability pack and publish | 79 / 79 | 135 / 139 |
| Drain and epilogue | 137 / 137 | 133 / 134 |

- [MEASURED, same GB300 probe] Triton's compiled local-memory allocation is 0 words on wl14 and 16 words each on wl4 and wl5. The wider variant reaches its working-set peak just after loading the output view for rescale, with the current probability still live and spill slots already occupied (PC `0x7a60` on wl4 and `0x7640` on wl5).
