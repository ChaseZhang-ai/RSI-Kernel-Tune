# FP16 GEMM milestone

## 0. Problem statement and target

- Implement the destination-passing GEMM in `eval/leaderboard/problem.json` for the complete workload group. The correctness reference is the card's eager matmul. Use `eval/bench.py` for card evaluation, `eval/ncu_run.py` for local diagnostics, and the CUPTI kernel-span device window in `window.toml`.
- Official B200 SOL-ExecBench `T_b` is the architecture timing reference. Its full-group geomean is 0.04686828766748478 ms [MEASURED, `arch_baseline.json`]. The run targets device-window parity. The campaign's full-coverage control is submission 107453 at 0.30316 SOL with 43/43 timed. The public leader is at 1.0 SOL [MEASURED, `prior/B200_CAMPAIGN.json`].
- Target B200 SM100/SM100a under `prior/HARDWARE.md` and the resource limits in the Worked Example. GB300 SM103 provides local correctness and diagnostics. Official B200 results decide candidate ranking.

target_ms: 0.04686828766748478
target_window: device

## 1. Problem contract (Math Spec)

- Read FP16 `A[M,K]` and `B[N,K]`. Write FP16 `C[M,N]` to the caller's destination on the current stream using the supplied strides for the card inputs. An empty output has no work.
- Each output is the sum over K of the corresponding activation and weight products, accumulated in FP32 and rounded to FP16 on final writeback. The card defines the numeric comparison and input and output integrity checks.

## 2. Decision DAG + phase order

- M0 — D0.6 qualifies the existing launch, handoff and resource topology. Establish producer-to-finalizer continuity, then check the compiled paths and real launches before the standalone M0-gate. D0.6 is the only decision.
- Evidence gap — `arch_baseline.json` contains official `T_b` timings and empty kernel/NCU records. The reference's launch split, exchange atoms, wait targets and live-set signature are unavailable. D0.6 construction evidence comes from its own source, SM100a compiler output and GB300 jobs. Apply the timing target to the official device-window geomean and verify the mechanism through launch, resource and correctness probes.

## 3. Decision details

### D0.6 Qualify the launch, intermediate ABI and resource topology

- Action: Freeze the vector, split-K and direct launch paths with the ownership, intermediate ABI, shared access paths and paired schedule and live-set contract below. [VERIFY: correctness] [SYNC: none] [GATHER: none] [PHASE: none]
- Purpose: Locate launch failures at their producing or consuming stage and establish full SM100 coverage. The shared upper split failures in 107763 and 106689 and the large direct failures in 106689 are the first reproduction cases [MEASURED, official B200 campaign]. Use the confirmed full-coverage source as the control.
- Trigger condition: Select the vector route for a single live row, the split producer and finalizer in the short-row tile regimes, and the direct producer in the large tiled regime. Use grouped output-tile rasterization for the upper split and large direct routes, with the actual size of the final M group. Dispatch by general shape and layout properties. The Worked Example gives the route boundaries, starting stage settings and official reproduction cases.
- Cost: The split route pays for FP32 partial-plane storage, one producer write and one finalizer read per partial, and an extra launch [ESTIMATE, ABI accounting]. Charge both padded operand rings, barrier state and any non-aliased scratch to the CTA footprint. Check rounded register and TMEM allocation, SMEM including opt-in and runtime reservation, and concurrent residency against the B200 ceilings. Use the lowest resulting occupancy ceiling. For scheduling-dependent launch and workspace choices, clamp a positive `FK_TARGET_SMS` override to the queried device count and use the queried count when unset. D0.6 producer grids are tile-owned and nonpersistent.
- Depends on: none.

**Launch and inter-kernel ABI**

| Route | Launch ownership and order | Storage, initialization and consumption |
|---|---|---|
| Vector | Each CTA owns disjoint output columns across all K. Reduce FP32 thread and warp sums in the same launch. | Local accumulation and reduction scratch feed the FP16 destination store. |
| Split producer → same-stream finalizer | Each producer CTA owns an output tile for one disjoint contiguous K partition. Smaller tiles put the weight on the left of the MMA. The grouped upper split puts the activation on the left. The finalizer owns disjoint flat output strips. | The caller allocates dense split-major FP32 `[split,M,N]` planes, with N contiguous and a plane stride of `M×N` elements. The producer's masked plain stores overwrite every valid element exactly once from a fresh accumulator, so allocation needs no pre-zero. The finalizer uses vector global reads of the same logical coordinates in every plane, sums in FP32 and stores FP16 using the destination strides. Same-stream launch order publishes the producer writes. Keep the allocation live through consumption. |
| Direct | Each CTA owns a disjoint output tile over all K, with activation-left MMA and grouped rasterization. | Keep the FP32 accumulator in TMEM through K. Drain, convert and store FP16 in the same launch. |

The ABI is source-derived from D0.6 at `0714962`. First check the split handoff with changed inputs and differently initialized partial storage. Check plane addresses, complete coverage, row-tail predicates and ordering if the end-to-end output fails to respond to input changes.

**Intermediate consumption paths and shared-memory access atoms**

The following atoms are [MEASURED, D0.6 SM100a TTGIR/PTX and cubin disassembly]. The only FP32 tile feedback is the continuing TMEM accumulator. Split planes feed the finalizer's ordinary reduction. Direct accumulators feed the epilogue. There is no MMA-produced operand forwarded to a subsequent MMA chain. The cooperative CTA owns the operand copies and retirement state, with a compiler-elected MMA issuer. Address streams are affine and no same-role consumer warpgroups are staggered.

| Buffer and consumer | Ruling and lifetime | Shared write atom | Shared read atom |
|---|---|---|---|
| Activation stage → MMA | [SOURCE: smem] Separate padded FP16 ring. Reuse only after the consuming MMA retires. | Asynchronous vector `LDGSTS.128` family with row-tail predication/zero fill | `UTCHMMA` shared descriptor |
| Weight stage → MMA | [SOURCE: smem] Separate padded FP16 ring with the same beat lifetime. Operand orientation is a descriptor view. | Asynchronous vector `LDGSTS.128` family | `UTCHMMA` shared descriptor |
| MMA completion slots → slot reuse and drain | [SOURCE: smem] Compiler-managed phase state from setup through final drain. | Barrier initialization and MMA completion arrival | Phase-targeted barrier wait |
| TMEM allocation handle → CTA | [SOURCE: smem] Compiler-owned scalar control state. Publish the allocation handle during setup and account for compiler bookkeeping at release. | Scalar TMEM allocation publication to shared | Scalar shared `LDS` after CTA synchronization |
| Weight-left split tile → FP32 plane store | [SOURCE: smem] Terminal layout exchange after TMEM readout, using the drained allocation. | Matrix shared `STSM` | Vector shared `LDS.128` before the global plane store |
| Activation-left upper split tile → FP32 plane store | [SOURCE: smem] Terminal layout exchange after TMEM readout, using the drained allocation. | Vector shared `STS.128` | Matrix shared `LDSM` before the global plane store |
| Direct tile → FP16 destination | [SOURCE: smem] Terminal layout exchange after TMEM readout and FP16 conversion, using the drained allocation. | Vector shared `STS.128` | Matrix shared `LDSM` before the global destination store |
| Vector warp sums → column reduction | [SOURCE: smem] FP32 scratch after the register accumulation and warp shuffle. | Scalar shared `STS` | Scalar shared `LDS` after CTA synchronization |

The split finalizer uses global plane loads and no shared exchange [MEASURED, D0.6 SM100a compiler output]. Record the atom report alongside the launch probe.

**Issue order and segmented live set**

| Segment | Issue and wait relation | Allowed coexistence and budget |
|---|---|---|
| GEMM setup and prologue | Initialize the retirement phases and TMEM handle. With starting depth `s`, pre-warm `s−1` operand pairs, activation then weight per pair. The first readiness wait targets the first prologue pair. Issue its MMA chain and fill the spare slot while that chain is in flight. | CTA coordinates, partition bounds, addresses, masks, pre-warmed slots and completion state. One FP32 accumulator tile resides in TMEM. Use the setup GPR cap in the Worked Example. |
| GEMM steady issue and refill | Readiness for beat `i` waits on its operand copies issued in an earlier beat or the prologue. Issue MMA `i` before checking the prior beat's MMA completion and phase. After retirement of the last reader of the recycled slot, refill it with beat `i+s−1` while MMA `i` is in flight. | One TMEM tile, active and retiring operand descriptors, the allocated ring, retirement state, addressing and masks. Use the issue/refill GPR cap in the Worked Example. A current-beat retirement wait ahead of refill or a write to a slot with a live reader falsifies the contract. |
| GEMM drain and writeback | Wait on the final beat's retirement and drain outstanding copies before reusing shared storage for the terminal exchange. Read the completed TMEM tile for writeback. | Ring and retirement state expire before exchange reuse. The direct conversion ends the upstream FP32 fragment's live range. The split producer ends the FP32 fragment's live range at the plane store. Use the conservative terminal cap including readout. |
| Vector and finalizer | The vector route loads/accumulates through K before warp and shared reduction. The finalizer reads both planes after producer completion, adds, converts and writes the output strip. | Use the vector and finalizer caps in the Worked Example. Conversion ends the final FP32 result's live range. |

The schedule relations are [MEASURED, D0.6 SM100a TTGIR/PTX and cubin disassembly]. Starting copy-wait depth and swizzle are levers within those relations. On a spill, shorten address and mask lifetimes or rematerialize affine terms first. Next retire upstream fragments at conversion and narrow the writeback live group within the established exchange. A persistent spill falsifies the segment budget. Report the live objects and compiled resources for that segment.

**SM100 runtime reproduction**

- Start with the shared failures, then the large direct cases in the Worked Example. Re-run the exact failed submission hashes on SM100 using the card's UUID, dtype, shapes, strides, allocation shifts and runtime prerequisites. Record launch geometry, pointer alignment, compiler and driver versions, compiled resource metadata and the first failing launch. Record missing source or device access as an open evidence gap for that reproduction.
- In untimed diagnostics, synchronize after the producer and after the finalizer to attribute errors. Check upper split admission, actual M-group size, row masks, K partition coverage, retirement phase and plane handoff. For large direct cases check both full and partial tiles, grouped grid bounds, SMEM opt-in and TMEM admission, and final stores. Repeat at the card's fresh shifted addresses. Treat each as a hypothesis until a failing call isolates it.
- Carry out GB300 diagnostics with B200 ceilings and cross-compile the exported source for SM100a. Obtain official SM100 runtime results for the flagged cases and the entire card on the exact repaired source before promotion.

### M0 Gate

- [ ] **Prerequisite** — Record a real-shape whole-machine smoke probe PASS on the evaluated tree. Lower and run every selected route, including both launches of each split call and the row-tail variants, under the B200 resource limits.
- [ ] **Correctness and continuity** [VERIFY: correctness] — Pass the unchanged full-card judge with fresh inputs and shifted buffers. For the split route, vary input and prior workspace contents and require valid FP16 destination output from the measured producer/finalizer handoff. Repeated identical `max_diff` on failed evaluations triggers a handoff check.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — A per-call launch probe shows exactly two ordered same-stream launches for split-K and one for vector and direct [ESTIMATE, one launch per owner class in the ABI]. Job 1795826150 observed the upper split pair on GB300 [MEASURED]. Require an accompanying SM100a probe verdict for the previous-beat wait and refill during current MMA, the terminal drain, and the shared paths in the ledger. Use compiler observations as probe report evidence. The `T_b` archive leaves the reference mechanism signature open.
- [ ] **Resource conformance** — Check the physical ceilings and simultaneous per-CTA and per-SM footprint in the Worked Example, including all scratch. Require zero producer and finalizer local spill sectors where profiled or a zero compiled stack/local footprint in the SM100a specialization [ESTIMATE, accumulator residency and lifetime budget]. A launch admission failure, a spill, an out-of-bounds owner or a broken wait relation fails this line.
- [ ] **B200 runtime evidence** [VERIFY: correctness] — Record the targeted SM100 reproductions and official completion/correctness for the changed source on the flagged UUIDs and the full group. Track the official device geomean against §0 and SOL against the full-coverage control. M0 has no absolute performance line.
- [ ] **Four-state ruling** — Record PASS in one line with measured evidence. DEFERRED requires measured reference reachability in the same envelope, measured local non-response with a mechanism explanation, and a named later gate with a falsifiable prediction. Correctness and structural completion are rigid. N/A removes a runtime-discovered structurally inapplicable line. At the last gate close unresolved lines or pursue INFEASIBLE under §6.

## 4. Known dead ends

| Evidence | Failure | Retry precondition |
|---|---|---|
| [MEASURED, official B200 107763 and 106689] | The reported runtime errors leave coverage incomplete. The available reports give status without launch attribution. | Reproduce the exact source and UUID, isolate the failing launch, then test the scoped repair with full-card SM100 coverage. |

## 5. Global correctness / performance gate

- Use the untouched card and its per-workload tolerances. The default absolute and relative tolerances are 0.01 each and the required matched ratio is 0.99 [MEASURED, `eval/leaderboard.py`]. Preserve repeat, shifted-allocation and input integrity checks.
- Compare official full-coverage SOL to the campaign control and leader and official device-window geomean to `T_b`. Use GB300 profile metrics for attribution. If bank conflicts rise, examine the swizzle and participating lanes. If wavefront volume rises with clean bank-conflict counts, check scalarization, repeated landings and redundant staging. For stalls, inspect wait targets and issue distance before interpreting the barrier or scoreboard share.

## 6. Rules

- Choose delivery granularity within the DAG. Before green, record compilation and local probe self-checks as neutral build checkpoints. Mount runtime-sensitive mechanisms individually with smoke coverage. Submit the gate as a standalone row. After green, measure each delivery and preserve the performance watermark within measurement noise. Use a composite decision ID and record the shared resources and levers for any multi-decision bundle.
- If the same bundle fails whole-machine checks twice in a row, unbundle it before retrying. Any temporary conservative mechanism requires that failure trigger and a `[PLACEHOLDER: D0.6 → real form]` record. Restore the qualified form with `[RESTORED: D0.6]` before M0 closes.
- Freeze the signature and resource topology at M0 closure. Mark measured readings and estimated bounds with their sources. Keep the confirmed full-coverage artifact available during official evaluation.
- Use the task card, permitted workspace, `prior/` and certified `hw_kb/` for construction. Use public material under the runtime boundary and source licenses. Keep all implementation bodies, copied online code and oracle implementation details out of the milestone.
- For INFEASIBLE, record measured attempts, a metric-by-metric reference comparison and counter-evidence on reachability in the same resource envelope. A reference meeting the metric in that envelope rules out the exception. Only an INFEASIBLE diagnosis accepted by the driver can stop the loop.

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

- Card scope [MEASURED, `eval/leaderboard/problem.json`]: `N=4096`, `K=14336`, FP16 I/O and 43 workloads. M takes 136–256 and 72–128 in steps of 8, plus 1, 2, 4, 7, 8, 15, 16, 24, 32, 35, 40, 48, 56, 64, 70, 972, 2053, 2379 and 8192. Use the frozen card's UUID, strides and per-workload settings.
- B200 limits [MEASURED, hardware specification recorded in `prior/HARDWARE.md`]: 148 SMs, 48 KiB default/static and 227 KiB opt-in per CTA, 228 KiB shared memory and 65,536 32-bit registers per SM, 255 registers per thread, 64 resident warps, 2,048 resident threads and 32 resident CTAs per SM, 1,024 threads per CTA, 512 TMEM columns per SM and 180,000,000,000 B of HBM including harness and native allocations with runtime headroom. The portable cluster limit is 8 CTAs. The measured paths are single-CTA FP16 MMA with FP32 accumulation. Normalize FP16 capability to B200 = 1.0 as specified in the hardware policy.

| D0.6 dispatch | Tile M×N×K or vector N×K | Splits / starting stages / warps / M group | Dynamic SMEM B / TMEM columns | B200 SMEM/TMEM CTA ceiling |
|---|---:|---:|---:|---:|
| M = 1 | 2×2048 | 1 / 1 / 4 / — | 32 / 0 | Apply all resource limits |
| 2 ≤ M ≤ 16 | 16×64×128 | 2 / 3 / 4 / 1 | 61456 / 32 | 3 |
| 16 < M ≤ 32 | 32×64×128 | 2 / 3 / 4 / 1 | 73744 / 32 | 3 |
| 32 < M ≤ 64 | 64×64×128 | 2 / 3 / 4 / 1 | 98320 / 64 | 2 |
| 64 < M ≤ 128 | 128×64×64 | 2 / 4 / 4 / 1 | 98320 / 128 | 2 |
| 128 < M ≤ 256 | 128×64×64 | 2 / 3 / 4 / 2 | 73744 / 64 | 3 |
| M > 256 | 128×128×64 | 1 / 4 / 4 / 8 | 131088 / 128 | 1 |

Configurations are source-derived from `0714962`. Resource values are [MEASURED, Triton 3.6.0 SM100a cross-compile of D0.6 covering all card workloads]. The ceilings are [ESTIMATE, B200 budgets divided by per-CTA allocations, including the 1024 B cubin shared reservation on GEMM and vector routes]. Compute effective residency with rounded actual register, thread and warp allocations as well. The upper split footprint is `3 × 2 B × 64 × (128+64) + 16 B = 73744 B` of dynamic SMEM [ESTIMATE, operand rings plus retirement state]. At M=256, the producer grid is `128×2`, and the dense two-plane workspace is 8 MiB [ESTIMATE, `2 × M × N × sizeof(FP32)`]. The finalizer owns 256 output elements per CTA with four warps (source-derived) and uses 0 B shared and 0 TMEM columns [MEASURED, SM100a cross-compile]. Its grid is 4096 CTAs at M=256 [ESTIMATE, output elements divided by finalizer tile]. Job 1795826150 measured the producer grid, both launches, 73744 B dynamic SMEM, and zero local load/store sectors on the upper split sample [MEASURED, GB300]. Job 1795825958 passed all 43 workloads [MEASURED, GB300].

At the starting depths, the GEMM prologue pre-warms 2 or 3 operand pairs and the SASS copy-readiness waits leave 2 or 4 copy groups pending, respectively [MEASURED, D0.6 SM100a TTGIR and disassembly]. The epilogue drains the final MMA and all outstanding copy groups before shared exchange.

| Route | Measured peak live GPRs/thread by segment | Working-set caps in 32-bit GPRs/thread |
|---|---:|---:|
| Split through M=16, setup / issue-refill / drain-writeback | 32 / 38 / 19 | 40 / 40 / 24 |
| Split through M=32, same segments | 35 / 38 / 29 | 40 / 40 / 32 |
| Split through M=64, same segments | 63 / 64 / 51 | 64 / 64 / 56 |
| Split through M=128, same segments | 67 / 61 / 88 | 72 / 64 / 96 |
| Grouped upper split, same segments | 62 / 59 / 88 | 64 / 64 / 96 |
| Direct, same segments | 82 / 76 / 134 | 88 / 80 / 144 |
| Vector, accumulation / reduction-writeback | 64 / 11 | 72 / 16 |
| Finalizer, setup / load-add-convert / store | 8 / 9 / 4 | 12 / 12 / 8 |

Peaks are [MEASURED, `nvdisasm` static GPR liveness of D0.6 SM100a cubins, maximum across the observed card specializations for each route]. GEMM segment boundaries are first MMA issue and the final phase wait after the steady-state back-edge. The caps are [ESTIMATE, measured segment peaks rounded upward with headroom]. The GEMM accumulator is in TMEM before readout. The terminal, vector and finalizer budgets conservatively count the whole GPR live set, including any register accumulator fragment. Use compiled allocation metadata for occupancy. All sampled SM100a cubins have zero stack and local allocation [MEASURED].

| Reproduction order | Official B200 evidence | Card workloads and focus |
|---|---|---|
| Shared failures first | 107763 scored 0.187359 with 25/43 timed. 106689 scored 0.39931 with 38/43 timed [MEASURED]. Both report `RUNTIME_ERROR` here. | wl6, M=208, `9788b814-c382-4dfe-ab2f-8d49d8dd55c6` and wl14, M=144, `15753be8-7edf-465b-8779-5126e94c0c59`. Isolate upper split admission, slot retirement and FP32 plane handoff. |
| Large direct next | 106689 reported `RUNTIME_ERROR` [MEASURED]. | wl39, M=2053, `f26dcf61-735a-4465-b3db-46195e4ba5df`, wl40, M=8192, `86b21a3d-66e2-4837-9e15-948f282ed2df` and wl41, M=2379, `917fc869-5332-4d61-8d62-ce03ed0d83b8`. Check a full-tile multiple and masked tails, final M-group size, launch admission and destination extent. |
| Remaining historical failures | 107763's remaining reported `RUNTIME_ERROR` rows [MEASURED, `prior/B200_CAMPAIGN.json`]. | wl0–wl5, wl7–wl13, wl15, wl25 and wl31. Reproduce on the historical source and exercise both aligned and masked rows on the repaired routes. |
| Latest completed result | 107783 scored 0.283917 with 39/43 timed [MEASURED, live official feedback]. | wl3, wl19, wl33 and wl40 reported `RUNTIME_ERROR`. Include those routes in the admission and tail checks. |

Resolve the UUIDs from the card and the failed source hashes from `prior/B200_CAMPAIGN.json`. The UUIDs locate reproduction inputs. The historical SM100 root cause and the official D0.6 result remain open.
