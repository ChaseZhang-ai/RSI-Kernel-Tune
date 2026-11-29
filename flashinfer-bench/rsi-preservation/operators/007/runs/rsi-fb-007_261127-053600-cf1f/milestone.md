# rsi-fb-007 milestone

## 0. Problem statement and target

- FlashInfer-track FP16 projection GEMM. `eval/leaderboard/problem.json` defines the fixed workload group in Worked Example. The numeric reference is the card's eager `torch.matmul(A, B.T)`. The scoring and latency reference is the board's archived `T_b` for the same group.
- `gpu_entry.sh all` runs `eval/bench.py` with the card's correctness and timing protocol. The device window is the CUPTI kernel span of one call, aggregated by geometric mean across the full group. This run disables the optional `eval/ncu_run.py` profiling path and the reference archive has no NCU counters.
- B200 SM100/SM100a is the grading target. GB300 SM103 is the local build and test target. B200 documented limits from the run hardware profile are 148 SMs, 8 TB/s HBM bandwidth and 180,000,000,000 bytes total HBM including harness allocations, native allocations and runtime headroom. The run has no clock-specific FP16 peak measurement.
- B200 limits are 48 KiB default shared memory per CTA, 227 KiB per CTA with opt-in and 228 KiB per SM, including padding and dynamic allocations. Use at most 65,536 registers per SM and 255 per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs per SM, 1,024 threads per CTA and 512 TMEM columns per SM with SM100 allocation granularity. Account for concurrent CTAs and use the strictest effective residency limit. The seed uses unclustered CTAs.
- Group reference [MEASURED] `arch_baseline.json` records 0.0165949953 ms on B200 for the device window. The target is 36.3994% of that reading [ESTIMATE, configured target divided by reference]. Maximize official B200 SOL with full workload coverage.

target_ms: 0.0060404858
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype | Layout |
|---|---|---|---|
| A | M × K | FP16 | Row-major card input |
| B | N × K | FP16 | Row-major card input, indexed by output column then reduction index |
| C | M × N | FP16 | Caller-provided row-major destination on the card |

- For every valid `(i, j)`, `C[i, j] = round_FP16(sum_k A[i, k] × B[j, k])` over the full reduction axis. The destination-passing interface is `run(A, B, C)` on the caller's CUDA device and stream. Preserve the inputs and the seed's stride-aware behavior for views.

## 2. Decision DAG + phase order

`M0 → D0.1 → D0.2 → M0-gate`. The prerequisites are the staged Triton seed, the frozen card and timing window, the B200 hardware envelope and the locked local runner. The single root delivers the first runnable architecture. Submit the gate as a separate row after that delivery earns a GPU smoke certificate and D0.2 checks its pipeline contract.

## 3. Decision details

### D0.1 Establish the runnable Triton foundation [VERIFY: correctness]

- **Action** — Start from the staged `kernel.py`, preserve its dispatch and FP32 accumulation topology, and bound the persistent grid by the smaller of the runtime device SM count and `FK_TARGET_SMS` when the override is set.
- **Purpose** — Establish a reproducible, B200-safe entry point with a single GPU kernel launch per call and direct ownership of each output tile by its CTA.
- **Trigger condition** — The current lineage has no M0 verdict. Use the stride-aware path for views that fail the seed's contiguous/aligned check, the vector or thin-row path for the smallest aligned regimes, and the persistent tiled path for the remaining aligned regimes. Worked Example gives the exact regime cutovers and starting settings.
- **Cost** — The scheduling cap can leave local SMs idle. The staged path spends SMEM on operand lookahead and segmented output staging, and TMEM on FP32 accumulators. Account for barriers, padding, all live slots and concurrently resident CTAs from compiled resource metadata where available. Validate the exported SM100 path and compile local probes for the detected SM103 target. Reject allocations or launch geometry outside §0 before timing.
- **Depends on** — No upstream decision. Use the staged seed, frozen card and locked runner specified in §2.

**Topology contract** [ESTIMATE, staged seed structure and starting settings from `prior/submission.py`].

- Each selected path writes the destination in the same launch. Vector and thin paths reduce in FP32 within a CTA. Persistent paths hold FP32 accumulators in TMEM across the reduction and narrow during the epilogue. Intermediate MMA-output-to-MMA operand ledger and inter-kernel workspace are both `none`.
- [SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none]. In persistent regimes the producer fills CTA-owned SMEM operand rings by TMA, and the MMA consumer reads their shared descriptors. The consumer waits for the current reduction slice's ready slot and releases it once that slice's MMA completes. Lookahead may fill other slots during MMA. The epilogue waits for the current output tile's completion, drains the accumulator slot and releases it for reuse. Where the output uses TMA, the epilogue owns a single shared staging face, populated from registers and read by TMA. The affine feed and single MMA consumer role require neither indirect index loads nor a same-role phase schedule.
- Live-set bound. During the feed/MMA segment retain the operand rings and the allocated accumulator slots, with operand addressing and barrier state as the non-accumulator register working set. During the epilogue retain only the output fragment being drained, its addressing state and any selected staging face. End the high-precision fragment's live range at conversion. The footprint fails the build self-check if the compiled bounds or simultaneous slot lifetimes exceed §0.
- **Build self-check** — Compile every dispatch regime at card dimensions and check the launch and allocation metadata against Worked Example and §0. Use the same GPU probe delivery to launch and synchronize through `run` for every official case. Exercise the stride-aware path with a non-contiguous view and drive the persistent ring and accumulator slots through reuse. Log the selected path, launch grid, effective SM cap and available resource metadata.

### D0.2 Complete the persistent-pipeline contract [VERIFY: correctness]

- **Action** — Check the delivered pipeline against the wait targets, overlap windows and paired live-set budget below before closing M0.
- **Purpose** — Preserve useful independent work between issue and wait and bound the register cost of that overlap.
- **Trigger condition** — D0.1 has a runnable persistent path. Check every persistent specialization, including a CTA that crosses a tile boundary and reuses its operand and accumulator slots.
- **Cost** — Adjacent tiles may hold distinct TMEM accumulator slots and the staged epilogue holds a shared output face. Apply the per-segment non-accumulator caps in Worked Example alongside the compiled allocation and residency checks in §0. On a cap miss or spill, shorten address and index lifetimes first, then move independent address preparation toward its consumer within the segment. If the budget still fails, report the failing segment before proposing a topology change.
- **Depends on** — ⇐ D0.1. Verify the delivered tree and complete this check before M0-gate and any M1 tuning.

**Wait targets and permitted coexistence** [MEASURED, lowered TTGIR, PTX and SASS of smoke job 1795758460]. Tile indices are in each CTA's own sequence. `t` is its tile ordinal, `s` the reduction-slice ordinal across its tiles, `S` the operand-ring depth and `A` the accumulator-slot count. A reused slot always refers to the matching generation.

| Segment | Wait target and work that can overlap | Live fragments and state |
|---|---|---|
| Supply and prologue | Supply of slice `s` waits for MMA completion of slice `s−S` before reusing the operand slot. That issue can belong to the same tile or an earlier tile. The first ring generation starts free, so supply can fill up to `S` slices and MMA can begin after the first ready slice. Once running, supply can fill other free slots during the current MMA chain. | Current and prefetched operand slices in shared memory. Slice, descriptor, phase and addressing state in the supply role. |
| MMA issue and handoff | MMA for tile `t` acquires its accumulator slot after the epilogue releases tile `t−A` from the earlier CTA iteration. The first `A` tiles acquire initially free slots. Each MMA slice waits for the TMA-ready event for its own `s`, then publishes operand-slot release on that slice's completion. Tile completion is published after the final slice of `t`. | Current operand descriptors, phase and loop state. In-flight FP32 fragments remain in TMEM, with a separate slot for a completed tile awaiting drain where the configuration allows it. |
| Epilogue wait and tail | The epilogue waits for the final-slice completion of its own tile `t`, issued by the MMA role for that tile. Startup needs one completed tile. At CTA tail, the staged path waits for the last output TMA issued by that CTA to consume the shared face. | Tile, slot, phase and output addressing state. The final staged payload can still occupy the shared face until the output TMA consumes it. |
| Direct epilogue | After the TMEM read of `t` completes, the epilogue releases that slot. The remaining FP32-to-FP16 conversion and masked stores of `t` can run while slices of `t+1` are in flight when the CTA has a successor. | One tile's TMEM readout plus its converted fragments, store addresses and mask state. Each conversion ends the corresponding FP32 register live range. |
| Staged epilogue | The epilogue reads, converts, stages and submits output segments of completed tile `t` while MMA slices of `t+1` can run in the other slot. Before overwriting the shared face, wait for the preceding output TMA to consume it. That transfer is the preceding segment of `t`, or the final segment of `t−1` on the first segment of a reused CTA iteration. The first segment of the first tile has no predecessor transfer. Release the TMEM slot after its final read and staging, so the final output transfer can outlive the slot. | The active segment's FP32 readout and FP16 output, addressing and phase state, and a single shared face. The preceding output transfer can coexist with preparation of the next segment. Each conversion ends the corresponding FP32 register live range. |

The overlap windows are scheduling candidates [ESTIMATE, from the lowered dependencies]. A single-tile CTA has no successor-tile overlap. Actual overlap duration and alignment with the official B200 reference are unverified. The reference archive has device timing only, and the SM100 compile and GB300 launch are evidence for the delivered tree.

#### M0 Gate (`M0-gate`)

- [ ] **Entry prerequisite** — Attach the whole-machine smoke job for the delivered tree. Every real-shape specialization in the delivery lowers and completes a synchronized launch. Record `PROBE PASS max_diff=n/a` for the launch-only check.
- [ ] **Architecture conformance** [VERIFY: correctness] — The probe's device activity shows exactly one GPU kernel per call [ESTIMATE, direct destination ownership]. Match dispatch and persistent grid to Worked Example and the effective SM cap. Include the SM100 build check and the compiled resource-bound check.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — With `stall_barrier` unavailable, use a GPU probe verdict backed by the lowered handoff structure and a multi-tile, multi-slice launch. Verify producer-to-MMA ready/free ownership and MMA-to-epilogue completion and slot reuse on the persistent path. A missing handoff in the lowered kernel or a reuse launch that hangs or fails falsifies the mechanism even if a shorter case ran successfully.
- [ ] **Mechanism-verification line (D0.2)** [VERIFY: correctness] — Pair the passing reuse launch with a lowered-code inspection of the same delivery. Check wait generations and release order across a tile boundary, the independent epilogue work available during the successor's MMA chain, and the Worked Example live-set budgets. A stale-generation wait, an extra dependency that serializes the stated window, or a segment above its budget falsifies the contract. Record the external B200 alignment as unverified.
- [ ] **Correctness and timing evidence** [VERIFY: correctness] — Full unscoped board-protocol PASS per §5 and a valid device-window sample for every official workload. Record the group geomean against the measured `T_b`. M0 closure depends on evidence coverage and topology, with the run stop target recorded separately in §0.

**Four-state ruling** — Record PASS in one line with [MEASURED, job] evidence. DEFERRED requires measured reference reachability under equivalent resources, measured local non-response with an explanation and a named receiving milestone. INFEASIBLE requires the §6 evidence. N/A removes a structurally inapplicable line discovered at runtime. M0 is the only planned gate and must close or resolve every outstanding line. Correctness and structural items are binary.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|

No student experiment was recorded before this patch. The iteration-zero stop was the missing milestone.

## 5. Global correctness / performance gate

- Apply `eval/leaderboard.py` SOL-ExecBench correctness on every workload and round. The card's defaults require at least 0.99 of elements to satisfy `|C − reference| ≤ 0.01 + 0.01 × |reference|` in each comparison, plus the original shape, dtype, finite-value, nonzero-output and integrity checks. These are card constants. The additional precision contract is off for this run.
- Retain the frozen card's timing, inputs and output allocation. Treat missing device timing activity or a missing workload as incomplete gate evidence. Use local locked GB300 readings to verify the build and report directional latency. The archived public B200 leader score is 1.0 [MEASURED, `prior/baseline-b200.json`]. The archived seed result has incomplete timing coverage. An official B200 result for the delivered tree remains to be established.

## 6. Rules

- Deliver at the student's chosen granularity subject to the DAG. Pre-green build sub-steps use compile plus local probe self-checks and may be NEUTRAL. Submit `M0-gate` as a separate acceptance row. Freeze the ABI and resource topology on delivery. Pipeline depth and layout modes are seed starting values for separately authorized decisions.
- Record one reading per measured tree with [MEASURED, job] provenance. Mark derived expectations [ESTIMATE] and state their basis. After green, revert regressions outside the measurement noise. For a combined delivery, join its decision IDs with `+` and record the shared budgets and knobs. A REVERT on a bundle prices only the composite and triggers unbundling for attribution.
- Mount any newly introduced runtime-sensitive mechanisms one at a time with a smoke result per mount. If the same bundle FAILs twice in a row at whole-machine scope, unbundle it. A temporary conservative delivery must start with `[PLACEHOLDER: <id> → <required form>]`. Restore mechanisms individually, record `[RESTORED: <id>]` for each restoration and clear the placeholder ledger before submitting a gate.
- Allowed sources are the staged workspace kernel, read-only card and harness, this milestone, the hardware KB and locally installed DSL interfaces. `prior/SOURCES.json` lists the seed's license as unknown. Use the already-staged workspace copy and require a permitting license for any additional code transfer from a prior. Oracle/reference implementation sources, other branches and code copied from online sources are forbidden. The harness rejects boundary violations. Hardware-interface examples belong in the GPU-certified KB.
- INFEASIBLE requires a metric-by-metric reference comparison and a reachability counter-proof. The driver stops only on the meta diagnosis `cause_class: INFEASIBLE` when reachability is BLOCKED and the analytic floor exceeds the target by the policy margin.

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

Card constants from `eval/leaderboard/problem.json`. `N = K = 4096` and all tensors are FP16. The table preserves card order.

| Workloads | M values in order |
|---|---|
| wl0–wl15 | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136 |
| wl16–wl29 | 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24 |
| wl30–wl42 | 16, 8, 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 |

D0.1 seed parameters [ESTIMATE, transcribed from the staged source before GPU verification]. The stride-aware predicate is non-contiguity or less than 16-byte pointer alignment on any argument. It takes precedence over the aligned regimes.

| Regime | Tile M × N × K or reduction geometry | Starting configuration |
|---|---|---|
| Stride-aware | 32 × 64 × 64 | 4 warps, 3 stages |
| Aligned `M = 1` | 4 columns per CTA, full K | 4 warps |
| Aligned `1 < M ≤ 16` | 16 × 16 × 128 | 4 CTA-local K partitions, 4 warps, 3 stages |
| Aligned `16 < M ≤ 128` | `min(64, next_power_of_2(M))` × 64 × 256 | 3 operand stages, 1 accumulator slot, B-first MMA, direct store |
| Aligned `128 < M ≤ 256` | 64 × 128 × 128 | 4 operand stages, 1 accumulator slot, B-first MMA, direct store |
| Aligned `M > 256` | 128 × 256 × 64 | 4 operand stages, 2 accumulator slots, A-first MMA, TMA output segments 32 columns wide, M-group 4 if `M > 1024`, otherwise 1 |

- Persistent CTAs use 4 epilogue warps plus 1 supply warp and 1 MMA warp [ESTIMATE, seed roles]. The worker count is `min(ceil(M / tile_M) × ceil(N / tile_N), effective_sms)`. For `wl40` [ESTIMATE], the tile grid contains 1,024 tiles and uses a grid of 148 workers with the local override and 152 queried SMs. Without the override use the queried count.
- The largest persistent operand ring uses 192 KiB and its output staging face 8 KiB before barrier overhead and padding [ESTIMATE, FP16 element count × element size]. Require opt-in and verify the full allocation against the per-CTA ceiling. The logical FP32 accumulator payload for both slots is 256 KiB [ESTIMATE, `2 × 128 × 256 × 4` bytes]. Verify that the rounded allocation fits 512 columns and account for its one-CTA TMEM residency ceiling. Independently verify resource fit for every other regime.

**D0.2 segmented register budgets** [MEASURED, static control-flow liveness on the SM100 and SM103 persistent binaries from smoke job 1795758460, tree `4399e49`]. Each cap is the maximum per-thread count of live non-accumulator 32-bit general-purpose register words across the compiled variants for that tile. Packed FP16 output is included. The FP32 register readout is tracked separately. Descriptor and predicate lifetimes are part of the schedule, and the compiled resource check accounts for the whole allocation against §0.

| Persistent tile M × N × K | Supply incl. prologue | MMA issue and handoff | Epilogue wait and tail | Epilogue drain and store | Peak live FP32 readout words/thread |
|---|---:|---:|---:|---:|---:|
| 32 × 64 × 256, direct | 4 | 7 | 27 | 40 | 16 |
| 64 × 64 × 256, direct | 4 | 6 | 68 | 85 | 32 |
| 64 × 128 × 128, direct | 3 | 4 | 5 | 39 | 64 |
| 128 × 256 × 64, staged | 12 | 3 | 18 | 28 | 32 |
