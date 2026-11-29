# rsi-fb-006 milestone

## 0. Problem statement and target

target_ms: 0.0084020424
target_window: device

- Operator: FP16 dense GEMM on the frozen FlashInfer SOL-ExecBench card.
- Reference: the card's eager PyTorch definition judges values. The official scoring baseline is the card's `T_b`. The target above is the geometric mean of the frozen `T_SOL` device times [MEASURED, `eval/leaderboard/problem.json`]. The public B200 leader is SOL 1.0 [MEASURED, `prior/B200_CAMPAIGN.json`].
- Evaluation: `eval/leaderboard.py` runs the frozen card with a cold-L2, per-call CUPTI kernel-span device window. Correctness and coverage apply to the entire card.
- Hardware: official NVIDIA B200 SM100, 148 SMs [MEASURED, B200 run hardware policy]. Local GB300 SM103 serves correctness, compilation and diagnostic profiling. Model capacity at B200 = 1.0 for the verified FP16 instruction path [ESTIMATE, B200-normalized budget]. Rank and promote candidates using official full-coverage B200 results.
- B200 ceilings [ESTIMATE, specification bounds from `prior/HARDWARE.md`]: shared memory 48 KiB default per CTA, 227 KiB opt-in per CTA and 228 KiB per SM including padding and concurrent CTAs. Registers 255/thread and 65,536/SM with at most 1,024 threads/CTA, 2,048 threads/SM, 64 warps/SM and 32 CTAs/SM. TMEM at most 512 columns per SM including concurrent CTAs and allocation granularity. HBM budget 180,000,000,000 bytes including harness and allocator usage, native allocations and runtime headroom. Use the strictest residency constraint. Clamp SM-sized grids, split counts and workspaces to the lesser of the queried SM count and `FK_TARGET_SMS` when set, and use the queried count otherwise.

## 1. Problem contract (Math Spec)

- Interface: `run(A, B, C)` writes the preallocated output `C` on the calling stream. `A[M,K]`, `B[N,K]` and `C[M,N]` are FP16 with tensor strides determining the layout. The weight tensor is indexed by output column then reduction position.
- Definition: for each valid row `i` and output column `j`, `C[i,j] = sum_k A[i,k] * B[j,k]`, with the result stored as FP16. The equivalence judge is the card's reference and tolerance in §5.

## 2. Decision DAG + phase order

| Phase | Decisions | Goal |
|---|---|---|
| M0 | D0.1 → D0.2 → M0-gate | Establish a full-coverage B200 seed by testing a dispatch, schedule and resource contract for the failed large partial-row regime. |

- D0.1 is the root. The exact source-matched seed in `prior/submission.py` is the A/B control.
- Reference baseline [MEASURED, `arch_baseline.json` and frozen card]: B200 scoring `T_b` device-window geomean 0.0268533911 ms, with a per-workload baseline for the complete group. The supplied baseline has no NCU counters and this run config disables the NCU hook. Use the card's CUPTI launch trace and a probe verdict for the mechanism check.

## 3. Decision details

### M0 — Full-workload coverage

#### D0.1 — Descriptor-free GEMM for the large partial-row regime

- **Action:** From the source-matched seed, evaluate a separate masked, descriptor-free Triton FP16 GEMM with FP32 accumulation for the entire output of large invocations with a partial seed row tile.
- **Purpose:** Isolate dependence on the large-route global tensor descriptors and TMA path while preserving the destination-passing contract. [MEASURED, official B200 submission 106684] The seed reported 0.4687 SOL with a single runtime error (see Worked Example). [MEASURED, latest completed official B200 submission 107723] Its TMA-prefix/masked-tail trial reported 0.372399 SOL with further runtime errors. The full-invocation variant removes the prefix as a variable.
- **Trigger condition:** Start with the reported failing workload on the exact 106684 seed. Match the card's inputs, shape, strides, dtype and observed allocation alignment. Record the selected route, then check launch status and stream synchronization in an isolated diagnostic run. On a fresh run, check whether the unchanged timing protocol records kernel activity and a valid device span. Record launch failure, successful launch with missing activity, or successful timing separately. Compare seed and candidate on identical inputs even if the local seed passes. Dispatch the candidate when the seed would select its largest contiguous, aligned regime and the row count has a nonzero remainder against the seed row tile. Keep all other dispatch cases on the seed.
- **Cost:** [ESTIMATE] Full-route replacement may increase weight traffic or lose persistent reuse and TMA overlap. Use one CTA per output tile, independent tiles, bounds-masked input and output accesses, direct FP16 output, and no cross-CTA accumulation or global scratch. Use the card strides. Keep the running FP32 accumulator CTA-local and allow compiler-managed operand staging inside the B200 limits in §0. Inspect compiled static plus dynamic shared memory, registers, thread count, TMEM and spill usage before a GPU benchmark. A launch with GMEM tensor descriptors or TMA, a missing timed activity record, a correctness miss, or incomplete official B200 coverage falsifies the candidate contract.
- **Depends on:** none.
- **Verification:** [VERIFY: correctness] Use a GPU probe for synchronized completion, selected kernel activity and operand/output path evidence. Check the dense FP16 operand path and FP32 accumulation in the SM100 compile report. Validate the written output with the frozen evaluator.
- **Topology:** The new route uses pointer-based GMEM loads/stores with row masks, independent CTA-owned output tiles and no explicit producer/store warp specialization or descriptor-backed staging. Operand staging within a CTA is compiler-managed. The intermediate MMA consumption-path ledger is empty because there is no intermediate GEMM output consumed as an operand by another GEMM. The new route has [SYNC: none], [GATHER: none] and [PHASE: none] for cross-role handoff, indirect input feeds and inter-consumer phasing respectively.
- **Build self-check:** In the probe, verify the new route on the reported failure and verify seed dispatch on a tile-aligned control. Record the launched kernel and its current compiled global memory path, using the compilation artifact as report evidence and a GPU probe verdict for the gate. Use local SM103 diagnostic execution and compile the exported variant for SM100. Keep synchronization probes outside the production timing path.

#### D0.2 — SM100 schedule and segmented live-set contract for the D0.1 repair

- **Action:** Qualify the existing D0.1 large partial-row route against the SM100 issue order and per-segment non-accumulator live-set caps in Worked Example.
- **Purpose:** Verify that D0.1 hides operand-copy latency while keeping its live fragments within the B200 budget. Use the strongest incomplete official seed to prioritize the repair and the completed failure receipts in Worked Example to select launch and timing regression controls.
- **Trigger condition:** Compile the specialization selected for the seed's reported large partial-row failure. Run the route/activity probe on that case and the official regression controls in Worked Example. Compare the repair and seed on identical card inputs and record synchronized launch, valid CUPTI activity and correctness separately. The controls outside the repair predicate must retain seed dispatch.
- **Cost:** Outstanding copies occupy an additional shared-memory operand slot while the current tile is consumed. Check static and dynamic shared memory, registers with allocation rounding, warps, TMEM and scratch against §0 for concurrent CTAs. If a cap is exceeded or spills appear, evaluate narrowing operand or address lifetimes within the measured schedule [ESTIMATE]. Start with address and mask temporaries, then test shorter-lived operand fragments. A persistent spill or a failed wait-target check falsifies the candidate within this contract and goes back to meta with the compile and probe evidence.
- **Depends on:** ⇐ D0.1.
- **Schedule and live-set contract:** [MEASURED, SM100 compilation and disassembly of the D0.1 repair in Worked Example] `i` denotes a reduction tile consumed in the current loop beat.

  | Segment | Issue order, wait target and overlap | Fragments allowed to coexist |
  |---|---|---|
  | Prologue | Prime the first two reduction tiles. Issue and commit the A copy before the B copy for each tile using separate copy groups. | Accumulator initialization, pointer and shared-slot addresses, row masks and copy temporaries. Operand payloads stage in shared memory. |
  | Wait and consume | For tile `i`, wait for the A and B groups of `i`, issued in the prologue for the first two beats and in beat `i-2` thereafter. The wait permits the groups for `i+1` to remain outstanding. After CTA synchronization, load the ready shared fragments and issue warp-synchronous FP16 MMA while the next tile's copies can progress. MMA result dependencies serialize updates to the FP32 accumulator. | Running FP32 accumulators, the current tile's packed A and B register fragments and their address and loop temporaries. The next tile's operands remain in shared memory or in flight to it. |
  | Refill | Order the reused slot after its current readers with a CTA barrier. Issue and commit A then B for `i+2` after the current tile's MMA issues, when another tile exists. The following beat consumes `i+1` before waiting on this refill. | Running FP32 accumulators, refill pointers, indices, masks and control values. Current MMA operand fragments end at their last use. |
  | Drain and pack | After the final reduction tile, drain the operand copy queue before reusing shared memory. Once the final MMA result for a fragment is available, pack it to FP16 and end that fragment's FP32 live range at conversion. | Unconverted FP32 accumulator fragments, newly packed FP16 fragments and output address/mask temporaries. |
  | Output exchange and store | Complete each shared layout exchange before reading that slice for a masked vector store. CTA barriers order exchange reads and slot reuse. | Packed FP16 exchange and store fragments with output address and mask temporaries. |

- **Verification:** [VERIFY: correctness] Tie the local GPU route/activity probe to the exact exported specialization compiled for SM100. Use the compiled IR and disassembly as report evidence for the wait targets, shared-memory exchange and live-range accounting. Record the cap and observed peak for each segment, along with spill and resource metadata.

### M0-gate

- [ ] Entry prerequisite: record a passing whole-machine smoke probe for the candidate tree. Each dispatched kernel must lower for its real workload and complete its launch under synchronization.
- [ ] [VERIFY: correctness] The frozen card evaluator passes on every workload locally. The official B200 receipt for the same candidate source must show every workload correct and timed under the official protocol (full group count in Worked Example).
- [ ] Mechanism-verification line [VERIFY: correctness]: record a passing route/activity probe. For an affected invocation, the trace contains the candidate GEMM and zero seed TMA kernel launches [ESTIMATE, single output-producing direct GEMM contract]. The TMA trace stays on the tile-aligned control. Tie the launched specialization to the compiled pointer-based GMEM path. The affected workload must produce a valid CUPTI kernel-span reading on the official B200 card, matching the scored reference's timed coverage. A correct output alone does not close this line.
- [ ] Mechanism-verification line [VERIFY: correctness]: record a passing GPU probe for the D0.2 repair and control dispatch, backed by the exact candidate's SM100 compile report. The report must show current-tile copy completion with next-tile copies permitted in flight, the final drain before shared reuse, and all segment peaks within the measured Worked Example caps without spills. The official B200 receipt must show the repair and every named regression control correct and timed in the frozen reference's device window.

Gate rulings:

- **PASS** records the criterion and its [MEASURED] job or official receipt in one line.
- **DEFERRED** requires a measured ref pass inside the same resource envelope, measurement that local levers cannot move the line with a mechanism explanation, and a named later gate whose lever can falsify that explanation. Coverage, correctness and structural completion are rigid. This graph currently ends at M0, so every applicable line needs a final ruling here.
- **INFEASIBLE** requires the Rules comparison and is resolved through the next meta diagnosis.
- **N/A** removes a structurally inapplicable line discovered at runtime. Keep a missed applicable line open for diagnosis.

## 4. Known dead ends

| Evidence | Consequence for D0.1 |
|---|---|
| [MEASURED, iteration 0 run.log] The run ended EXHAUSTED before evaluation because the milestone was absent. | There is no current-run correctness, mechanism or performance verdict. |
| [MEASURED, official B200 107723] The mixed TMA-prefix/masked-tail variant moved the runtime failures to the cases listed in Worked Example. | Use the source-matched 106684 seed to isolate the full-route candidate. Include those latest failed cases in launch and activity regression checks. The receipt does not attribute failure to a specific instruction. |
| [MEASURED, `prior/B200_CAMPAIGN.json`] Submission 107747 is pending on an independent GEMV reduction variant. | Use 107723 as the latest completed feedback and keep D0.1 independent of the pending change. |

## 5. Global correctness / performance gate

- Correctness uses the frozen SOL-ExecBench tensor sanity checks and per-workload tolerance from `eval/leaderboard/problem.json` and `eval/leaderboard.py`. The card defaults bound absolute error by `0.01 + 0.01 × |C_ref|` for at least 99% of values [ESTIMATE, evaluator's specified thresholds]. Preserve all workloads, output writes, input generation, integrity checks and timing protocol.
- Keep successful synchronized launch, valid CUPTI timing activity and numerical pass as distinct recorded outcomes. A local SM103 timing or timer fallback is diagnostic only. When the mechanism check misses, compare the actual launched specialization and its activity against the seed control before assigning a cause.
- Use §0's official B200 objective and frozen reference device window for performance comparisons after full coverage. M0 acceptance is the §3 coverage, correctness and mechanism checklist.

## 6. Rules

- Deliver D0.1 independently. File M0-gate as its own ledger row. Build sub-steps use compile and GPU probe self-checks. If mounting a new launch-sensitive mechanism, give each mount its own smoke. If the same multi-decision package fails whole-machine twice in a row, unbundle under POLICY §3 and record any temporary placeholder and its restoration before gate closure.
- Record one measurement per post-green commit with provenance, and record build-only scaffolds as NEUTRAL with probe evidence. Revert measured regressions beyond noise under the watermark rules. If bundling future decisions, record shared resource budgets and use the composite decision id for attribution and retries.
- Label measured evidence `[MEASURED, source]` and predicted costs `[ESTIMATE]` with the basis. Keep the frozen API and topology after M0. Gate closure requires mechanism evidence even when the device time meets its target.
- Allowed inputs are this milestone, the frozen card and harness, the run's supplied reports and `prior/` artifacts, certified `hw_kb/` guidance, and public mechanism references. Keep sealed reference bodies, other runs' solutions and protected evaluator internals outside the implementation inputs. Respect prior-source licences. Reject copied online implementation code, oracle body transcription and evaluator changes under POLICY §4 and the frozen evaluator checks.
- INFEASIBLE requires a metric-by-metric reference comparison in the same resource envelope and a supported reachability counter-proof under the template. Only the meta diagnosis can stop the run on that basis.

### B. Tightness rules for performance metric lines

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

- Frozen card [MEASURED, `eval/leaderboard/problem.json`]: `N=2048`, `K=4096` and 29 workloads. In card order wl0–wl28, `M` is `6, 1, 34, 969, 16, 15, 15813, 11938, 64, 17, 952, 172, 16294, 12251, 63, 2, 93, 4, 289, 5, 25, 8, 492, 14915, 32, 12853, 11006, 8828, 128`. M0 requires 29/29 correct and timed on official B200, the full scored reference group.
- Reproducer [MEASURED, official B200 106684 and `prior/B200_CAMPAIGN.json`]: 0.4687 SOL, 28/29 timed, `RUNTIME_ERROR` at wl26 (`5ead6f71a44e46e2968fe3da8124b6af`). Confirm seed SHA-256 `60b974dd83cc15e8944ab4bedbf6f54d8c88d05e729bd1b21d4d292a23d4e25d`. The seed's largest aligned contiguous regime is `M > 1024` with a 128-row tile (source: `prior/submission.py`). At `M=11006` the remainder is 126 rows [ESTIMATE, `11006 mod 128`]. Use synthetic `M=11008` as a tile-aligned dispatch probe [ESTIMATE, next tile multiple]. That diagnostic does not change the card.
- Regression cases [MEASURED, official B200 107723 and frozen card]: 0.372399 SOL, 24/29 timed, runtime errors at wl1, wl2, wl6, wl8 and wl11 with `M=1,34,15813,64,172` respectively.
- Candidate starting point [ESTIMATE, geometry of the seed's existing strided path]: tile `32 × 64 × 64` in M/N/K, 4 warps and 3 compiler stages as starting values. Bare staged FP16 input payload is 36,864 bytes per CTA before padding and compiler temporaries [ESTIMATE, `3 × (32 + 64) × 64 × 2`]. Check compiled resource usage against §0 and confirm the absence of global scratch. SM100 compilation alone leaves launch and timing activity to the probes and official evaluation.
- D0.2 SM100 specialization [MEASURED, Triton 3.6.0 compile of D0.1 tree `6eedc04a29d3848e0dc6cc6d6657736b73f3feeb`, `kernel.py::_large_partial_rows_gemm`, `nvdisasm` and `cuobjdump`]: wl26 at `M=11006`, FP16 A/B/C strides `(4096,1)/(4096,1)/(2048,1)` and 16-byte pointer divisibility. The `32 × 64 × 64` tile, 4 warps and `num_stages=3` lower to two physical shared-memory slots per operand. The loop uses `DEPBAR.LE SB0, 0x2` for the two current A/B groups with the next tile's two groups permitted in flight, and the epilogue drains with `DEPBAR.LE SB0, 0x0`. The dense FP16 path uses `HMMA.16816.F32`, with `LDSM` operand reads and `STSM`/`LDS` for the packed output layout exchange. The compile reports 24,576 bytes dynamic shared memory plus 1,024 bytes function static shared memory, 56 allocated registers per thread, zero stack/local bytes, zero TMEM and zero global scratch. [ESTIMATE, §0 and compiled footprint] The 128-thread CTA has a residency ceiling of nine CTAs per SM from the shared-memory and register budgets, subject to the strictest effective allocation and residency limit.
- D0.2 non-accumulator GPR caps [MEASURED, the same SM100 cubin, `nvdisasm -c -lrm narrow` with FP32 accumulator registers excluded by def/use]: prologue 36 words/thread (`0x0000–0x0810`), wait and consume 38 (`0x0820–0x0b20`), refill 34 (`0x0b30–0x0d10`), drain and pack 15 (`0x0d20–0x0ea0`), output exchange and store 17 (`0x0eb0–0x0fc0`). The running accumulator accounts for 16 FP32 words/thread in steady state. Count packed FP16 words as non-accumulator GPRs and record uniform registers and predicates separately. These readings are static compile evidence. [MEASURED, GB300 jobs 1795827309 and 1795828216] The D0.1 tree passed local route/activity smoke and full-card correctness.
- D0.2 official controls [MEASURED, live B200 feedback for completed submission 107747 and frozen card]: 0.399477 SOL, 26/29 timed, `RUNTIME_ERROR` at wl2 (`M=34`, `f4513ae887ae4d42946dcf6630671c22`), wl10 (`M=952`, `1a8ac05e5c784f87849356996308c0a4`) and wl28 (`M=128`, `477715ab00314b1f85c0b660e32f00e0`). This receipt supersedes the pending status in the §4 campaign snapshot. Keep these controls on seed dispatch and check each one on the same official B200 source as the wl26 repair. [MEASURED, latest completed official B200 submission 107809 and frozen card] 0.389599 SOL, 27/29 timed, `RUNTIME_ERROR` at wl6 (`M=15813`, `0d81c8cba4e0419d930c49f025bf248a`) and wl26. Use wl6 as the other large partial-row regression case alongside wl26. Submission 106684 remains the strongest incomplete seed.
