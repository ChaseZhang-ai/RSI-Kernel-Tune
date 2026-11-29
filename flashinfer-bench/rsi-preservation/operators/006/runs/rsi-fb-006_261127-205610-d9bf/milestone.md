# rsi-fb-006 milestone

## 0. Problem statement and target

- **Scope** — Destination-passing FP16 GEMM on the frozen SOL-ExecBench card in `eval/leaderboard/problem.json`. Grade the full workload group on B200. Use the locked GB300 runner for local evidence with the B200 ceilings in `prior/HARDWARE.md`.
- **Timing reference** — [MEASURED, `arch_baseline.json`] Official B200 scoring baseline `T_b`, 0.026853391085167714 ms geometric mean over the card in the CUPTI kernel-span window. The eager definition is the correctness reference. The B200 archive supplies timing and has empty NCU and kernel tables.
- **Equivalence threshold** — [MEASURED, run policy in `student/governor_ledger.jsonl`] The configured target is the card's official `T_SOL` geometric mean to the stored precision, equivalent to dividing `T_b` by the card's aggregate equivalence ratio [ESTIMATE, ratio derived in Worked Example].

target_ms: 0.0084020424
target_window: device

## 1. Problem contract (Math Spec)

- `run(A, B, C)` writes the supplied FP16 destination. For FP16 `A[M,K]` and `B[N,K]`, each `C[i,j]` is the sum of `A[i,k] × B[j,k]` over the reduction dimension, within the card's tolerance. Preserve strides, destination bounds and input immutability. An empty row dimension requires no output work.

## 2. Decision DAG + phase order

- **M0** — D0.1 → D0.2 → M0-gate. D0.2 adds the resource-topology contract to the delivered foundation before the separate closing gate.
- **Architecture evidence** — Use the unchanged seed in `prior/submission.py` as the local construction reference. Pair each seed and delivery observation by exact card UUID, shape, layout and seed on the same locked GPU, with the B200 worker cap. Match the same route on the SM100 compile. The official B200 archive supplies the timing target. The local seed supplies the resource-topology evidence in Worked Example.

## 3. Decision details

### D0.1 Deliver the runnable foundation

- **Action** — Preserve the delivered destination-passing dispatch across the empty, vector, CTA-local split-K, stride-aware and explicit descriptor-fed routes. The large-row route writes its sliced FP16 output from registers directly to the row-masked destination.
- **Purpose** — Cover the card with the delivered single-result-kernel paths and bound writes on the large-row tail.
- **Trigger condition** — A D0.1 KEEP identifies the delivered tree for certification.
- **Cost** — Route-specific CTA scratch, operand staging, accumulator residency and writeback storage. Persistent routes consume the clamped worker grid.
- **Depends on** — None.
- **Verification** — [VERIFY: correctness] Full-card destination-passing judge on the delivered tree.

### D0.2 Certify the D0.1 resource topology by route

- **Action** — Certify and freeze the delivered resource ownership, exchange paths, issue and wait relations, and segmented live sets against the workload-matched seed, including the delivered large-row writeback delta.
- **Purpose** — Detect incorrect dispatch, staging, premature slot reuse and capacity violations before M0 closes.
- **Trigger condition** — After D0.1 KEEP and before M0-gate, collect missing matched evidence at the Worked Example sentinels. Start with the exact UUIDs with archived official runtime failures. Exercise the stride guard separately with a valid view at a card shape.
- **Cost** — A paired route probe and an SM100 compile/resource record for each distinct specialization. Budget static and dynamic shared memory, padding, barriers, rounded register and TMEM allocations, spills, resident CTAs, and total HBM with runtime headroom. Bound persistence by output tiles and the queried SM count clamped by `FK_TARGET_SMS` when set.
- **Depends on** — ⇐ D0.1.
- **Verification** — [VERIFY: correctness] Use the route probe verdict, compiler resource report and the full-card judge. Use direct counters where captured and retain compiled instruction transcriptions as report evidence.

**Ownership and consumption ledger** — Each nonempty call has one result kernel and no inter-kernel workspace. FP32 accumulation stays with the CTA owning the result until FP16 writeback. Intermediate consumption-path ledger for MMA-result-to-MMA operands: **none**. End the matrix chain at the epilogue or the CTA-local FP32 merge. A/B rings are input staging and the optional C stage is output staging. [GATHER: none] Input addresses are affine. [PHASE: none] The explicit pipeline has a single MMA consumer role.

| Route | Shared-buffer owner, lifetime and write → read atom | Issue order and wait target |
|---|---|---|
| Vector reduction | [MEASURED, matched SM100 SASS] FP32 register partials cross warps through CTA-owned reduction scratch via `STS → LDS`, from partial publication through merge. | Load the current row and weight fragment, reduce within the owning CTA and convert the merged result. On the reused-weight variant, keep the weight fragment across its assigned rows. |
| CTA-local split-K | [MEASURED, matched SM100 SASS] CTA-private A/B stage fill uses `LDGSTS` and operand read uses `LDSM`. CTA-local layout and merge exchanges use `STSM/LDSM` and `STS/LDS`. FP32 dot partials are register-resident through the contributing partitions' final dot and merge. | [MEASURED, matched SM100 TTGIR] A/B slice pairs are issued before the loop. Each loop wait names the pair consumed in that iteration, leaving the later pair in flight as the current pair feeds MMA. Refill follows consumption and the async pipeline drains before merge and conversion. |
| Stride-aware dot | [MEASURED, matched SM100 SASS, synthetic stride sentinel] The contiguous operand stages via `LDGSTS → LDSM`. The strided operand stages via `LDG` followed by `STS → LDSM`. Compiler layout exchanges use `STSM/LDSM` or `STS/LDS`. FP32 accumulation stays in registers. | [MEASURED, matched SM100 TTGIR] The contiguous operand's prefetch prologue precedes the loop. The current strided operand is gathered by affine offsets before the dot. The current-slice wait names the oldest contiguous prefetch while a later request can remain in flight. Drain the async groups before writeback. |
| Explicit descriptor-fed dot [SYNC: mbarrier-pipeline] | [MEASURED, matched SM100 SASS/PTX] CTA-private A/B rings use global-to-shared TMA writes and shared-descriptor MMA reads. The producer and MMA role exchange readiness and retirement through the input ring's barrier pairs. The MMA and epilogue roles exchange final-MMA and TMEM release signals through the accumulator-slot barrier pairs. FP32 output stays in CTA-owned TMEM until readout. The staged epilogue owns its CTA-private FP16 buffer from `STS.128` until the shared-to-global TMA read retires. The delivered large-row epilogue reads slices from TMEM and issues predicated vector global stores with zero C exchange stages. | [MEASURED, matched SM100 PTX handoff paths] Initially free slots allow supply ahead of the first MMA, which needs the first complete A/B pair. Later slices may transfer during current-slice MMA. The consumer waits for the current tile's current slice and the producer waits for retirement of the previous generation on wraparound. The epilogue waits for the final MMA of its current output tile. In persistent routes with a distinct free TMEM slot, current-tile readout and conversion can run while the next output tile's MMA is in flight. Slot reuse waits for release after the previous tile's last TMEM read. Staged writeback waits for the previous TMA reader before overwriting the FP16 stage and drains the last store before exit. |

**Issue and live-set pair** — During supply, allow the current operand and address/descriptor/barrier temporaries alongside the live shared stages. During reduction or MMA, allow current operands and the corresponding handoff state alongside live FP32 registers or TMEM. During merge and epilogue, allow the current readout or partial fragment, converted result and store/address temporaries. End the upstream FP32 fragment's live range at conversion or final accumulation use. Use the prologue and segment bounds in Worked Example. Verify the matching binary for each route, accounting separately for per-warp uniform registers, and record when the non-accumulator bound comes from the whole-kernel allocation.

**Falsification and yield order** — An incorrect wait generation, unexpected buffer or launch, capacity breach, nonzero spill on an otherwise spill-free matched route, or a live-set overrun falsifies the affected predicate. For a live-set miss, check retained converted fragments, then overlap of address and handoff temporaries. Record the failing route and segment and return structural alternatives as [ESTIMATE] candidates for a priced diagnosis. Keep an unresolved topology predicate at M0.

#### M0 Gate

- [ ] **Whole-machine smoke certificate** — Require a job-backed PASS for lowering and launching every delivered kernel at a real card shape, exact archived failure workloads, and the separately labeled stride guard. Record the delivered SHA and launch route. Use the reduced memcheck as supporting tail evidence.
- [ ] **Correctness** [VERIFY: correctness] — The unchanged full-card judge passes on the delivered tree.
- [ ] **Resource-topology mechanism-verification line** [VERIFY: correctness] — Require [MEASURED, job] PASS of a matched route probe with the compiled topology and SM100 resource report. Require one result launch per nonempty call, the expected route and ownership ledger, current-slice and prior-generation handoffs, zero local load/store sectors on the spill-free matched cases, and B200 capacity compliance. For direct writeback, require unchanged input/accumulator topology, zero compiled C exchange stages, and predicated row stores. The direct route must reduce dynamic shared memory relative to the matched seed [MEASURED, Worked Example]. An uncaptured route or a failed structural predicate keeps M0 open.
- [ ] **Sync mechanism-verification line** [VERIFY: ncu-direct] — On the explicit MMA sentinels, require `tensor_pct` ≥ 0.80 × the workload-matched seed reading [ESTIMATE, lower-bound sanity check against loss of overlap, with headroom for the epilogue change]. Check the in-flight relation in the matched compiled report. Record `stall_barrier` against the matching seed with 1.25 × its reading as an advisory upper band [ESTIMATE, policy default for stall attribution]. Results inside the tensor band still require the handoff and resource predicates.
- **Rulings** — PASS records a job and its observation in one [MEASURED, job] line. DEFERRED requires same-envelope reference reachability, measured local nonresponse with a mechanism explanation, and a named receiving gate with a falsification test. Correctness and structural completion are binary. N/A removes only a metric established as structurally inapplicable at runtime. Use §6 for INFEASIBLE and settle all applicable lines at the final gate.

## 4. Known dead ends

- [MEASURED, `prior/B200_CAMPAIGN.json`] Earlier official submissions missed workloads with RUNTIME_ERROR and empty detail. See the exact case mapping in Worked Example. The archive establishes failures on those sources. Their causes require diagnosis.

## 5. Global correctness / performance gate

- **Correctness** — Use the unchanged SOL-ExecBench judge, workload coverage, tolerance and integrity checks in `eval/leaderboard.py`.
- **Timing** — Record the card's CUPTI kernel-span group geometric mean and use §0 for the global threshold. M0 closes on correctness, topology and mechanism evidence. Judge campaign gains by complete correctness-qualified official B200 SOL.

## 6. Rules

- Deliver in any dependency-respecting granularity. Before first green, compile and probe each substep and record NEUTRAL. After green, measure each changed tree once and reuse the same tree's reading for evidence-only acceptance. Submit the gate as its own row. Smoke each new high-risk mechanism before mounting another.
- Revert independent regressions outside run noise. For bundles join IDs with `+`, state shared budgets and knobs, and attribute the reading to the bundle. If the same bundle fails whole-machine verification twice, unbundle before retrying and clear any triggered placeholder through the restoration ledger before closure.
- Label observations [MEASURED] with their job or artifact and derived values [ESTIMATE] with their basis. M0 freezes the topology at closure. Tune levers through later declared decisions.
- Read the card, checked-in delivery, run evidence, licensed prior material and GPU-certified KB. Consult `prior/SOURCES.json` before reusing prior code. Student access excludes oracle, sealed and reference source paths listed in `loop.toml`. Reject copied online or unlicensed code. Put hardware-interface recipes in the KB and keep kernel implementation bodies outside the milestone.
- **INFEASIBLE** — Compare the failed metric to the reference metric by metric. Same-envelope reference success establishes reachability. Only meta can stop the run through an INFEASIBLE diagnosis with BLOCKED reachability and the policy's [ESTIMATE] `floor_opt > target × 1.20` test.

### Tightness rules for performance metric lines

Performance metric lines may appear in early milestones in a relaxed form as health checks, but
**the comment must state what exactly is being caught and what is let through**; the tightened
version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
INFEASIBLE.

Performance relaxation during the rebuild phase is distinguished by companion group, not applied
across the board: **intermediate commits inside a companion group** (declared in the ledger) are
expected to regress (let through, not refined; the performance account is settled in full at the group's
end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can be
estimated in magnitude) that regresses is a red flag of a dubious implementation → refine it within
this step before freezing, rather than letting it through and freezing.
**Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
implementation" cannot be told apart from "the concept is useless at this shape", so no forced
judgment — just A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid /
binary throughout, with no relaxed version and no deferral.

## Worked Example

- **Frozen card and threshold** — [MEASURED, `eval/leaderboard/problem.json`] 29 workload UUIDs with `N=2048`, `K=4096`. [ESTIMATE, official card timings] The ratio of the geometric means of `T_b` and `T_SOL` is about 3.19606. The resulting device-window threshold is the one in the run ledger and §0.
- **Starting configurations** — UUIDs and row counts below are [MEASURED, card]. Tile and dispatch values are [ESTIMATE, D0.1 and seed source configurations] until confirmed on the matching compiled specialization.

| Route | Sentinel | Exact UUID | Starting configuration |
|---|---|---|---|
| Single-row vector | wl1, M=1 | `ff70a7abf26848aba6424c7571f777d4` | 4 output columns per CTA, 8 warps |
| Reused-weight vector | wl15, M=2 | `05961b272663429c878b1d87511f274f` | 2 output columns per CTA, 4 warps |
| Split-K, weights first | wl0, M=6 | `bcc2cc41b7464e54b0c4d11e65da96d8` | Through M=16, 16×16×128 tile, 8 CTA-local K partitions, 4 warps, 3 stages |
| Split-K, activations first | wl9, M=17 | `f3fc0b3875a240289fa1cee3be00d318` | M=17–32, 32×16×128 tile, 8 CTA-local K partitions, 8 warps, 3 stages |
| Explicit per tile | wl2, M=34 | `f4513ae887ae4d42946dcf6630671c22` | M=33–192, 64×64×128 tile, 5 input stages, 1 TMEM slot, 64-column staged output |
| Explicit persistent | wl18, M=289 | `b1b357ea7c98484491f5baed129223e1` | M=193–512, 128×64×128 tile, 4 input stages, 2 TMEM slots, 64-column staged output |
| Explicit persistent | wl3, M=969 | `e5931dc39ece4669b866483e6e2d6773` | M=513–1024, 128×128×64 tile, 6 input stages, 2 TMEM slots, 128-column staged output |
| Explicit grouped persistent | wl26, M=11006 | `5ead6f71a44e46e2968fe3da8124b6af` | M>1024, 128×256×64 tile, M grouping 8, 4 input stages, 2 TMEM slots, 32-column epilogue slices. Seed uses TMA writeback. Delivery stores directly with row bounds. |
| Stride/alignment guard | Synthetic valid stride view at wl2 shape | — | 32×64×64 tile, 4 warps, 3 stages. Check noncontiguity or a pointer failing 16-byte alignment before selecting a contiguous route. |

- **Shared payload** — [ESTIMATE, allocation shapes and FP16 element size] For tile dimensions `T_M, T_N, T_K`, input stages `S`, TMEM slots `Q` and staged output width `E`, logical shared bytes are `2 × (T_M + T_N) × T_K × S + 16 × (S + Q) + 2 × T_M × E`. Use `E=0` for direct writeback. The explicit seed routes imply 172,128, 213,088, 229,504 and 204,896 bytes in the order above before compiler padding or extra state. The delivered large-row route implies 196,704 bytes, a reduction of 8,192 payload bytes. Each explicit route allows at most one resident CTA per SM by shared memory alone. Actual shared footprint, liveness, TMEM allocation, and register limits come from the matched compilation.
- **Campaign coverage** — [MEASURED, `prior/B200_CAMPAIGN.json` and card mapping] Submission 107472 timed 25 of 29 and reported RUNTIME_ERROR on wl12, wl14, wl23 and wl27. Submission 107432 timed 25 of 29 and reported RUNTIME_ERROR on wl3, wl16, wl17 and wl21. Seed 106684, source SHA-256 `60b974dd83cc15e8944ab4bedbf6f54d8c88d05e729bd1b21d4d292a23d4e25d`, timed 28 of 29 at reported SOL 0.4687 and failed wl26. The archive records a leader of 1.0, no full-coverage campaign score and no pending trial.
- **Local evidence** — [MEASURED, GB300 job 1795813126] The reduced large-row tail memcheck recorded zero errors. [MEASURED, GB300 job 1795813465] Delivered tree `e6ab419cbe2073ee12cf8161da48a6d2779fc56b` passed the judge on all 29 workloads, at 0.0247 ms group device-window geometric mean. [MEASURED, GB300 preflight job 1795812976 and delivery job 1795814660] The matched wl0 `_small_gemm` captures show a (1,128,1) grid, (128,1,1) block, 131,072 dynamic shared bytes, and zero local spill sectors in each capture. This pair anchors wl0 only. The B200 board reference has timing evidence only.
- **Workload-matched topology capture** — [MEASURED, locked GB300 probe 2026-11-27 21:34:08 UTC, `/tmp/rsi-m0-topology.sBkBuE/capture.log` and `ncu.csv`] PASS for seed and delivery, with 16 cases per tree, one launch per case and zero local load and store sectors. Cases include the route sentinels, exact earlier failure UUIDs and the synthetic stride case. [MEASURED, SM100 compiler and disassembly, `/tmp/rsi-m0-topology.sBkBuE/sm100-expanded.log` and matching artifacts] Each captured launch matched an SM100 compile by UUID, symbol, grid, block size and dynamic shared memory. The SM100 check establishes compile-time resource conformance. Official B200 execution remains unverified for the delivery.

| Case | Grid × threads per CTA | Dynamic shared bytes, seed → delivery | TMEM columns per CTA | Tensor active %, seed → delivery | Barrier stall ratio, seed → delivery |
|---|---|---:|---:|---:|---:|
| wl1 | 512 × 256 | 128 → 128 | 0 | 0 → 0 | 1.93 → 1.78 |
| wl15 | 1,024 × 128 | 32 → 32 | 0 | 0 → 0 | 0.85 → 0.83 |
| wl0 | (1,128,1) × 128 | 131,072 → 131,072 | 0 | 4.95 → 4.79 | 0.59 → 0.58 |
| wl9 | (1,128,1) × 256 | 196,608 → 196,608 | 0 | 7.06 → 7.05 | 1.01 → 1.10 |
| wl2 | 32 × 256 | 172,156 → 172,156 | 64 | 6.63 → 6.53 | 7.23 → 7.26 |
| wl18 | 96 × 256 | 213,092 → 213,092 | 128 | 17.10 → 16.59 | 7.94 → 8.27 |
| wl3 | 128 × 256 | 229,508 → 229,508 | 256 | 38.87 → 39.79 | 7.97 → 7.94 |
| wl26 | 148 × 256 | 204,900 → 196,852 | 512 | 76.98 → 72.34 | 9.33 → 11.15 |
| Stride view of wl2 | (2,32,1) × 128 | 20,480 → 20,480 | 0 | 1.57 → 1.57 | 0.88 → 0.86 |

- **Compiled exchange and scheduling evidence** — [MEASURED, matching SM100 SASS and TTGIR] At wl26 the seed's `STS.128 → UTMASTG.2D` C exchange becomes predicated `STG.E.128` in the delivery, while `UTMALDG.2D → UTCHMMA` input feed and the TMEM footprint persist. The actual dynamic shared reduction is 8,048 bytes after lowering. The split-K prologue commits 2 A/B pairs and waits with 2 younger operand groups allowed in flight. The stride sentinel commits 2 contiguous B slices in its prologue and allows 1 younger B group while consuming the current slice. Each compiler-managed pipeline drains at exit. On the explicit routes the compiled barrier object inventory is 12, 12, 16 and 12 in route order. [ESTIMATE, input stage inventory] The independently scheduled producer can run up to 5, 4, 6 and 4 pairs ahead, respectively. The first MMA needs 1 complete pair. There is no fixed requirement that the producer fill its ring before consumption starts.
- **Segmented register budget** — [MEASURED, SM100 seed SASS liveness] The live GPR peaks sampled at supply, compute and conversion/store instructions are 29/31/8 (wl1), 83/84/78 (wl15), 140/140/16 (wl0), 122/132/24 (wl9), and 91/94/22 (stride sentinel). These counts include live accumulator/partial GPRs where present. [ESTIMATE, conservative non-accumulator outer bounds] Use the corresponding allocated GPR counts of 36, 90, 150, 140 and 96 as whole-segment ceilings while accounting for the semantic live sets above. The explicit routes have a 255-GPR outer bound per thread from the cubin [MEASURED, allocation]. The disassembler rejected their per-instruction liveness report, so the segment budget uses that conservative outer bound [ESTIMATE]. For example the wl26 epilogue reads 32 FP32 words per participating thread per slice [MEASURED, SM100 PTX]. Conversion ends that slice's FP32 live range. The launch reports zero static shared bytes and 1,024 driver bytes on the local GPU [MEASURED, matched NCU]. For residency include rounded registers and shared memory from the resource report. The most constrained shared launch, wl3, uses 230,532 bytes including the measured driver reservation [ESTIMATE, sum of measured bytes], within the opt-in per-CTA ceiling. Shared footprint allows at most one CTA per SM on every explicit route, and at wl26 TMEM independently implies the same limit.
- **Target ceilings** — [MEASURED, hardware profile in `prior/HARDWARE.md`] 48 KiB default and 227 KiB opt-in shared per CTA, 228 KiB shared per SM, 65,536 registers per SM, 255 registers per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs per SM, and 1,024 threads per CTA. TMEM is 512 columns per SM with allocation granularity and concurrent use included. Use the portable cluster ceiling of 8 CTAs, 148 workers as the local B200 scheduling cap, and 180,000,000,000 bytes as the total B200 HBM budget.
