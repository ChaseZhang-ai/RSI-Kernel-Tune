# FP16 GEMM milestone

## 0. Problem statement and target

- Compute the card matrix product in the caller's destination on the current stream. Use the frozen card workloads, integrity checks, and CUPTI device-window timing.
- The card's eager matrix product is the correctness reference. The archived B200 board `T_b` supplies the scoring anchor. The executable `prior/submission.py::run` supplies the matched architecture baseline.
- Target B200 SM100 under `prior/HARDWARE.md`. Use locked GB300 for the local resource and correctness checks and full-coverage official B200 SOL for performance comparisons. Use the task's configured device-window target and the archived board baseline.

target_ms: 0.0197063862
target_window: device

## 1. Problem contract (Math Spec)

- `run(A, B, C)` reads FP16 `A[M,K]` and `B[N,K]` and writes FP16 `C[M,N]`, where `C[m,n] = sum_k A[m,k] * B[n,k]`.
- Honor the supported tensor strides and leave an empty destination untouched. Use the card's eager result, tolerance, and integrity checks to judge equivalence.

## 2. Decision DAG + phase order

| Phase | Order | Gate |
|---|---|---|
| M0 | Recorded correctness KEEP → D0.4 resource-topology qualification → whole-machine smoke | M0-gate |
| M1 | After M0-gate, prioritize D1.1, D1.2, then D1.3 as independent trials | M1-gate |

The recorded KEEP supplies the runnable checkpoint. D0.4 appends its qualification on that tree. File the matched evidence on the separate M0-gate row even if the checkpoint already carries the D0.4 identifier. Freeze the qualified topology when M0 closes, before any M1 decision. Pipeline depth and layout modes within each measured access path are starting settings.

## 3. Decision details

### D0.4 Qualify the runnable M0 resource topology

- **Action** — Record the matched normal-entry signature of the executable baseline and accepted checkpoint. Qualify the work ownership, buffer paths, staging, accumulator residency and release order for every dispatch regime. Use the frozen card workload, dtype, strides, seed, GPU, clocks, software and profiling window on both sides.
- **Purpose** — Establish which work is parallelized across CTAs, what stays resident within a CTA, and where precision and resource lifetimes change. Bind the topology to executable evidence before M1 and keep the board's `T_b` as the scoring anchor.
- **Trigger condition** — The current tree has a full-card correctness KEEP, and the scoring archive has timing without launch or resource measurements. Complete the qualification at M0 before any M1 optimization.
- **Cost** — Added K parallelism grows the producer grid and FP32 workspace in proportion to split count, and increases the merge read and FP32 addition counts. Charge both operand rings, synchronization and exchange storage, registers and TMEM to each owning CTA. Charge concurrent allocations to the SM and the partial planes to the call's HBM budget. Measure with the unchanged card runner and check the B200 limits using the strictest allocation-rounded residency bound.
- **Depends on** — Root on the recorded KEEP checkpoint in §2.

[VERIFY: ncu-direct] [SYNC: none] [GATHER: none] [PHASE: none]

**Ownership and precision.** A split GEMM CTA owns a destination tile over one disjoint K interval and writes its region of an FP32 partial plane. The same-stream merge consumes the completed planes, adds in FP32, and converts once into the caller's destination. The one-launch GEMM route owns the entire K range per tile and converts at the final store. The single-row route keeps the vector reduction within its CTA and converts at the final store. Each route handles its valid output bounds and honors its strides. GEMM threads cooperate on loads and stores, with a CTA-local elected MMA issuer. There is no independently scheduled supply role. The intermediate MMA-to-MMA consumption ledger is empty because the FP32 accumulator is the MMA destination across K slices. The global partial planes are consumed by the merge, which performs no MMA.

**Buffer ownership and release rules** [MEASURED, compiled and launch evidence in the Worked Example].

| Buffer and owner | Write face | Read face and release |
|---|---|---|
| Two operand rings, GEMM CTA | Cooperative asynchronous global-to-shared copies | Both MMA operands read the staged pair via shared descriptors. Reuse follows matching MMA retirement. |
| MMA retirement state, GEMM CTA | CTA initialization and matching hardware retirement arrival | Wait on the matching phase before recycling the stage. Drain pending MMA before reading back the accumulator. |
| Accumulator, GEMM CTA | One FP32 TMEM tile | Stay resident across the reduction and release after final readback. |
| Output layout exchange where present, GEMM CTA | Register-to-shared matrix or vector store | Shared matrix or vector load. Reuse expired operand storage and release at the global store. Split output remains FP32 across the exchange and store. Direct output converts at the final store path. |
| Partial planes, split producer and same-stream merge | Disjoint masked FP32 global stores | Global plane reads in the merge. Release after the FP32 merge and FP16 store. |
| Warp partial exchange, single-row CTA | Shared stores of FP32 warp partials | Shared reads complete the CTA reduction before conversion and destination store. |

**Issue order and segmented live sets** [MEASURED, compiled evidence in the Worked Example].

| Segment | Required order and live values |
|---|---|
| Prime | Post paired operand copies before the first consumer wait. Wait for the first pair, issue its MMA, then fill the remaining stage while that MMA is in flight. Address, predicate and stage state may coexist with the copies. |
| Steady state | Wait for the current pair, issue its MMA into the resident FP32 TMEM tile, then wait for the earlier MMA that owns the stage to be recycled. Address formation and paired copies into that stage can overlap the current MMA. Keep descriptors, ring indices, phases and addresses alongside the accumulator. Each stage supplies one logical consumer slice. |
| Drain and store | Finish operand transfers and the last consumer before storage reuse. On the direct path, end the FP32 fragment lifetime at conversion. On the split path, release the FP32 fragment at the partial-plane store. In the merge, keep a running FP32 sum through the plane visits and end its live range at the output conversion. In the vector path, reduce FP32 warp partials before conversion. |

Use the measured segment peaks in the Worked Example as conservative non-accumulator working-set caps in GPR words per thread. If local traffic appears, shorten obsolete address or operand lifetimes first and then check for FP32 fragments surviving their last use. Residual spills, an over-cap live set, or reuse before the consuming MMA retires falsify the accounted topology. Return the discrepancy to the M0 audit with the matched evidence.

### M0 Gate

- [ ] **Whole-machine smoke prerequisite.** Record a passing normal-entry GPU smoke for synchronized launch completion over the full frozen workload set.
- [ ] [VERIFY: correctness] Require full-card correctness and integrity on the delivered tree, including split-boundary, ragged output and single-row cases. Verify that the split producer-to-merge path writes a destination that responds to changes in the card inputs.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct]. In the matched NCU windows, require the same `kernel_count` and launches per call as the executable baseline. Require the measured increase in producer `grid_size` for the expanded split regimes and grid parity in the other regimes. Require one split producer plus one merge where the workspace exists, and one kernel on the direct paths. Use the exact reference-relative values in the Worked Example. A launch or grid mismatch falsifies the claimed CTA ownership. Re-attribute a mechanism miss before accepting a passing time.
- [ ] [VERIFY: ncu-direct] Verify the per-route block size, grid dimensions, starting SMEM footprint and zero local load/store sectors against the matched signature. Check compiled SM100 metadata for simultaneous CTA fit, including allocation-rounded registers, shared memory and TMEM. Charge live partial planes and harness allocations to the B200 memory cap. Check that the adaptive split plan uses `FK_TARGET_SMS` clamped to the queried SM count, with the queried count used when the override is absent.
- [ ] Record a GPU probe verdict for the measured buffer ownership, stage retirement, and live-set account. Retain compiled lowering as report evidence. Check that the exact delivered source builds for SM100 across the frozen card. Report the full-card device-window geomean relative to the board's `T_b` scoring anchor.

Record **PASS** with the observable and job. **DEFERRED** requires measured reachability under equivalent resources, measured non-response of the local levers with mechanism attribution, and a named planned receiving gate with a falsification test. Close all applicable M0 structural and correctness lines at M0. **N/A** requires evidence of structural inapplicability and removal of the line. **INFEASIBLE** follows §6.

### M1 Operand-ring tuning

Tune operand-ring depth within the qualified topology. Deliver each setting as a separate, correctness-tested native RSI commit from the same qualified M0 source, with its own decision ID and source digest. Use the qualified tile, split, CTA roles, consumer slice and retirement order on each route. Give each correct, B200-safe candidate to the coordinator for full-card official evaluation and continue with the next independent trial while results are pending.

### D1.1 Add one operand stage on the upper split route

- **Action** — Increase the upper split route's compiler `num_stages` by one from its qualified starting value.
- **Purpose** — Increase operand lookahead where a small producer grid limits latency hiding across CTAs.
- **Trigger condition** — The qualified producer dominates the call, with low tensor and warp activity, spare DRAM throughput and no spills. Use the upper split scope and measured symptom in the Worked Example.
- **Cost** — Charge one additional pair of operand slots per CTA and check the resulting live sets. The B200 budget permits one resident CTA per SM [ESTIMATE, Worked Example], with opt-in SMEM. A realized ring with no improvement in matched official route times falsifies the lookahead hypothesis for this setting.
- **Depends on** — ⇐ D0.4, after M0-gate.

### D1.2 Test a deeper operand ring on the upper split route

- **Action** — Increase the upper split route's compiler `num_stages` by two from its qualified starting value.
- **Purpose** — Test whether additional lookahead beyond the first candidate improves operand supply within the same B200 residency tier.
- **Trigger condition** — Use the supply-limited upper split route in the Worked Example when the deeper ring fits the B200 per-CTA budget.
- **Cost** — Charge two additional operand-slot pairs and the compiled live sets. The B200 budget permits one resident CTA per SM [ESTIMATE, Worked Example], with less SMEM headroom than D1.1. Matched official route times at the starting depth and at D1.1 distinguish a useful setting from diminishing returns.
- **Depends on** — ⇐ D0.4, after M0-gate.

### D1.3 Reduce operand-ring depth on the large direct route

- **Action** — Decrease the large direct route's compiler `num_stages` by one from its qualified starting value.
- **Purpose** — Trade some intra-CTA lookahead for a second resident CTA per B200 SM to hide operand latency across CTAs.
- **Trigger condition** — The qualified direct grid has multiple waves and the starting ring limits residency to one CTA per SM [ESTIMATE, Worked Example]. Test whether the smaller ring admits two within the B200 resource envelope.
- **Cost** — Lose one pair of operand slots per CTA. Require the compiled SM100 allocations to admit two CTAs under the strictest rounded SMEM, register, TMEM, thread, warp and CTA limit [ESTIMATE, Worked Example]. Failure to fit two falsifies the capacity hypothesis. If two fit, unchanged or slower matched official route times falsify the expected payoff.
- **Depends on** — ⇐ D0.4, after M0-gate.

### M1 Gate

- [ ] [VERIFY: correctness] Record a full-card correctness and integrity PASS on locked GB300 for each candidate commit, including the prior runtime-error cases in the Worked Example. Cross-compile that exact exported source for SM100 across the card and verify the B200 resource bounds in §5.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct]. Match the reference's scoped NCU windows from M0. Confirm the expected per-candidate main-kernel `smem_dynamic` change against the executable reference using the Worked Example. Require matching block size, grid and launches per call on the adjusted routes and zero local load/store sectors. Record a probe verdict for the realized operand-slot count and safe retirement order using the compiled lowering. For the direct route, verify the two-CTA capacity with the allocation-rounded SM100 resource ledger. Re-attribute a mechanism miss before accepting a performance gain. Use tensor and warp activity for local diagnosis.
- [ ] **Performance** — Report the full-card CUPTI device-window geomean relative to the archived B200 `T_b`. Use official B200 results to compare the changed route's workload times against the qualified M0 source when graded, and rank full-coverage candidates by official SOL against the confirmed seed and public leader in the Worked Example. Promote a candidate over the confirmed seed only with a higher full-coverage official SOL. Keep the seed available while the coordinator evaluates the independent candidates.

Record **PASS** with the observable and job. Rule **DEFERRED** only with measured reachability, measured local non-response with attribution, and a named later gate with a falsification test. Rule **N/A** for structural inapplicability and remove the line. Apply **INFEASIBLE** per §6.

## 4. Known dead ends

See the official grader rows in the Worked Example for prior coverage failures.

## 5. Global correctness / performance gate

- Run the frozen official checks with the card's existing tolerances, integrity checks and device timing window for every workload. Scoped readings support mechanism attribution. Official performance comparisons require full coverage.
- Evaluate each delivered specialization against the B200 envelope, including concurrent residency and total HBM. Check the exact SM100 export and record official SOL by source digest.

## 6. Rules

- Preserve the card and its correctness and timing protocol. Read the card, licensed in-tree priors, and certified hardware KB. Run the shipped executable reference as delivered. Reuse code only under its license and reject copied protected implementations or implementation bodies in the milestone.
- Choose delivery granularity within the DAG and file gates separately from decision delivery. A notes-only gate record can reuse the exact tree's last KEEP reading. Build steps require compilation and a local probe. Measure each post-green commit and record its source. Revert clear regressions beyond noise under the policy. For a bundled commit, join the decision IDs with `+` and record the shared budgets and knobs. Mount high-risk mechanisms individually with smoke coverage. If a bundle fails whole-machine checks twice in succession, apply the policy's failure-triggered unbundling rule and clear all placeholders before the gate.
- Label observations with [MEASURED] and source, and predictions or derived limits with [ESTIMATE] and basis.
- INFEASIBLE requires a metric-by-metric reference comparison and reachability counter-proof. Send the final ruling through meta as `cause_class: INFEASIBLE`.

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

**Card and timing** [MEASURED, `eval/leaderboard/problem.json`, `arch_baseline.json`, `prior/B200_CAMPAIGN.json`, job 1795813886 and `student/status.jsonl`]. The frozen set has 43 workloads with `N=4096` and `K=14336`. The official board `T_b` device-span geomean is 0.0468682877 ms. The recorded GB300 checkpoint geomean is 0.0689 ms with all 43 workloads passing. The configured target, recorded in `student/governor_ledger.jsonl`, is 0.0197063862 ms in the device window. The campaign lists B200 public SOL 1.0 and best full-coverage seed SOL 0.30316 from submission 107453. Submission 107525 returned RUNTIME_ERROR without further detail on wl5, wl21 and wl29, timing 40 of 43. The current checkpoint passed those cases in job 1795813886. An official B200 comparison still requires a graded result for this checkpoint.

**Executable identity.** The baseline is the shipped `prior/submission.py`, SHA-256 `4b96bdc29ebae9bc815dd88b45df1850e53c9c0c2ffd89968f6e7d044c098956`, which matches submission 107453. The checkpoint is commit `481a2eae64cb5ba48e789c86a9ca35e335fb6028`, kernel SHA-256 `ecf79c37e4c63b55923cf133463740e953d6cb2975ce865d0e66b3fee02f79f2`.

**Matched normal-entry profiles** [MEASURED, `/tmp/rsi-d04-topology.xI4CTc/{reference,checkpoint}-wl*.log`]. Each pair used locked GB300 GPU 0 with SM 1500 MHz and memory 3996 MHz, PyTorch 2.10.0+cu130, Triton 3.6.0, the same seeded FP16 card inputs, and eight calls per side. To repeat, put each exact source in a separate snapshot as `kernel.py`. Use the unchanged `gpu_entry.sh ncu` and the same `FK_LB_WORKLOAD_SCOPE` on both. Count launch IDs per kernel over the eight-call window and compare their grids and resources.

| Workload | M | Main grid, reference → checkpoint | Merge grid on both | Launches per call on both | Main dynamic SMEM on both (B) |
|---|---:|---|---:|---:|---:|
| wl34 | 1 | 2048 → 2048 | — | 1 | 32 |
| wl32 | 4 | 64 × 2 → 64 × 8 | 64 | 2 | 61,456 |
| wl28 | 32 | 64 × 2 → 64 × 8 | 512 | 2 | 73,744 |
| wl36 | 35 | 64 × 2 → 64 × 4 | 560 | 2 | 98,320 |
| wl24 | 64 | 64 × 2 → 64 × 4 | 1024 | 2 | 98,320 |
| wl16 | 128 | 64 × 2 → 64 × 2 | 2048 | 2 | 98,320 |
| wl0 | 256 | 64 × 2 → 64 × 2 | 4096 | 2 | 122,896 |
| wl39 | 2053 | 544 → 544 | — | 1 | 131,088 |

All profiled launches used 128 threads, zero static SMEM, and zero local load and store sectors. The merge grid and its zero dynamic SMEM agree across each split pair [MEASURED, same profiles]. At wl28 the main kernel's median active time changed from 35.040 µs to 28.496 µs while the merge changed from 4.640 µs to 4.976 µs [MEASURED, same NCU window]. Use those active times for local attribution. The board's CUPTI span and full-card official SOL govern the performance comparison.

**Compiled topology and resources** [MEASURED, `/tmp/rsi-d04-topology.xI4CTc/compiled.jsonl` and paired Triton IR, PTX and cubin artifacts]. Both sources compiled offline for SM100 and SM103 for all 43 card workloads, preserving the normal-entry launch specialization, strides and alignment class. The values below apply to the exact profiled starting configuration. Each row uses four warps. The merge also uses four warps, covers 256 destination elements per CTA and allocates zero SMEM and TMEM.

| Card route | GEMM tile `TM × TN × TK` or vector work | Reference → checkpoint K splits | M-group | Compiler stages / operand slots | Dynamic SMEM (B) | TMEM columns |
|---|---:|---:|---:|---:|---:|---:|
| M=1 | 2 columns × 2048 K elements | 1 → 1 | — | 1 / — | 32 | 0 |
| M=2–16 | 16 × 64 × 128 | 2 → 8 | 1 | 3 / 3 | 61,456 | 32 |
| M=17–32 | 32 × 64 × 128 | 2 → 8 | 1 | 3 / 3 | 73,744 | 32 |
| M=33–64 | 64 × 64 × 128 | 2 → 4 | 1 | 3 / 3 | 98,320 | 64 |
| M=65–128 | 128 × 64 × 64 | 2 → 2 | 1 | 4 / 4 | 98,320 | 128 |
| M=129–256 | 256 × 64 × 64 | 2 → 2 | 1 | 3 / 3 | 122,896 | 256 |
| M>256 | 128 × 128 × 64 | 1 → 1 | 8 | 4 / 4 | 131,088 | 128 |

GEMM starts from the logical output-tile count times the dispatched split count. The checkpoint caps additional splits above two using a grid budget of four CTAs per effective SM, with the local override set to 148 [MEASURED, launch settings in the checkpoint and runner environment]. Each GEMM SMEM allocation includes both staged FP16 operand rings and 16 B of shared retirement state. The output layout exchange takes place after those lifetimes end. In increasing M order, the B200 resource ledger permits at most 7, 3, 3, 2, 2, 1 and 1 resident main CTAs per SM at the measured allocations [ESTIMATE, B200 ceilings in `prior/HARDWARE.md`, compiled registers rounded per warp, SMEM and TMEM allocation and concurrent residency]. Use opt-in SMEM where the launch exceeds the default limit. The largest checkpoint partial workspace in this card is 8 MiB [ESTIMATE, split count × M × N × FP32 bytes]. The largest K split expansion multiplies partial-plane traffic and workspace by four for those routes, while the absolute maximum workspace occurs on the upper split route [ESTIMATE, same calculation].

**Access atoms and live-set bounds** [MEASURED, `/tmp/rsi-d04-topology.xI4CTc/sass_summary.txt` and matching IR and disassembly]. The GEMM paths use `LDGSTS` on the write face of both operand rings and shared descriptors at the MMA read face. Both sources have the same exchange atom pairs by route. Split GEMM uses `STSM` → `LDS.128` for the FP32 output exchange. Direct GEMM uses `STS.128` → `LDSM` on its converted FP16 outputs. The single-row warp exchange uses scalar `STS` → `LDS`. The merge reads the FP32 planes from global memory and writes FP16 to global memory.

| GEMM route by M | Setup | First supply through steady-state MMA | TMEM readback and local exchange | Global store and exit |
|---|---:|---:|---:|---:|
| 2–16 | 32 | 38 | 19 | 23 |
| 17–32 | 35 | 38 | 28 | 25 |
| 33–64 | 63 | 64 | 54 | 50 |
| 65–128 | 67 | 62 | 88 | 86 |
| 129–256 | 105 | 109 | 185 | 171 |
| Above 256 | 82 | 78 | 134 | 76 |

The table gives peak live GPR words per thread across both architectures and all card specializations per route. The segment cuts are the first asynchronous operand copy, first TMEM load, and first global store. The maximum includes readback fragments and thus also bounds the non-accumulator GPR subset [ESTIMATE, measured liveness upper bound]. The vector route peaks at 64 words before its first warp-partial store and 9 afterwards. The checkpoint merge peaks before the first global store at 9, 13 and 21 words at two, four and eight splits, respectively, with a peak of 4 thereafter [MEASURED, same disassembly]. These live-set readings do not pin the compiler's allocated register count.

On the three-slot ring, two operand pairs are posted before the first consumer wait. On the four-slot ring, three are posted. In each case, the first pair's wait precedes MMA issue and the remaining stage is filled after issue. Steady-state MMA signals alternate retirement state. The older phase wait precedes refilling its slot, and the terminal retirement and copy drain precede TMEM readback and release of the operand storage [MEASURED, matching Triton IR].

**D0.4 probe evidence** [MEASURED, `/tmp/rsi-d04-topology.xI4CTc/checkpoint-smoke.log` and `/tmp/rsi-d04-topology.xI4CTc/paired-checks.txt`]. The checkpoint's locked GB300 smoke completed a synchronized normal-entry call for each of the 43 workloads. The evidence check verified both source hashes, all 16 scoped NCU profiles, the compiled resource account and the pair-ready → issue → earlier retirement → refill ordering. Both checks returned `PROBE PASS max_diff=n/a`. Job 1795813886 supplies the separate numerical correctness and integrity verdict for the same checkpoint.

**M1 scope** [MEASURED, frozen card and iteration 0 profile]. The two-split route at M=129–256 covers 16 of 43 workloads. At wl0 (M=256), the producer accounts for 91.28% of profiled kernel time, with 36.86% tensor activity, 5.01% warp activity, 23.48% DRAM throughput, and zero spills and bank conflicts. Its grid can fill at most 128 of the 148 B200 SMs in one wave [ESTIMATE, measured grid and B200 SM count]. The direct route at M>256 covers four workloads, with 544 CTAs on wl39 (M=2053) [MEASURED, matched profiles]. Explicitly check wl5 (M=216), wl21 (M=88) and wl29 (M=24) in every full-card result. The checkpoint passed all three locally and its exact digest has no recorded official B200 result [MEASURED, job 1795813886 and campaign archive].

**M1 depth and residency account.** Starting depths and bytes are [MEASURED, matched executable-reference and checkpoint rows above]. Candidates and deltas are [ESTIMATE, FP16 operand bytes per slice plus measured 16 B retirement state]. Check the realized allocation before benchmarking.

| Decision | NCU scope | Compiler stages / operand slots, reference → candidate | Dynamic SMEM, reference → candidate (B) | Expected B200 CTA capacity per SM |
|---|---|---|---|---|
| D1.1 | wl0 | 3 / 3 → 4 / 4 | 122,896 → 163,856 (+40,960) | 1 → 1 |
| D1.2 | wl0 | 3 / 3 → 5 / 5 | 122,896 → 204,816 (+81,920) | 1 → 1 |
| D1.3 | wl39 | 4 / 4 → 3 / 3 | 131,088 → 98,320 (−32,768) | 1 → 2 if compiled resources allow |

The upper split stage is `2 × (256 + 64) × 64 = 40,960 B` and the direct stage is `2 × (128 + 128) × 64 = 32,768 B` [ESTIMATE, bytes per FP16 element times the qualified operand tile elements]. All candidates fit the 227 KiB opt-in per-CTA cap at these allocations. Two D1.3 CTAs would consume 196,640 B of the 228 KiB SMEM budget and 256 of 512 TMEM columns at the qualified per-CTA allocation [ESTIMATE, B200 limits and measured starting TMEM]. Use the actual compiled register, SMEM and TMEM allocations to rule on simultaneous residency.
