# Operator 007 milestone

## 0. Problem statement and target

Deliver destination-passing FP16 GEMM for the 43 frozen RSI operator 007 workloads. Development and target hardware are Nebius B200 (SM100). The native image uses stock Triton 3.5.0. The official runtime uses fbtriton. Paired forge diagnostics are queued and their disposition is pending.

target_ms: 0.0060404858
target_window: device

[MEASURED] Public B200 rank-one submission 67783 reports 0.012207 ms and 0.624955 SOL. SOL 1.0 is the theoretical bound. Use the frozen evaluator for equivalence and the official full-card report for leader comparison.

## 1. Problem contract (Math Spec)

Given FP16 inputs A of shape M × K and B of shape N × K, write the FP16 result into the supplied M × N destination C. Each entry is the dot product of the corresponding rows of A and B over all K. Preserve the frozen layout and call contract `run(A, B, C)`. Retain FP32 accumulation on the seed GEMM paths and cover every logical output entry, including tails.

## 2. Decision DAG + phase order

| Phase | Order | Exit |
|---|---|---|
| M0 | D0.1 → M0-gate | A certified full-card native starting point and a recorded official disposition |
| M1 | D1.1 → D1.2 → D1.3 → M1-gate | Isolate large-path resource and grid effects, then validate the selected incumbent |
| M2 | D2.1 → M2-gate | Follow measured full-card headroom into smaller workloads when they dominate |

The preserved seed is the architecture control for D0.1. Use an independent library DPS control to separate harness failures from candidate failures. The first certified native tree is the timing incumbent for M1. Collect matched native counters before using a mechanism threshold. Public aggregate results supply the target and do not identify shape-level headroom.

## 3. Decision details

### M0

#### D0.1 — Resolve the paired disposition and certify coverage

**Action:** Establish a full-card baseline from the unchanged seed wherever it is runnable and repair only the exact portability failure established by paired evidence.
**Purpose:** Distinguish compiler, execution, output and measurement failures before changing dispatch or performance settings.
**Trigger condition:** Enter with the preserved seed and the queued paired forge diagnostic. Apply the disposition below after checking its runtime and artifact identity.
**Cost:** Fresh-process replays and full-card validation consume queue time. A proven route-local library fallback changes the implementation family and can cost latency.
**Depends on:** —

Record job IDs, seed hash, device and compiler identities, workload UUID, path, exact error and first failing stage for each arm. Use the unchanged seed and a library FP16 matmul into the supplied C. Repeat the archived failing cases and an adjacent passing case twice in fresh processes on each runtime. Use watchdog-bounded runs and capture setup or compilation, synchronized launch, frozen correctness with a prefilled destination, and cold-L2 CUPTI in that order.

| Paired disposition | D0.1 response and check |
|---|---|
| Seed runs through timing | Keep the seed unchanged. Run the whole frozen card to establish coverage. |
| Reproducible seed-only compile failure | Identify the exact unsupported descriptor, TMEM or other lowering operation from the first error. Compare the smallest compatible repair against the unchanged seed. Verify the repaired operation lowers and launches on stock 3.5.0 and replay it on fbtriton. |
| Reproducible seed-only launch, synchronization or write failure | Localize the exact route and failure stage. Test stage reuse only if the failure implicates asynchronous handoff. Compare the original stage count with one stage at fixed tile, worker grid and store path. Require synchronized completion and complete writes on the affected cases and their passing neighbor. A repeated failure in both arms deprioritizes stage reuse. |
| Both arms pass correctness and fail at the same timing stage | Route the shared timing failure to forge with the paired logs. Recheck the unchanged seed after runner recovery. |
| Candidate-only timing failure or inconclusive replay | Reproduce the first failure with synchronized execution followed by CUPTI. Hold tuning until the exact path or harness issue is isolated. |

A route-local library fallback is eligible only after repeatable candidate failure on the exact route and a library control with 43/43 frozen correctness and complete CUPTI coverage, including official confirmation. Recheck the exact failing UUIDs, passing neighbor and full card after any repair or fallback. A native pass with an official-only failure certifies the native result once its full card passes. Keep the official disposition open and pursue the exact fbtriton or runner failure before official acceptance.

[VERIFY: correctness] The provided destination has complete writes and the frozen evaluator passes every workload.
[SYNC: mbarrier-pipeline] Preserve the seed's staged producer-to-consumer handoff on retained persistent paths. Verify each consumer waits for the operand tile it uses and each slot is recycled after its last use.
[GATHER: none] Dense affine inputs.
[PHASE: none] No staggered same-role consumer phase is required.
Intermediate consumption-path ledger: none. No MMA result feeds another MMA as a new operand. Retain the seed's operand staging, FP32 TMEM accumulation and destination store on unaffected paths. Record native launch structure and binary resources for the certified tree. Stage depth and slot count are tunable under D1.1.

#### M0-gate

- Require a passing whole-machine smoke certificate on the exact candidate tree. Every dispatched kernel must lower at its real shape and complete a watchdog-bounded synchronized launch.
- [VERIFY: correctness] Require 43/43 frozen passes and verify complete destination writes, including the diagnosed route and tails.
- Mechanism-verification line. [VERIFY: correctness] The previously failing case completes the attributable stage in both fresh native repeats after a repair. For an unchanged runnable seed, repeat the diagnostic cases through complete writes and native timing with the seed hash intact.
- [VERIFY: ncu-direct] Compare launch count, block size, grid and shared memory with the runnable seed at the same workloads. Require the same footprint on unaffected routes and account for every deviation on the diagnosed route.
- [VERIFY: ncu-direct] For retained mbarrier paths, measure `stall_barrier` at matched shapes against the runnable native seed route and investigate a reading above 1.25× its measured value before closure. Use a comparable passing seed route for an affected route if available. If the seed cannot provide a valid counter comparison, record the limitation and verify the handoff via synchronized slot-reuse and complete-write probes on the GPU. Record the certified tree's counters as the M1 baseline where available. Treat barrier share as an attribution signal.
- Require valid native cold-L2 CUPTI timings on all 43 workloads. Record the separate fbtriton disposition. Official acceptance requires all 43 correct and timed on fbtriton. There is no absolute speed threshold for M0.

### M1

#### D1.1 — Screen stage depth and accumulator slots together

**Action:** Compare the incumbent large path with a two-stage, one-slot configuration at the same worker grid.
**Purpose:** Measure the effect of reducing operand staging and accumulator residency before changing register allocation or grid width.
**Trigger condition:** M0-gate has passed and the native baseline identifies a runnable large route with the seed's staged handoff.
**Cost:** Shorter lookahead and less accumulator overlap can raise waits. Keep the tile, warp count, output path, register cap status and grid fixed.
**Depends on:** ⇐ D0.1

[SYNC: mbarrier-pipeline] Keep the consumer granularity fixed and smoke the shortened pipeline through repeated slot reuse and tail stores. Measure native shared memory, TMEM, registers, spills and CUPTI. Compare the paired change as one resource experiment. Keep a correct lean arm available as a control for D1.2 and D1.3 even if the one-worker timing alone loses.

#### D1.2 — Isolate the register cap

**Action:** Compare uncapped and 128-register-cap builds of the lean arm at the same worker grid.
**Purpose:** Test whether register allocation is the remaining limit on two-CTA residency.
**Trigger condition:** The lean arm passes synchronized correctness and native metadata shows register pressure can still restrict residency.
**Cost:** A cap may introduce spills or reduce scheduling freedom. Hold the lean resource settings, warp count and worker grid fixed.
**Depends on:** ⇐ D1.1

[SYNC: mbarrier-pipeline] Preserve the handoff while changing the cap. Inspect native compiled registers, stack and local bytes, check dynamic spill traffic and record the legal residency ceiling and matched CUPTI deltas. Drop a cap that fails to lower, breaks correctness or causes a material spill penalty.

#### D1.3 — Isolate worker grid width

**Action:** Compare one versus up to two workers per SM at fixed binary resources and fixed cap status.
**Purpose:** Test whether extra workers are scheduled concurrently and improve the large path.
**Trigger condition:** D1.2 has recorded cap eligibility and enough tiles exist for worker counts to differ.
**Cost:** A wider grid can increase cache or bandwidth contention and change tail balance.
**Depends on:** ⇐ D1.1, ⇐ D1.2

[SYNC: mbarrier-pipeline] Keep the internal handoff fixed. Compare the two grids separately for each eligible cap status. Bound the grid by the tile count and queried SM count. Record actual launched workers, measured CTA residency, spill traffic and matched CUPTI. Include the tile-limited control in the worked example. Keep a grid increase only where the measured result supports it.

#### M1-gate

- Mechanism-verification line. Confirm lower shared memory and TMEM for D1.1, an actual register decrease and viable residency ceiling for a retained D1.2 cap, and higher observed concurrent CTA residency on worker-rich shapes for a retained D1.3 widening. Compare against the fixed-factor control for each decision. Re-attribute any timing gain without the intended mechanism before closure.
- Repeat matched native cold-L2 CUPTI against the M0 incumbent. Record the median and spread for each arm. Require a repeatable gain beyond observed run-to-run variation for promotion and check the full-card effect with the frozen aggregator. Keep M0 if the screen yields no qualified improvement.
- Require 43/43 frozen correctness and 43/43 native timings on the selected tree. Confirm any promoted result on fbtriton before claiming official performance. Record the valid per-workload deltas for D2.1.

### M2

#### D2.1 — Follow the remaining full-card headroom

**Action:** Run one bounded, shape-local A/B for the measured bottleneck in the smaller workload cohort.
**Purpose:** Direct the near-leader effort to the workloads with the greatest remaining effect on the full card.
**Trigger condition:** M1-gate has closed and repeatable per-workload measurements show the smaller cohort dominates the remaining improvable contribution.
**Cost:** A new route or launch setting can penalize adjacent shapes and tails. Additional launches or partial-result traffic can erase an isolated kernel gain.
**Depends on:** ⇐ D1.3

Use complete native CUPTI measurements to rank candidate cohort gains by their contribution to the frozen aggregate. Compare sums of per-workload log speedups for the geometric mean. Use measured per-workload headroom when available and use repeatable local A/B deltas otherwise. A leader aggregate alone cannot establish a per-workload gap. If measurement shows launch or underfill cost, isolate launch or work distribution. If it shows excess traffic, isolate the access or reuse change. Keep the large route fixed. Check the affected cohort, neighboring dispatch boundaries and tail writes. Mark D2.1 N/A if the entry evidence does not support the pivot.

#### M2-gate

- Mechanism-verification line. Require the chosen indicator to move in the predicted direction against the M1 incumbent. For a launch or work-distribution change, verify kernel count or grid and measured utilization. For a traffic change, verify a reduction in the measured bytes targeted by the change.
- Require 43/43 frozen correctness and 43/43 native timings. Promote only a repeatable full-card gain. Compare the officially confirmed full-card latency and SOL with submission 67783 and resolve every deferred line.

## 4. Known dead ends

| Evidence | Symptom | Retry condition |
|---|---|---|
| [MEASURED] Archived submissions 107418 and 107948 | The same UUID failed across different candidate implementations. 107418 timed 42/43 and 107948 timed 40/43. The archive leaves the stage and cause unresolved. | Require D0.1's paired first-failure evidence before trying another shape-specific implementation. |
| Static Triton 3.6.0 compile screen | The two-warp large specialization was rejected. | Reopen only with a specific native compiler hypothesis and a separate decision. |

## 5. Global correctness / performance gate

- Require 43/43 correct with the frozen evaluator. Each workload must have at least 99% of values within tolerance with atol = 0.01 and rtol = 0.01. Verify complete writes into C.
- Correctness comes first. Count a card for performance only with 43 valid native cold-L2 CUPTI timings. Hold the evaluator, workload set, timing protocol and runtime fixed across native A/B arms. Track coverage and first failure stage on partial runs. Stand-in timings, partial SOL and synthetic scores are ineligible.
- Record launch size, registers, shared memory, TMEM, spill traffic and achieved residency where relevant. A static CTA ceiling is a hypothesis about residency. Confirm residency with a native device measurement. Investigate timing changes within repeat variation and keep the incumbent when the comparison remains unresolved.
- Report official fbtriton measurements independently. Use official full-card results for the public target comparison.

## 6. Rules

- Drive each attempt with the exact decision ID in §3 and real measurement feedback. Record the commit, changed factor, runtime, job, UUIDs, results and the next decision they support. File `M0-gate`, `M1-gate` and `M2-gate` as separate ledger rows with whole-card readings from their exact trees.
- Before first green, use GPU layout and launch smoke and record build checkpoints as NEUTRAL. Mount each new high-risk mechanism separately and smoke it before the next. After two identical whole-machine bundle failures, unbundle and use a conservative form only in response to those failures. Record any temporary form with `[PLACEHOLDER: D<x>.<y> → real form]` and its restoration with `[RESTORED: D<x>.<y>]`. Clear placeholders before gate acceptance. After green, a correctness break is a hard REVERT.
- Record gate lines as PASS, DEFERRED, INFEASIBLE or N/A. DEFERRED needs a measured same-envelope reference that meets the line, measured local levers that fail to move it with an explanation, and a named receiving milestone. Use N/A for structural inapplicability. Argue INFEASIBLE with the binding constraint and measured failed alternatives. The final structural gate must resolve every deferral or record INFEASIBLE for meta diagnosis.
- Label measured facts with their source and job when available. Derive any estimate explicitly. CPU checks and cross-compiles can diagnose issues. GPU and CUPTI gate evidence must come from actual runs.
- Implement from the contract and decisions. Keep reference bodies, teacher-only source and copied online code out of submissions, this milestone, the KB and probes. Describe public mechanisms in your own words. Certify hardware-interface examples with an operator-agnostic GPU probe under the KB rules on G3.

## Worked Example

- D0.1 seed SHA-256 is `da0ac8c54d05b693fe86d37cf2f4ef2e09d1e08b76aadc5b81f5c4589fce8eda`. Replay M=32 first (`5230e6ed-48b8-4765-bc9f-a7cdaabed615`), the lone archived failure in 107418. Then replay M=24 (`73212638-6584-476b-848d-2cb8ce0b829c`), M=72 (`ef996a93-b3b6-4702-aae2-f28fdbcfdd48`) and adjacent passing M=40. M=24 and M=32 share the swapped dispatch. Only M=24 has an M tail in that comparison. The stage-reuse diagnostic, if triggered, compares three stages with one at fixed tile, workers and store path.
- D1.1 through D1.3 screen M=2379 and 8192 first, with M=2053 as a further worker-rich check. Include M=972 as the tile-limited control. On a 148-SM device compare limits of 148 and 296. The expected realized counts are 148/296 at 2379 and 8192, 148/272 at 2053 and 128/128 at 972.
- [MEASURED] The Triton 3.6.0 SM100 compile screen reports seed versus lean footprints of 205,924 versus 107,580 bytes of total shared memory and 512 versus 256 TMEM columns. The uncapped lean build reported 255 registers per thread at 256 threads and a one-CTA ceiling. The capped lean build reported 128 registers per thread, a two-CTA ceiling and zero static stack and local bytes. Treat these as static preflight evidence. Recheck all resources, spills and actual residency on stock 3.5.0.
- [MEASURED] Public submission 112050 is a correct 0.533859 SOL at 0.015107 ms. Use it as context for the public gap. The D2.1 pivot requires this run's measured per-workload evidence.
