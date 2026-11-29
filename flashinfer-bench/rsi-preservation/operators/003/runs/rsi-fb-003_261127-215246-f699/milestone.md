# rsi-fb-003 milestone

## 0. Problem statement and target

- **Operator** — Fused add and RMSNorm with BF16 inputs and one BF16 output. The frozen benchmark group is in the Worked Example.
- **Correctness reference** — The eager FP32 definition in `eval/leaderboard/problem.json`. The card judges it through `eval/bench.py` and profiles the candidate through `eval/ncu_run.py`.
- **Timing reference** — [MEASURED, `arch_baseline.json`] The official B200 scoring baseline \(T_b\) is 0.0120323965 ms geometric mean over the frozen group. Use the card's single-call cold-L2 CUPTI device span with its locked clocks and intact integrity checks.
- **Official B200 objective** — [MEASURED, `prior/B200_CAMPAIGN.json`] Improve the full-coverage seed SOL of 0.678822 toward the public leader at 0.863498. Judge candidate speed using official B200 results.
- **Hardware** — [MEASURED, campaign hardware profile] B200 SM100 is the target with 148 SMs. Use local GB300 SM103 for compilation, probes, and correctness. The target resource ceilings are in `prior/HARDWARE.md`. Derive the architecture at runtime and use the B200 scheduling limit for any SM-scaled resource through the clamped `FK_TARGET_SMS` override.
- **Device target basis** — [ESTIMATE, card SOL floors] The governor's stop threshold is the geometric mean of the card's per-workload SOL floors in the same device window as \(T_b\).

target_ms: 0.0022762462
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype and layout |
|---|---|---|
| `hidden_states`, `residual` | \(B \times H\) | BF16, contiguous row-major |
| `weight` | \(H\) | BF16, contiguous |
| `output` | \(B \times H\) | BF16, contiguous row-major, supplied by the caller |

- **Definition** — For row \(b\) and feature \(h\), let \(x_{bh}=\mathrm{FP32}(hidden\_states_{bh})+\mathrm{FP32}(residual_{bh})\) and \(m_b=H^{-1}\sum_h x_{bh}^2\). The output is \(\mathrm{BF16}((x_{bh}/\sqrt{m_b+\epsilon})\,\mathrm{FP32}(weight_h))\). The card fixes \(\epsilon\) in the Worked Example.
- **Interface** — `run(hidden_states, residual, weight, output)` writes the destination on the caller's current CUDA stream and treats the inputs as read-only.

## 2. Decision DAG + phase order

| Phase | Decisions in dependency order | Delivery and close |
|---|---|---|
| M0 — Seed-backed runnable architecture | D0.1 → D0.2 | Verify the seed launch on the previously failing workload, deliver the native fold as a separate candidate commit, apply and verify its schedule and live-set contract, then file `M0-gate` for the assessed candidate. |

- **Architecture comparison** — [MEASURED, B200 submission 106583] The checked-in `kernel.py` already matches the best full-coverage seed. Use it as the paired control. The board baseline supplies timing, and the archived native SASS in the diagnosis supplies the seed exchange observation.

## 3. Decision details

### D0.1 Lane-distributed CTA fold on the official seed

- **Action** — Build on the digest-verified native seed and distribute the final FP32 fold of shared warp partials across lanes in each output-producing warp of the aligned striped path.
- **Purpose** — [ESTIMATE] Shorten the shared-read and FP32 dependency chain before normalization by replacing the per-thread fold of all warp partials with a warp fold of lane-distributed reads.
- **Trigger condition** — [MEASURED, B200 submission 106685] The Worked Example identifies the official runtime failure and its seed launch fingerprint. Synchronously launch that workload on the digest-verified seed first and record the compiled entry point, block, grid, cluster and scratch. After the seed smoke passes, make the fold the sole change in the first native candidate commit. Apply it to the aligned striped regime in the Worked Example, guided by the archived post-barrier shared-read footprint. Preserve the seed dispatch elsewhere.
- **Cost** — [ESTIMATE] A warp exchange adds shuffle work and can change register pressure. Retain the seed CTA barrier count, partial-buffer capacity, output stripe and cluster geometry, and FP32 precision. Check SM100 compiled resources against the B200 limits and the paired seed residency, including allocation rounding and concurrent CTAs. The hypothesis fails on an extra CTA barrier, spills, reduced effective residency, a correctness failure, or a full-coverage official SOL result that fails to improve on the seed.
- **Depends on** — None. The initial source is the checked-in official seed.

- **Topology contract** — [SYNC: none] Peer warps publish partials once at a CTA-wide reduction rendezvous. [GATHER: none] Inputs use affine addressing. [PHASE: none] The path uses a single reduction phase before the epilogue.
- **Intermediate consumption-path ledger** — The shared buffer holds one FP32 partial per warp from publication through the final CTA fold. Each writer publishes a scalar partial. Candidate readers take lane-distributed scalar partials after the existing rendezvous. The fused row values stay live through normalization. The scalar fold feeds the normalization and output store within the same kernel.
- **Verification** — [VERIFY: ncu-direct] Compare launch footprint to the seed using the Worked Example. Use the paired SM100 compile probe below for the fold-specific check.

### D0.2 Issue order and live-set contract for the D0.1 fold

- **Action** — Complete the aligned striped fold in M0 with the SM100 issue-order and live-set contract below.
- **Purpose** — [ESTIMATE] Hide part of the weight-fetch latency under reduction work and keep transient registers within the measured envelope from partial publication through writeback.
- **Trigger condition** — Apply to the D0.1 output-producing path. [MEASURED, SM100 compile in the Worked Example] The weight fetch issues during the warp reduction and its first consumer is in the epilogue. [ESTIMATE] Evaluate a separate schedule candidate that shortens the overlap of widened weight fragments by consuming them as they are produced, while retaining the early packed-weight fetch and the vector output store.
- **Cost** — [ESTIMATE] Early weight issue keeps packed weights live across the rendezvous and the fold. If over budget, release redundant source copies at conversion, then rematerialize cheap address offsets closer to use. If the segment still exceeds its cap or the candidate spills, leave the mechanism line open and report the failing segment for the gate ruling. Check compiled resources with SM100 allocation rounding under the existing B200 residency and spill checks. Use full-coverage official B200 SOL to judge speed.
- **Depends on** — ⇐ D0.1.

| Segment | Issue-order contract [MEASURED, SM100 compile in the Worked Example] | Values allowed to coexist |
|---|---|---|
| Publish | Issue the owner-predicated packed weight read during the warp reduction tail. Finish the warp reduction and publish each warp's FP32 partial before the CTA rendezvous. Prepare the lane read address ahead of the rendezvous. | Fused FP32 values for output, packed weights on output owners, warp fold and peer values, partial-buffer address and ownership state, and row and stripe address state. |
| Exchange | After the rendezvous for the current CTA's row, issue the lane-distributed scalar partial reads and complete the FP32 warp fold. Lanes without a partial supply zero. | Fused FP32 values, packed weights, lane read state until the read, fold and peer values, mean-scale constant, and output address state. |
| Normalize | Consume the completed fold in mean-plus-epsilon and reciprocal square root. Resolve output ownership before issuing weighted output arithmetic. | Fused FP32 values, packed weights, the row statistic transitioning to inverse RMS, and output ownership and address state. |
| Weight and scale | Unpack weights and rescale fused values in the epilogue. A fragment's FP32 scaling and weighting precede its BF16 pack. Start output address generation during the late weighted arithmetic. | Inverse RMS through its final rescale, remaining fused values and weights, widened weight fragments, weighted FP32 results, and output address state. |
| Pack and store | Pack weighted FP32 results to BF16 while finishing the output address, then issue the stripe store after the packed stripe is ready. | Remaining weighted FP32 results, packed BF16 output, and output address state. Packing ends the upstream FP32 live range for each converted pair. |

- **Live-set accounting** — Use the per-segment caps in the Worked Example. Count occupied 32-bit per-thread GPR words at each instruction, including addresses, fused values, weight and output fragments, and scalar normalization state. Exclude active FP32 warp and CTA reduction values and their shuffle peers in Publish and Exchange. Account for predicates and uniform registers separately. The published warp partial's thread-register lifetime ends at its store. The fold total becomes scalar normalization state at the Normalize boundary.

### M0 Gate

- [ ] **Whole-machine smoke certificate** — Obtain a passing synchronized launch probe covering the full candidate workload group on its own commit. Include the previously failing workload and confirm the compiled launch fingerprint against the seed smoke.
- [ ] **Correctness and coverage** [VERIFY: correctness] — Run the unchanged card on the candidate commit. Every official workload must pass correctness and return valid timing before the candidate can be judged against the official seed.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] — [ESTIMATE, seeded launch geometry] Verify one kernel launch per call and the seed's block, grid and cluster geometry for the affected path. Check compiled registers and shared memory against the B200 envelope, verify seed-equivalent or higher effective CTA residency, and require zero spills.
- [ ] **Mechanism-verification line** — [ESTIMATE, paired SM100 compile probe against the seed] Require a probe PASS showing that each folding warp receives the complete set of FP32 partials with at most one shared partial read per participating lane, then folds across lanes behind the seed's single CTA barrier. The diagnosis reports vector shared reads of the full partial set on the seed. Attach the relevant seed and candidate SM100 disassembly and resource records to the probe, including zero spills and the barrier count. A timing or correctness pass alone leaves this line open.
- [ ] **Schedule and live-set mechanism verification** — Require a compile probe PASS on the assessed source for both aligned striped entry points. Verify D0.2's issue order and value lifetimes and require each peak live set to meet its Worked Example cap. Attach SM100 disassembly with register live ranges and report the peak non-accumulator GPR count for every segment, together with the source digest and compiler target.

## 4. Known dead ends

| Evidence | Outcome | Condition for reconsideration |
|---|---|---|
| [MEASURED, B200 submission 107545] Replacing the native path with a Triton rewrite | 8/8 workloads, SOL 0.610409 versus seed 0.678822 | New official evidence on a distinct source. |
| [MEASURED, B200 submission 106685] Runtime error on the workload identified in the Worked Example | 7/8 workloads timed. The grader gave no failure detail. | Reproduce with a synchronized launch and diagnose any observed failure before evaluating speed. |

## 5. Global correctness / performance gate

- **Correctness** — [MEASURED, frozen evaluator defaults] The SOL-ExecBench judge uses \(|d|\le 0.01+0.01|ref|\) and requires a matched fraction of at least 0.99 in every round on every workload, with the card's output, finite-value, and integrity checks. Keep the exact card verdict authoritative.
- **Performance and coverage** — [MEASURED, B200 submission 106583] Use official full-coverage SOL 0.678822 as the A/B control. Report per-workload device results for the affected regime when the grader provides them, plus the full-coverage SOL. Promote a candidate on a full-coverage official SOL improvement. Use local measurements for diagnosis.
- **Health** — Check SM100 compilation and spills for the actual candidate. If the exchange probe misses, inspect shared-partial coverage and the warp exchange. If the resource check misses, inspect compiler allocation and occupancy before drawing a performance conclusion.

## 6. Rules

- **Delivery and freeze** — Deliver decisions in DAG order and keep the gate as a separate row. Freeze the signature and M0 topology at closure. Record one reading with provenance per assessed commit. Record build-phase self-checks on NEUTRAL rows and settle full correctness at the gate. A confirmed regression stays outside the retained foundation. If a commit bundles decisions, join their IDs with `+`, record shared knobs and resources, and attribute the reading and any rollback to the bundle.
- **Build failures** — Mount high-risk runtime mechanisms individually with a synchronized smoke after each mount. If the same multi-decision bundle fails twice in a row, unbundle it before retrying. A reproducible launch crash goes through the runner's sanitizer probe.
- **Evidence and L0** — Mark readings `[MEASURED]` with supporting submissions, jobs or input records, and hypotheses `[ESTIMATE]`. Use the checked-in seed, card, licensed `prior/` sources, certified `hw_kb/` entries, and permitted public documentation. Oracle bodies, other branches and equivalent reference implementations are forbidden sources. A kernel body in the milestone, transcribed optimized code, or copied online code voids the delivery.
- **Gate rulings** — **PASS** records one measured line. **DEFERRED** requires a measured reachable reference within the same envelope, measured local nonresponse with a mechanism explanation, and a named later gate that owns the falsification test. **INFEASIBLE** requires a metric-by-metric reference comparison and the driver's reachability counter-proof before a meta diagnosis can stop the loop. **N/A** removes a line only when runtime evidence establishes structural inapplicability. The final gate must close any remaining deferred line or rule it INFEASIBLE. An open mechanism line prevents closure.

**Tightness rules for performance metric lines** (template §B)

> Performance metric lines may appear in early milestones in a relaxed form as health checks, but
> **the comment must state what exactly is being caught and what is let through**; the tightened
> version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
> the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
> DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
> INFEASIBLE.
>
> Performance relaxation during the rebuild phase is distinguished by companion group, not applied
> across the board: **intermediate commits inside a companion group** (declared in the ledger) are
> expected to regress (let through, not refined; the performance account is settled at the group's
> end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can be
> estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
> this step before freezing, rather than letting it through and freezing.
> **Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
> implementation" cannot be told apart from "the concept is useless at this shape", so no forced
> judgment — just A/B and accept the result.
>
> Correctness lines and structural completion items are not subject to tightness tiers — rigid /
> binary throughout, with no relaxed version and no deferral.

## Worked Example

- **Card constants** — [MEASURED, frozen definition] \(H=7168\), \(\epsilon=10^{-6}\). All workloads use the same BF16 tensor contract.
- **Seed provenance** — [MEASURED, B200 submission 106583] 8/8 workloads timed, SOL 0.678822. SHA-256 `a6a50bb01f67fd25e6bd51fa5fb4e3a8b8dee8a356d3f64551db90bc76f12be0` matches `kernel.py` and `prior/submission.py`.
- **First smoke** — [MEASURED, B200 submission 106685] `wl2`, batch 32, UUID `042aaf83-e452-482a-844f-0267918beaf2`, returned `RUNTIME_ERROR`. [ESTIMATE, seed launch configuration to verify] On aligned card inputs, the seed selects `split_four` with grid \((32,4,1)\), 448 threads per CTA, cluster \((1,1,1)\), no dynamic shared memory, and 56 bytes nominal static scratch. Verify the actual fingerprint on the local compiled seed before changing the fold.
- **Fold and residency budget** — [ESTIMATE, seed source and B200 profile] Use 448 threads in 14 warps and 14 FP32 partials (56 bytes nominal), one CTA barrier, and the seed stripe and cluster counts. The thread limit permits at most four such CTAs per SM. Verify at least two CTAs fit in the B200 resource envelope after allocation rounding, with zero spills. Check the seed's effective residency in the same compile probe.
- **Schedule evidence** — [MEASURED, NVRTC 13.2 SM100 compile and CUDA 13.2.78 `nvdisasm` live ranges] The schedule witness is commit `18d22ccf45bb471638945cd0b43177dc829cde6d` from pending submission 107665, source SHA-256 `ecacc8238af0395b95270896e724cf61589937a18051cdf603d001ed9f9ee771`. The native compile used `--gpu-architecture=sm_100` and `--std=c++17`. Both striped entry points have the same landmarks below. The listed offsets locate the evidence in this cubin. Match semantic boundaries when checking a new compile.

| Segment | Witness boundaries, inclusive [MEASURED, SM100 disassembly] | Peak occupied GPR words [MEASURED, SM100 live ranges] | Non-accumulator cap in GPR words [MEASURED, same live ranges with reduction values excluded] |
|---|---|---:|---:|
| Publish | `0x450–0x5e0`, first warp shuffle through the CTA barrier, with weight issue at `0x4b0` and publication at `0x5d0` | 36 | 35 |
| Exchange | `0x5f0–0x670`, predicated shared read through the final fold add | 30 | 29 |
| Normalize | `0x680–0x6d0`, mean-plus-epsilon through the output-owner check | 29 | 29 |
| Weight and scale | `0x6e0–0x910`, epilogue entry through the final FP32 weighted result | 32 | 32 |
| Pack and store | `0x920–0x9b0`, first BF16 pack through the output store | 21 | 21 |

| Workload | Batch | Aligned seed geometry and scope [ESTIMATE, seed source] | \(T_b\) ms [MEASURED, board] |
|---|---:|---|---:|
| wl0 | 7 | 4 stripes, cluster size 4, D0.1 fold | 0.004992 |
| wl1 | 1 | 4 stripes, cluster size 4, D0.1 fold | 0.004608 |
| wl2 | 32 | 4 stripes, cluster size 1, seed smoke then D0.1 fold | 0.004928 |
| wl3 | 18 | 4 stripes, cluster size 4, D0.1 fold | 0.0050555 |
| wl4 | 539 | 224-thread whole row, seed path | 0.007584 |
| wl5 | 14521 | 224-thread whole row, seed path | 0.156384 |
| wl6 | 11949 | 224-thread whole row, seed path | 0.1299045 |
| wl7 | 64 | 2 stripes, cluster size 1, D0.1 fold | 0.004976 |
