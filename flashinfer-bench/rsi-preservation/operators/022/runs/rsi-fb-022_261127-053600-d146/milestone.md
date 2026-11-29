# RMSNorm milestone

## 0. Problem statement and target

- Compute weighted row-wise RMS normalization with fixed feature width and variable row count. The official workload group and its reference timings are in the Worked Example.
- The eager PyTorch definition supplies the correctness reference. The archived B200 SOL-ExecBench scoring baseline supplies the timing reference. Use the card's unmodified `gpu_entry.sh` and `eval/bench.py` for evaluation, `eval/ncu_run.py` for NCU when available, and `window.toml` for the call boundary.
- Target NVIDIA B200 SM100/SM100a [MEASURED, `prior/HARDWARE.md` platform record]. Use the locked local GB300 runner for directional evidence and the official B200 evaluation for the FlashInfer-track SOL comparison. The Worked Example records the board reference, target ratio and public score.
- `target_ms: 0.0007284171` [ESTIMATE] Run threshold configured in `task.toml` and recorded in the governor ledger, corresponding to the board SOL time geometric mean in the Worked Example.
- `target_window: device` uses the card's CUPTI kernel span with the full-group geometric mean. The candidate call receives its output allocation before the timed window.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype and layout |
| --- | --- | --- |
| `hidden_states` | `[B, H]` | BF16, contiguous row-major |
| `weight` | `[H]` | BF16, contiguous feature vector shared by every row |
| `output` | `[B, H]` | BF16, contiguous row-major, caller-provided |

- Interface: `run(hidden_states, weight, output)` fills the supplied output. The feature width `H` and fixed epsilon `ε` are given in the Worked Example.
- For row `b`, let `x[b,j]` and `w[j]` denote the inputs interpreted in FP32. Define `q[b] = Σ_j x[b,j]² / H`. The reference computes `output[b,j] = BF16((x[b,j] / sqrt(q[b] + ε)) × w[j])` with FP32 intermediates. The row statistic is the mean square before epsilon is added.

## 2. Decision DAG + phase order

- **M0** delivers the runnable fused architecture. Follow `D0.1 → D0.2 → D0.3 → whole-machine smoke → M0-gate`. The first two decisions may be delivered together. The gate has its own record.
- The archived B200 reference contains full-group timings and an empty launch and NCU digest. Use the archived latencies for timing comparisons and a GPU launch probe for the M0 footprint. [`arch_baseline.json`](arch_baseline.json)

## 3. Decision details

### D0.1 Algorithm contract — fuse the row operation

- **Action** — Implement the destination-passing entry in `kernel.py` as a fused Triton row operation with FP32 activation, reduction and scale arithmetic and a BF16 output store. [VERIFY: correctness]
- **Purpose** — Keep each row's statistic local to its CTA and use it directly in the scaling step. Read the shared feature weights directly by feature index.
- **Trigger condition** — This is the first delivery for the empty graph. Apply it to every nonempty card workload, including the small-row shapes that raised runtime errors in the archived seed run.
- **Cost** — Each CTA owns the complete feature axis of its rows. Keep input fragments and the row scale CTA-local through the output store. The statistic and output share the CTA's lifetime. The external output is the only materialized tensor. [GATHER: none] The input and weight addresses are affine. [PHASE: none] Each CTA computes independent rows with a single cooperative role.
- **Depends on** — Root.

### D0.2 Hardware architecture — select the row tile by batch regime

- **Action** — Use one nonpersistent grid of row tiles spanning the full feature axis, with the row-tile regimes and CTA warp count in the Worked Example. [VERIFY: ncu-direct]
- **Purpose** — Give each row its own CTA in the sparse regime and amortize CTA work over independent rows in the bulk regimes.
- **Trigger condition** — Select the row tile from the batch dimension using the Worked Example cutoffs. Use the same fused arithmetic throughout and mask input and output accesses for incomplete row tiles.
- **Cost** — Bulk tiles increase per-CTA input and weight live ranges. During reduction the live set holds the activation fragment and FP32 partial sums. During scaling it holds the activation fragment, row scale and the weight fragment. End the partial-sum lifetime at reduction and end the FP32 output lifetime at BF16 conversion and store. Any shared scratch is compiler-managed within that CTA for its cooperative reduction. Use the default B200 per-CTA shared-memory ceiling and account for concurrent CTAs using compiled register and shared-memory usage. [SYNC: none] Warps cooperate within one CTA role. Global workspace, clusters, tensor memory and a software supply pipeline have zero allocation in this design [ESTIMATE]. The MMA consumer ledger has no applicable edges.
- **Depends on** — ⇐ D0.1.

### D0.3 Hardware architecture — complete D0.2’s reduction contract

- **Action** — Use the issue order and paired live-set budgets below as the [ESTIMATE] B200 candidate for D0.2’s row-tile regimes. [VERIFY: ncu-direct]
- **Purpose** — Cover independent weight-read latency with reduction or scaling work and bound the fragments carried across each dependency.
- **Trigger condition** — After D0.2, profile the dispatched variants and match each trace to the GPU-loaded binary. Record issue and first consumption, intervening independent work, the segment caps in the Worked Example and the NCU local-load and local-store spill counters. The B200 board archive has device timings and empty kernel and NCU records, so it supplies no hardware signature for comparison. [`arch_baseline.json`](arch_baseline.json)
- **Cost** — The following dependencies and live fragments were observed in the launched GB300 binaries [MEASURED, job 1795760375]. Each segment allows its listed fragments plus indexing and address temporaries. Overlap describes independent work scheduled between issue and first consumption.
  - **Feed and lane accumulation** — Load and widen activations for the FP32 lane partials. Issue the sparse weight read before the final lane fold. In both bulk regimes, issue the first weight read after the activation reads and before widening. In the large regime, issue the remaining weight read during lane accumulation. Activation fragments, lane partials and the weight words already issued may coexist.
  - **Row reduction and scale handoff** — Reduce lane partials by warp shuffle. In the sparse regime, store warp subtotals to shared scratch, rendezvous, reload and combine them, then store the row sum, rendezvous and reload it for the CTA. The weight read spans the final lane fold and this reduction. Its first use is after the final shared reload, where weight widening can proceed before the reloaded sum is consumed. The bulk regimes finish the row sum within each warp while the earlier weight words await use. The completed sum feeds the mean-square adjustment and reciprocal square root. Allow retained activations, pending or widened weights, reduction partials and the emerging row scale. End the partial-sum lifetime at the scale handoff.
  - **Scaling before the first BF16 pack** — The row scale gates the activation multiply and the loaded weights gate the weight multiply. In the medium regime, issue the remaining weight read during scaling. Work on the first weight fragment and output address proceeds before the remaining fragment is consumed. Allow the row scale, remaining activations, weight fragments in use or in flight and FP32 output pairs awaiting pack.
  - **Rolling pack and store** — Pack each FP32 output pair to BF16 before its store and end that pair’s FP32 live range at conversion. In the bulk regimes later pairs can keep scaling while earlier pairs pack, and stores can issue before all pairs are packed. Allow remaining scaling fragments, FP32 pairs awaiting pack and BF16 words awaiting store.
  - **Spill response** — If local spill sectors appear, first check that each FP32 pair dies at its pack, then shorten weight-conversion and address live ranges within the recorded dependency order. If spills persist, report that the candidate coexistence budget failed.
- **Depends on** — ⇐ D0.2.

### M0 Gate — M0-gate

1. **Entry prerequisite** — Obtain a passing whole-machine smoke certificate for the delivered tree. Use `PROBE_REQUEST: notes/m0_smoke.py` to call the public entry for every card workload with its real shape and dtype, and synchronize after each call to certify that every dispatched specialization lowers and completes. Allocate inputs and output outside the call. Record the probe job and coverage. Numeric comparison belongs to the closing evaluation.
2. **Correctness** — [VERIFY: correctness] The unmodified card's full workload group must pass the definition reference and integrity checks in §5.
3. **Architecture conformance** — [VERIFY: ncu-direct] For each workload, a warm GPU launch trace for an isolated `run` call must report `grid_size.x = ceil(B / rows_per_CTA)` and `block_size.x = warp_size × warps_per_CTA` [ESTIMATE] from D0.2. Use the CUDA activity trace from the GPU probe as the direct launch reading when NCU is unavailable. Capture the compiled resource metadata where exposed and check the applicable B200 ceilings. A grid mismatch falsifies the row-tile mapping.
4. **Mechanism-verification line** — [VERIFY: ncu-direct] A single isolated `run` call must show `kernel_count = 1` and zero auxiliary device copies or clears [ESTIMATE] from D0.1. Read actual CUDA activities in the same probe, with JIT warmup, input setup and output allocation outside the capture. Extra activities falsify the single-pass delivery even if the measured latency improves.
5. **Timing record** — Report the full-group device-time geometric mean and its ratio to the archived B200 `T_b` in the Worked Example. Record local GB300 timing as directional evidence and use official B200 results for score comparisons. M0 closes on correctness, architecture and mechanism evidence. The absolute target in §0 controls the run.

**Gate rulings**

| State | Ruling |
| --- | --- |
| PASS | Record a single line with the measured job evidence. |
| DEFERRED | Requires a measured reference that meets the line in the same resource envelope, measured local attempts that show no response with a mechanism explanation, and a named later gate and lever that falsify the prediction. Show each condition on every handoff. M0 is the only scheduled gate. Its correctness and structural items are rigid. |
| INFEASIBLE | Give the metric-by-metric comparison and reachability counter-proof required in §6. Close or rule INFEASIBLE on every outstanding deferred line at the final gate. |
| N/A | Remove a line only if evidence at runtime establishes structural inapplicability. |

## 4. Known dead ends

Student trajectory is empty at authoring. The archived seed results in the Worked Example are prior evidence.

## 5. Global correctness / performance gate

- Keep the board's original input generation, seed, checks, preallocated output, workload group and device timing window. Report correctness for the entire group with the card's shape, dtype, finite-output and nonzero-output checks.
- Each workload must satisfy the SOL-ExecBench elementwise tolerance and matched ratio recorded in the Worked Example. Compare against the embedded eager definition.
- The smoke job must finish every launch. The trace must show the predicted footprint and fused delivery. A trace that does not capture CUDA execution cannot certify the gate.

## 6. Rules

- Respect the DAG and freeze the entry signature and resource topology at M0 close. Within M0, decision commits have compile and local build self-checks. Keep `M0-gate` in a separate record. After the lineage passes whole-machine correctness, use per-delivery evaluation and revert clear regressions outside declared companion groups.
- Record one reading per evaluated commit and use `NEUTRAL` for build deliveries before whole-machine correctness. Mark observed numbers [MEASURED] with their source and proposed values or estimates [ESTIMATE]. For bundled decisions join IDs with `+`, name the shared budgets and attribute the reading or revert to the bundle.
- Mount any launch-risk mechanisms individually with a whole-machine smoke after each one. If the same bundle FAILs twice in a row, unbundle it before retrying. If a conservative form is required after that trigger, declare `[PLACEHOLDER: <decision id> → <required form>]`. Restore each change individually and record `[RESTORED: <decision id>]`. Close the gate with the placeholder ledger clear.
- Read the working `kernel.py`, this milestone, the read-only card and repository infrastructure, and the permitted Triton SM100 hardware KB and installed DSL sources. Respect the agent's L0 path restrictions, including the ban on oracle or equivalent upstream implementations and cross-branch inspection. Treat the supplied prior as design evidence. Its source license is listed as unknown in `prior/SOURCES.json`. Copied implementation bodies and harness modifications void delivery under the agent rules.
- Enforce the B200 ceilings in `prior/HARDWARE.md` for the target and for local runs, including HBM headroom and concurrent CTA residency. For any per-SM resource sizing use the real SM count clamped to `FK_TARGET_SMS` when defined. Check the exported SM100 path across the full workload group.
- INFEASIBLE requires a metric-by-metric reference comparison and a reachability counter-proof in the meta diagnosis. The driver accepts `cause_class: INFEASIBLE` only with BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE] driver policy threshold. A same-resource reference meeting the line is evidence of reachability.

**Tightness rules for performance metric lines** (template B)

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

- [MEASURED] Card definition metadata in `eval/leaderboard/problem.json` fixes `H = 512` and `ε = 1e-6`. [MEASURED] Card judge constants in `eval/leaderboard.py` specify seed `200`, `10` correctness rounds per workload and a matched fraction of at least `0.99` under `|actual − ref| ≤ 0.01 + 0.01 × |ref|`.
- [ESTIMATE] D0.2 selects `rows_per_CTA = 1` for `B ≤ 64`, `4` for `64 < B ≤ 1024` and `8` for larger batches. These are the supplied seed's row-count parameters applied to the fused design. Use `4` warps per CTA at `32` threads per warp, for a block of `128` threads. The sparse branch exposes each available row as a CTA. The medium branch gives the medium workload nearly one CTA per B200 SM. The larger tile amortizes CTA overhead in the multi-wave cases.
- [MEASURED] B200 limits in `prior/HARDWARE.md` include `148` SMs, `48 KiB` default shared memory per CTA and `228 KiB` per SM, `65,536` registers per SM with at most `255` per thread, `64` warps, `2,048` threads and `32` CTAs per SM. For D0.2 the warp/thread ceilings alone allow at most `16` resident CTAs per SM [ESTIMATE]. Compiled registers and shared memory can lower this bound.

| Card workload | B [MEASURED] | Board `T_b` (ms) [MEASURED] | Board SOL time (ms) [MEASURED] | Expected CTAs [ESTIMATE] |
| --- | ---: | ---: | ---: | ---: |
| wl0 | 7 | 0.003712 | 0.0004 | 7 |
| wl1 | 1 | 0.0040635 | 0.0004 | 1 |
| wl2 | 32 | 0.003696 | 0.0004 | 32 |
| wl3 | 18 | 0.003680 | 0.0004 | 18 |
| wl4 | 539 | 0.003920 | 0.0005 | 135 |
| wl5 | 14521 | 0.025248 | 0.0043 | 1816 |
| wl6 | 11949 | 0.021248 | 0.0036 | 1494 |
| wl7 | 64 | 0.003872 | 0.0004 | 64 |

- [MEASURED] The B200 `T_b` device-time geometric mean across the `8` workloads is `0.0059959335 ms`. The configured stop threshold is about `0.1215 × T_b` [ESTIMATE], computed from §0 and the archived timing reference. [`arch_baseline.json`](arch_baseline.json) · [card workload records](eval/leaderboard/problem.json)
- [MEASURED] The supplied seed's archived standalone B200 run timed `3 of 8` workloads, with runtime errors on `wl0, wl1, wl2, wl3, wl7`. The archived public leader score is `0.818143`. The fused delivery needs full-group B200 correctness and timing for an official comparison. [`prior/baseline-b200.json`](prior/baseline-b200.json)

**D0.3 reduction live-set caps** [MEASURED, GB300 job 1795760375]

| Segment | Sparse | Medium | Large |
| --- | ---: | ---: | ---: |
| Feed and lane accumulation | 11 | 27 | 47 |
| Row reduction and scale handoff | 13 | 28 | 51 |
| Scaling before the first BF16 pack | 13 | 30 | 53 |
| Rolling pack and store | 7 | 26 | 50 |

- [MEASURED, job 1795760375] Caps are peak live non-accumulator 32-bit GPR words per thread from the disassembled binaries of all card launches. At each instruction, exclude GPRs holding only FP32 reduction terms, partials, shuffle replicas or the adjusted sum. Count the row scale and address and output temporaries. NCU reported zero local-load and local-store spill sectors for every workload.
