# rsi-fb-024 milestone

## 0. Problem statement and target

- Compute destination-passing BF16 RMS normalization along the hidden dimension with a shared learned weight vector. The frozen workload group and its dimensions are in the Worked Example.
- Correctness reference is the card's FP32 eager definition in `eval/leaderboard/problem.json`. The frozen judge and timer are reached through `gpu_entry.sh` and `eval/bench.py`. The performance reference is the B200 board scoring baseline `T_b` [MEASURED, `arch_baseline.json` and the frozen card]. The architecture evidence comes from the supplied seed in `kernel.py` and the local setup profile.
- Development uses GB300 SM103 with 152 SMs. Grading uses B200 SM100 with 148 SMs (target profile and `prior/HARDWARE.md`). The supplied device comparison in `agent/student.md` lists 8 TB/s peak HBM bandwidth for both devices. The card verifies 1500 MHz graphics and 3996 MHz memory clocks [MEASURED, job 1795757134]. Qualify current-device compilation locally and cross-check SM100 against the pinned B200 profile. The official B200 run establishes the submission score.
- The configured stop threshold is the geometric mean of the full workload group's device readings. Compare the frozen cold-L2 per-call CUPTI kernel span in `window.toml` and the card. The target and its relation to the scoring baseline are sourced in the Worked Example.

target_ms: 0.0012134203
target_window: device

## 1. Problem contract (Math Spec)

- `run(hidden_states, weight, output)` writes into `output` on the current stream. The activations and destination have shape `[B, H]`, and `weight` has shape `[H]`. All three tensors are BF16. The weight is shared across rows. The supplied strided entry supports affine tensor strides.
- For each row \(b\), \(s_b = H^{-1}\sum_j x_{bj}^2\), where input conversion, squaring, and reduction use FP32. The output before BF16 rounding is \((x_{bj}\operatorname{rsqrt}(s_b+\epsilon))w_j\) in FP32. The card fixes \(H\) and \(\epsilon\) as listed in the Worked Example.
- An empty batch leaves the empty destination untouched. For a nonempty batch, each destination element receives its row's normalization and its column's weight.

## 2. Decision DAG + phase order

| Phase | Ordered prerequisites | Closing row |
|---|---|---|
| M0 | D0.1 fixes the interface and numerics, D0.2 fixes fused row ownership, D0.3 fixes the reduction and live-set topology | M0-gate |

- M0 delivers the supplied seed's Triton row route across the frozen group. Its contract covers contiguous and strided layouts using the same row ownership. Establish this foundation before pricing additional optimizations.
- `arch_baseline.json` supplies the performance baseline. Local setup job 1795757134 profiled the seed's native `small_rows` route [MEASURED, job 1795757134]. It anchors launch count and supplies comparative resource evidence for the sampled case. The Triton route's launch geometry is derived from source and checked on the delivered tree.

## 3. Decision details

### D0.1 Destination-passing interface and numeric contract

- **Action** — Preserve the frozen destination-passing entry and the seed's FP32 row statistic and scaling, with BF16 rounding at the destination store.
- **Purpose** — Match the definition's output and keep weight broadcast and the row mean local to the row.
- **Trigger condition** — Apply the card contract to every invocation and the empty-batch behavior to an empty destination.
- **Cost** — FP32 activation values, weights, and reduction temporaries occupy registers until their last use.
- **Depends on** — None. This is the foundation contract.
- [VERIFY: correctness] Frozen card verdict on the complete workload group.

### D0.2 Fused Triton row ownership

- **Action** — Use the seed's stride-aware Triton route with a full hidden row per CTA and direct stores into the destination.
- **Purpose** — Keep the row statistic and its consumers within the same CTA and carry the complete operation in a single device launch.
- **Trigger condition** — Launch for each nonempty batch. The row tile spans \(H\) and the CTA uses \(W\) warps as specified in the Worked Example.
- **Cost** — Each CTA reads its own row and the shared weight vector. A small batch exposes only its row count in CTAs.
- **Depends on** — ⇐ D0.1
- [VERIFY: ncu-direct] Per-call kernel count and actual grid and block footprint, checked with the card profiler or a GPU launch trace.
- [GATHER: none] Addresses are affine in the row and column coordinates and tensor strides.

### D0.3 CTA-local reduction and register lifetimes

- **Action** — Keep the FP32 row statistic, scale, and elementwise consumers inside the CTA and use a compiler-lowered warp reduction with CTA-local scalar exchange as needed.
- **Purpose** — Carry the statistic directly into scaling without a cross-CTA handoff or a global scratch tensor.
- **Trigger condition** — Compute the full-row sum before the reciprocal root. After the scalar is available, reuse the activation tile for normalization and finish the FP32 output live range at its BF16 store.
- **Cost** — The source-level working set holds an activation tile and at most one weight tile, reduction temporaries, and row scalars. The warp hierarchy can require compiler-managed scratch for scalar partials. The compiler chooses the register allocation.
- **Depends on** — ⇐ D0.1, D0.2
- [VERIFY: ncu-direct] The shared-memory footprint is checked against the CTA-local reduction envelope in the Worked Example.
- [SYNC: none] The warps cooperate on a row reduction within a CTA. There is no cross-role supply handoff.
- [PHASE: none] Each CTA has one cooperative row consumer.
- **Intermediate consumption-path ledger** — None. This path uses a SIMT reduction and an elementwise epilogue. Algorithm-owned exchange buffers, staged MMA operands, and inter-kernel scratch have an empty inventory. Any shared scratch belongs to the compiler's reduction lowering.
- **Issue and live-set contract** — Activation and weight loads may overlap. Reduction consumes the FP32 squares before scalar normalization. Activation values remain available through scaling, warp partials expire after the reduction, and elementwise values expire after store. For local-memory traffic, first inspect duplicate tile values and extended conversion lifetimes, then report persistent spill with its measured footprint.

### M0 Gate (`M0-gate`)

- **Smoke certificate** — Before submitting the standalone gate, obtain a passing whole-machine GPU smoke probe against the delivery tree. Invoke the actual entry at the real card shapes and exercise the supported strided route. Require every delivered specialization to lower, launch, and complete on synchronization. The smoke certificate is launch-only and uses `PROBE PASS max_diff=n/a`.
- **Correctness** [VERIFY: correctness] — Require the frozen card's `correctness.pass` on every workload in the group, including its shape, dtype, finite-value, and integrity checks.
- **Mechanism-verification line** [VERIFY: ncu-direct] — Require one device kernel launch per nonempty `run` call, matching the sampled native seed's one launch [MEASURED, job 1795757134]. Require the Triton row grid and block footprint in the Worked Example [ESTIMATE, derived from the supplied Triton route's row tile and warp count]. The launch count detects a split reduction or a separately launched epilogue. Use `gpu_entry.sh ncu` on the representative shape or record actual launch activities in a GPU probe when automatic NCU is disabled. Include the compiled launch metadata for the delivered specialization in the probe record.
- **Resource conformance** [VERIFY: ncu-direct] — Check the shared-memory envelope in the Worked Example, using the launch resource record or compiled resource metadata from the same GPU probe. A footprint outside that envelope falsifies the scalar-exchange budget and requires attribution before closure.
- **Closing reading** — Submit `M0-gate` on its own. Record the device timing against the scoring baseline and require the architecture and mechanism checks to pass independently of that timing. M0 has no absolute latency threshold.

Each applicable line takes a four-state ruling:

| State | Ruling |
|---|---|
| PASS | Record one line with the observed value and [MEASURED, job] evidence. |
| DEFERRED | Require a measured reference pass in the same resource envelope, measured local nonresponse with an explanation, and a named later gate and lever with a falsification check. Correctness and structural completion are binary. Resolve each applicable check at M0 for this M0-only graph. |
| INFEASIBLE | Resolve with a metric-by-metric reference comparison and the Rules-section reachability criterion. |
| N/A | Remove a line only when runtime evidence establishes structural inapplicability. |

## 4. Known dead ends

| Decision or bundle | Evidence | Retry condition |
|---|---|---|
| None recorded | The run stopped before its first decision or correctness-qualified reading (`run.log`). | — |

## 5. Global correctness / performance gate

- Use the card's SOL-ExecBench verdict over the full workload group. The Worked Example records the frozen tolerance formula and match requirement from `eval/leaderboard.py`. Apply the card's shape, dtype, finite-value, and integrity checks.
- Report each workload's CUPTI kernel-span reading and its geometric mean in the device window. The configured target is the stop threshold. Use the B200 card for the official comparison.
- For diagnosis, inspect launch count before attributing a timing change to arithmetic. A launch footprint mismatch points to dispatch or ownership. Unexpected shared-memory use points to staging or reduction lowering. Local-memory sectors flag register pressure. The sampled seed's resource counters are in the Worked Example.

## 6. Rules

- Close M0 before advancing. Freeze the public signature and M0 topology upon acceptance. Subsequent optimization requires a declared decision in the graph.
- Choose commit granularity within the DAG. Before first green, run compile and local probes and record delivery as NEUTRAL. The standalone gate settles correctness and architecture. After first green, use the measured KEEP watermark, and revert clear regressions beyond noise. Record the job and source for each measured delivery.
- For a bundled commit, join decision IDs with `+` and record their shared resources and knobs. Attribute a failure and any dead-end row to the bundle. Unbundle for individual attribution. If a bundle FAILs whole-machine twice, unbundle it before retrying. A temporary downgrade after those two failures requires `[PLACEHOLDER: D<x>.<y> → <real form>]` and clearance with `[RESTORED: D<x>.<y>]` before gate submission.
- Mount new launch-sensitive mechanisms individually and obtain a smoke certificate for each mount. Record stage-specific probes against the actual delivered tree.
- Mark measured hardware claims with [MEASURED, job or ledger] and predictions with [ESTIMATE] and their calculation. Treat literal card inputs and configured thresholds as source-defined values.
- Read the frozen card, local seed, `prior/` with its source manifest, and the applicable `hw_kb/triton/sm100/` entries. Treat oracle trees, teacher-only recon trees, and the reference-source paths declared by the run as outside the student read set. Public material may inform mechanisms in original words. Reject copied online code or prior code without a permissive license, and reject modifications to the frozen judge or timing window. The manifest lists the seed's license as unknown. Its architecture and existing checked-in Triton route are the starting evidence for original edits in `kernel.py`.
- For INFEASIBLE, record a metric-by-metric comparison with the reference. The driver stops only on meta diagnosis `cause_class: INFEASIBLE` with a BLOCKED reachability finding and a measured-bound argument satisfying `floor_opt > 1.20 × target` (policy threshold).

### Tightness rules for performance metric lines (template §B)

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

- The frozen card defines \(H=2048\) and \(\epsilon=10^{-6}\) in `eval/leaderboard/problem.json`.
- The board timings are [MEASURED, frozen card `sol_board.t_b_ms`]. The Triton launch predictions are [ESTIMATE, supplied `_strided_row` launch geometry].

| Workload | Batch \(B\) | B200 baseline (ms, device) | Expected Triton grid x |
|---|---:|---:|---:|
| wl0 | 6 | 0.005184 | 6 |
| wl1 | 1 | 0.006272 | 1 |
| wl2 | 34 | 0.0051045 | 34 |
| wl3 | 79 | 0.005088 | 79 |
| wl4 | 16254 | 0.0401125 | 16254 |
| wl5 | 12383 | 0.03184 | 12383 |
| wl6 | 64 | 0.0050565 | 64 |

- Triton footprint [ESTIMATE, source `_strided_row`] — Row tile 2048 elements, \(W=4\) warps, 128 threads per CTA, grid \((B,1,1)\). Runtime-sized shared staging is absent. Allow an allocation footprint of up to 32 bytes per CTA in total for scalar reduction scratch [ESTIMATE, four FP32 warp partials use 16 logical bytes and the sampled seed allowed 32 bytes for eight partials]. Check total launch shared bytes or compiler scratch bytes for the delivered specialization.
- Seed Triton compiler footprint [MEASURED, local stock Triton 3.6.0 cross-compile] — Both SM103 and SM100 reported 4 warps and 16 shared bytes for unit and non-unit column strides. The delivered tree's GPU smoke and frozen-card verdict supply runtime qualification.
- Local seed footprint [MEASURED, job 1795757134] — For wl0, `small_rows` has grid \((18,1,1)\), 256 threads per CTA, 32 static and 0 dynamic shared bytes per CTA, 0 local-memory load/store sectors, and 0% tensor activity. This sample reports the native seed path.
- Frozen SOL tolerance (`eval/leaderboard.py`) — Each round on each workload requires a matched ratio of at least 0.99, where an element matches when \(|y-y_{ref}| \le 0.01 + 0.01 |y_{ref}|\). Shape and dtype match, and the card applies its sanity and integrity checks.
- B200 reference geometric mean 0.009170267872262413 ms [MEASURED, `arch_baseline.json`, `cupti_kernel_span`]. The run fixes 0.0012134203 ms in `task/task.toml` and selects `device` in `loop.toml`. This is about 7.56× the board reference throughput [ESTIMATE, baseline time divided by configured target time]. Iteration 0 produced no student reading.
