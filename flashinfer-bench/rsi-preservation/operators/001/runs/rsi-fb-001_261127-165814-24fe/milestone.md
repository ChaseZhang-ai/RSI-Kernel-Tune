# Fused add + RMSNorm milestone

## 0. Problem statement and target

- Compute the FlashInfer-track fused add and RMSNorm definition in `eval/leaderboard/problem.json`. The fixed workload table is in Worked Example.
- **Timing reference** — The configured architecture anchor is the SOL-ExecBench board's scoring baseline `T_b`. [MEASURED, B200 board, `arch_baseline.json`] Its full-group device geomean is 0.0062792267 ms, with `cupti_kernel_span` as the window basis. The card times the candidate with `eval/bench.py` and binds the call signature and outputs in `window.toml`. The card exposes `eval/ncu_run.py`, and this run disables NCU collection in `loop.toml`.
- **Correctness reference** — The eager definition from the card supplies the golden output. The existing `kernel.py` is the qualification seed. Its bytes match the confirmed full-coverage submission listed in Worked Example.
- **RSI device-window target** — [ESTIMATE] The configured task threshold in the same window requires about 4.47766× the throughput of the measured `T_b` geomean, calculated as reference latency divided by configured target latency.

target_ms: 0.0014023456
target_window: device

- **Official objective** — Match or exceed the campaign leader's B200 SOL with every official workload timed. Use B300 for local compilation, mechanism checks and correctness. Official B200 comparisons determine which correct candidate advances.
- **Hardware** — The campaign targets B200 (CC 10.0, SM100/SM100a, 148 SMs). The repository B200 profile specifies 8.0 TB/s peak HBM bandwidth and 5.0 PFLOP/s dense FP8 tensor throughput. This operator uses FP32 elementwise work and reduction. Local GB300 runs build for SM103 (CC 10.3, 152 observed SMs per the campaign). Resolve architecture at runtime and cross-check the exported source for SM100.
- **B200 specification ceilings** (`prior/HARDWARE.md`, inputs to [ESTIMATE] resource accounting) — Shared memory is 48 KiB default per CTA, 227 KiB per CTA with opt-in and 228 KiB per SM. The SM register file holds 65,536 32-bit registers with a limit of 255 per thread. The residency limits are 64 warps, 2,048 threads and 32 CTAs per SM, with at most 1,024 threads per CTA. The portable cluster limit is 8 CTAs. A cluster up to 16 requires explicit SM100 support and opt-in. TMEM is 512 columns (256 KiB) per SM, with target allocation granularity. The HBM cap is 180,000,000,000 bytes, including harness, reference, PyTorch and native allocations with runtime headroom.
- **Scheduling budget** — Cap persistent grids, split counts and per-SM workspaces by the minimum of `FK_TARGET_SMS` and the queried SM count. The local override is 148 under the B200 policy. Use the queried count when the override is absent. Ordinary nonpersistent grids may span multiple waves.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Type and layout |
| --- | --- | --- |
| `hidden_states`, `residual` | `[B, H]` | BF16, dense row-major |
| `weight` | `[H]` | BF16, shared across rows and contiguous along features |
| `output` | `[B, H]` | BF16, dense row-major, supplied by the caller |

- The destination-passing interface is `run(hidden_states, residual, weight, output)`. Keep all inputs read-only and fill the supplied output on the caller's CUDA stream.
- For row `b` and feature `j`, `x[b,j] = fp32(hidden_states[b,j]) + fp32(residual[b,j])`. The row scale is `rsqrt(mean_j(x[b,j]^2) + epsilon)`. The result is `bf16((x[b,j] * row_scale[b]) * fp32(weight[j]))`. The sum, mean and scaling use FP32, with the epsilon from the card and the final result rounded to BF16.

## 2. Decision DAG + phase order

- **M0 — Qualify the confirmed seed.** Deliver the D0.1 smoke certificate on the seed source, then submit `M0-gate` as its own full-group row on the same source. This is the prerequisite for speed tuning.
- **M1 — Verify the seed's CTA reduction schedule.** D1.1 pairs the issue order and register live sets for the qualified D0.1 paths. Close with `M1-gate` after the probe records the pair on the delivered source.
- **Baseline evidence** — The board record supplies timing, and the SHA-matched seed source supplies the launch and resource expectations. The reference NCU and per-kernel arrays in `arch_baseline.json` are empty, so the mechanism line uses a GPU launch trace and compiled resource metadata from the smoke job.

## 3. Decision details

### M0 — Seed qualification

#### D0.1 Qualify the seed launch and resource topology

- **Action** — Qualify the existing seed through the frozen card's destination-passing entry point, starting with a real-shape launch and synchronization on the workload flagged by the official grader.
- **Purpose** — Resolve the missing initial qualification step and distinguish lowering, dispatch and asynchronous execution failures before the whole-group numerical gate.
- **Trigger condition** — The current lineage has no seed gate reading, or its smoke certificate is stale for the delivered source. The prior official runtime error identifies the first smoke case and leaves the failing operation unknown.
- **Cost** — The GPU probe covers the seed's aligned native paths and its alignment fallback. The full-group harness owns numerical comparison. Seed qualification adds zero kernels, device workspace or synchronization to the timed call. The seed's small-row dispatch repeats the row statistic for disjoint output slices, and its large-row dispatch reuses weights across adjacent rows.
- **Depends on** — None. Root decision.

- **Algorithm contract** [VERIFY: correctness] — Fuse the add, row statistic and weighted output in one launch per call. Keep the row sum and scale in FP32 through normalization. The only external write is the declared output. Small-row replicas finish the full statistic locally and write disjoint slices. Pair dispatch assigns adjacent rows to a CTA with a bounded final row.
- **Hardware architecture** [VERIFY: ncu-direct] — Keep the seed's aligned native single-/replicated-row and row-pair dispatch plus the alignment-safe Triton row path. Native CTA-local shared memory exchanges FP32 reduction partials between the statistic and normalization parts of the CTA. The Triton compiler owns reduction scratch for its fallback. Input sums and the local statistic are intended to stay in registers across the reduction. The output conversion ends the FP32 live range. [SYNC: none] [GATHER: none] [PHASE: none] The CTA-local reduction uses its own rendezvous and has no separate producer role, indirect feed or inter-CTA phase. Intermediate consumption-path ledger (MMA → MMA): none. The seed has no MMA, TMEM, inter-kernel tensors or persistent workspace.
- **Resource check** — At the seed configuration, check launch dimensions and requested cluster attributes against Worked Example and account for compiler-assigned registers and static plus dynamic shared memory under §0. Use allocation-rounded residency where available and take the minimum of thread, warp, CTA, register, shared-memory and cluster constraints. Inspect native resource attributes and Triton compiled metadata when available. Log actual compiled usage and spills. Use the platform ceilings to judge resource fit. A mismatched dispatch, unintended additional launch or ceiling violation falsifies the seed contract.
- **Smoke procedure** — Use the existing probe runner and real card inputs and destination allocation. For the flagged workload, log the source hash, workload, device/architecture and selected path. Run a fresh-process call on the current device stream and synchronize immediately before logging success. On the same source, cover the native launch regimes at their real card shapes and exercise the Triton path with valid dense BF16 tensors that miss the seed alignment predicate, if normal allocation does not select it. Keep lowering/module load, dispatch and synchronization distinguishable in the log. Record the completed launch count and footprint per call from the GPU trace, capture compiled resources, and finish with `PROBE PASS max_diff=n/a` only after the launches and contract checks succeed. On a launch or synchronization failure, capture the stage and use the existing sanitizer triage on the smallest reproducing case before changing the seed.

#### M0-gate — Gate checklist

- [ ] **Entry prerequisite** — A recorded whole-machine smoke PASS on the delivered source, with a separate launch-and-synchronize observation for the flagged workload and coverage of each delivered path. Numerical comparison belongs to the gate.
- [ ] **Correctness** [VERIFY: correctness] — Run the frozen card on the complete workload group with `FK_LB_WORKLOAD_SCOPE` unset or `all`. Every workload passes the unchanged SOL numerical and integrity checks in §5. Submit this as a separate driver gate row.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — [ESTIMATE, seed dispatch in `kernel.py`] Expect one completed device kernel per invocation, with the path, CTA geometry and B200 resource fit prescribed in D0.1 and Worked Example. Use the recorded launch trace and compiled resource metadata as toolchain observables because this run has no reference NCU signature or per-iteration SASS census. A second launch would expose an unfused handoff. Record the observed footprint and probe job as [MEASURED].
- **Four-state ruling** — Apply per checklist line. **PASS** records the observed result with [MEASURED, job] evidence. **N/A** removes a line only when it proves structurally inapplicable at runtime. **DEFERRED** requires measured reachability within the same or a tighter resource envelope, measured local nonresponse, and a named receiving gate and mechanism with a falsification check. The seed smoke, correctness and topology items are rigid. **INFEASIBLE** requires the comparison in §6. Resolve every applicable line before closure.

### M1 — CTA reduction schedule verification

#### D1.1 Certify D0.1's CTA reduction order and live sets

- **Action** — Record the qualified seed's CTA reduction order and the register live-set budget for the same instruction segments through a GPU smoke and compiled-binary probe.
- **Purpose** — Give later tuning a reference for which values must coexist across the CTA-local handoff and when their registers can be retired.
- **Trigger condition** — D0.1 is qualified and the delivered source lacks a paired issue-order and register live-set record.
- **Cost** — Inspect the binaries for the delivered paths and record their live ranges. The verification adds no work to the timed call.
- **Depends on** — ⇐ D0.1.

- **Issue order and coexisting values** [MEASURED, SHA-matched SM103 and SM100 seed disassembly in Worked Example] — An arrow between segments denotes the reduction dependency. A covers entry through the instruction before the first warp shuffle. B covers that shuffle through the first CTA barrier. C covers the instructions after that barrier through the first reciprocal-square-root instruction. D covers the remaining output work.

| Segment | Replicated row | Row pair | Triton alignment fallback |
| --- | --- | --- | --- |
| A → B | Load row inputs and the writer subset's weights, then form the thread-local sum of squares. Raw input fragments, FP32 feature sums, partial statistic, weight fragments and address state coexist. | Issue both rows' input loads and the shared weight load, then form both thread statistics. Raw input fragments, FP32 feature sums, partial statistics, shared weights and address state coexist across the two rows. | Load the row inputs and form the local statistic. Raw input fragments, FP32 feature sums, partial statistic and address state coexist. |
| B → C | Warp subgroup shuffles reduce the statistic. Subgroup representatives publish their partials before the CTA barrier. Retained feature sums, writer weights, shuffle partials and address state coexist. | Interleave the two warp reductions. Warp representatives publish both rows' partials before the same CTA barrier. Both sets of feature sums, shared weights, shuffle partials and address state coexist. | Warp shuffles reduce the statistic, then representatives publish the partials before the first CTA barrier. The compiler issues ordinary weight loads during warp reduction. Feature sums, weight fragments, shuffle partials and address state coexist. |
| C → D | Writers consume the current CTA's partials after the barrier and form the row scale. Feature sums, weights, reduction temporaries, scale and address state coexist. | Read and combine the first row's partials and begin its scale. Both sets of feature sums, weights, first-row reduction temporaries and scale, and address state coexist. | Read the current CTA's partials, reduce them within a subgroup, publish the result, then rendezvous again before reading the total and forming the scale. Feature sums, weights, reduction temporaries, scale and address state coexist. |
| D | Normalize the writer slice, apply weights, convert to BF16 and store. Remaining feature sums, weights, scale, FP32 results awaiting conversion, packed output and store addresses coexist. | Begin first-row normalization before the guarded second-row path reads its partials and forms its scale. Store the second row when present, then the first row. Remaining sums from both rows, shared weights, scales, second-row partials, FP32 results awaiting conversion, packed output and address state coexist. | Normalize, apply weights, convert to BF16 and store. Remaining feature sums, weights, scale, FP32 results awaiting conversion, output values and store addresses coexist. |

- **Asynchronous overlap** — **N/A** for all three paths. The reduction is CTA-local and uses synchronous shared-memory handoffs. The binaries have no async copy or MMA issue/wait chain, cross-iteration wait target or pipeline pre-warm. Ordinary weight loads retain their observed placement.
- **Register budget** — Apply the non-accumulator cap for each matching segment in Worked Example. Retire input fragments at their last use. The BF16 conversion ends the corresponding FP32 output live range. If spills appear, check extended input or pre-conversion lifetimes first, then shorten address temporaries at their last use. A live set beyond its cap or persistent spills falsify the coexistence budget and go to meta with the probe evidence.
- **Possible D0.1 amendment** — [ESTIMATE] If a later diagnosis supplies a measured reopen price, fold the verified issue order and live-set pair into D0.1's topology contract as one change.

#### M1-gate — Gate checklist

- [ ] **Correctness** [VERIFY: correctness] — Apply the frozen full-group correctness and integrity checks in §5 to the delivered source.
- [ ] **Mechanism-verification line** — Require a GPU probe PASS covering the D0.1 paths with spill-free compiled resources and the CTA handoff observed in the matching binaries. Attach the issue order and segment live-set readings as disassembly evidence to the probe verdict. Missing partial publication before its CTA rendezvous, a dependent read before that rendezvous, or spilling falsifies the contract.
- [ ] **Performance** — [ESTIMATE, evidence-only verification] Expect device-window parity with the qualified seed in Worked Example under the same full-group protocol. If timing is repeated, compare against the seed on the same GPU and job. Use §0's measured board reference for official B200 comparisons.
- **Four-state ruling** — Use M0's PASS, N/A, DEFERRED and INFEASIBLE rules for each line. Asynchronous overlap is N/A on the observed topology. Close only when the applicable checks are resolved.

## 4. Known dead ends

- No measured dead ends for this lineage. The separate grader incident in Worked Example has an unidentified cause.

## 5. Global correctness / performance gate

- **Correctness** — The card judges every official workload against its eager definition with its existing shape, dtype, numerical and integrity checks. The frozen tolerance values and round count are in Worked Example.
- **RSI timing** — Use the card's full-group device geomean and the `target_ms`/`target_window` in §0. Keep the existing locks, cache handling, allocations and timing protocol. M0 closes on smoke, correctness and architecture conformance.
- **B200 ranking** — Compare official SOL only on submissions with complete timed coverage. Retain the confirmed seed as the campaign comparison artifact while new sources are being qualified. A local B300 smoke or correctness PASS qualifies the local path and leaves official timing and coverage to the B200 grader.

## 6. Rules

- **Delivery** — A build sub-step uses a local contract check. Its pre-green record is NEUTRAL. Submit each gate in its own row and attach the verified source and job. After green, measure each delivery once, or reuse the same tree's existing KEEP reading for a gate-only record. Follow the watermark ratchet outside declared companions. A bundled delivery records its decision IDs, shared budgets and knobs and receives one verdict.
- **Failure handling** — Smoke each newly mounted high-risk launch mechanism separately. If the same multi-decision bundle fails whole-machine twice in a row, unbundle it before retrying. Any temporary downgrade on that trigger carries the placeholder and restoration markers required by the driver. The gate requires a cleared placeholder ledger.
- **Evidence** — Label measurements [MEASURED] with their job or board record and expected values [ESTIMATE] with their derivation. Shape and tolerance values are frozen card inputs. Keep the signature and topology fixed after M0 and add any later tuning through the decision DAG.
- **Allowed sources and L0** — Read the current workspace's `kernel.py`, frozen card and infrastructure, `prior/` seed and evidence, the milestone, and the allowed `hw_kb/`. Preserve license provenance for any permitted reuse. Keep oracle/upstream implementation sources, other branches and equivalent implementations outside the authorized workspace and priors out of student work. Public research can inform a mechanism in original wording, with GPU certification through the KB rules. Reject kernel implementation bodies in milestones and copied online code in milestones, KB entries or probes. Review the diff against the permitted paths and preserve the harness integrity checks.
- **INFEASIBLE** — Give a metric-by-metric reference comparison and evidence that the applicable limit prevents closure. The driver can stop on the meta diagnosis `cause_class: INFEASIBLE` only with BLOCKED reachability and `floor_opt > target × 1.20` under the template's stopping rule.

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

**Frozen workload group** (`eval/leaderboard/problem.json`). `H = 2048`, `epsilon = 1e-6`. The aligned launch expectations are [ESTIMATE] from the seed's dispatch. The native row reduction uses 128 threads per CTA and a source-declared partials buffer of 64 bytes (small-row) or 32 bytes (row-pair), before compiled resource accounting. The seed requests a required cluster width of 1 CTA. The table gives its preferred width.

| Workload | Batch size | Aligned seed path | Grid CTAs | Preferred cluster width |
| --- | ---: | --- | ---: | ---: |
| wl0 | 6 | Replicated row | 12 | 4 |
| wl1 | 1 | Replicated row | 16 | 4 |
| wl2 | 34 | Replicated row | 68 | 4 |
| wl3 | 79 | Replicated row | 158 | 1 |
| wl4 | 16254 | Row pair | 8127 | 1 |
| wl5 | 12383 | Row pair | 6192 | 1 |
| wl6 | 64 | Replicated row | 128 | 1 |

- **Alignment fallback** — [ESTIMATE, seed dispatch] An address outside the seed's 32-byte alignment condition selects one Triton CTA per row with four warps per CTA. The dedicated `wl6` smoke uses batch size 64 and logs the selected path. Its extra fallback check uses the same logical shape.
- **Numerical gate** — Frozen card settings in `eval/leaderboard.py`: 10 fresh-input rounds per workload, pointwise tolerance `|out − ref| <= 1e-2 + 1e-2 × |ref|` and required matched ratio 0.99, with the card's sanity and integrity checks.
- **B200 campaign** — [MEASURED, official B200 submission 106232] The seed timed 7/7 workloads and scored 0.615563 SOL. Its SHA-256 is `e8cdfd8fd54725feb46ea6ad91cf93308ad89851a3657ba5dd1fee3ca252e44d`. [MEASURED, official B200 submission 104624] The recorded leader scored 0.721444 SOL (`prior/B200_CAMPAIGN.json`, `prior/baseline-b200.json`).
- **Grader incident** — [MEASURED, official B200 submission 106670] A different source timed 6/7 workloads. `wl6` (UUID `1602b8db-16e2-4d3f-b63d-68d4ee32e2cc`) returned `RUNTIME_ERROR` with an empty detail. The diagnosis identifies a Triton launch for that trial at batch size 64 and records no failing operation. The seed had timed this workload.

**D1.1 register caps** — [MEASURED, seed CUBINs built with NVRTC 12.9 and Triton 3.6.0] For the SHA-matched seed, take the peak per-instruction `nvdisasm -lrm narrow` live GPR count per D1.1 segment. Each peak bounds the non-accumulator working set conservatively by counting scalar statistic accumulators too. Values are 32-bit GPR words per thread in SM103 / SM100 order. SM100 readings are compile-only. The B200-safe cap for each segment is the larger of the two readings, subject to §0's independent allocation and residency limits.

| Path | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Replicated row | 43 / 43 | 43 / 43 | 46 / 46 | 35 / 35 |
| Row pair | 57 / 56 | 53 / 52 | 50 / 51 | 58 / 58 |
| Triton alignment fallback | 46 / 46 | 43 / 43 | 43 / 43 | 40 / 40 |

- **D1.1 smoke and timing anchor** — [MEASURED, GB300 D0.1 smoke and KEEP in `student/status.jsonl`] The seed completed one synchronized launch per invocation across all seven card workloads and the offset-buffer fallback, with zero spills. Its full-group device geomean was 0.005 ms. The official B200 comparison is the confirmed seed submission listed above.
