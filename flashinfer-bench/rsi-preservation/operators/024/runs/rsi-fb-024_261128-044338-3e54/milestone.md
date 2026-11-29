# rsi-fb-024 milestone

## 0. Problem statement and target

- Operator: destination-passing BF16 row RMS normalization with a shared weight vector. The fixed workload group is listed in the Worked Example.
- Golden reference: the definition in `eval/leaderboard/problem.json`, judged by `eval/bench.py` using the SOL-ExecBench protocol. `eval/ncu_run.py` is the card's profiling entry point. This run supplies no usable reference NCU signature (`arch_baseline.json`, `loop.toml`).
- Timing reference: [MEASURED, official B200 board] `arch_baseline.json` records the scoring baseline `T_b` at `0.0091702679 ms` geometric mean over the card group. The configured device target below is about `0.13232 × T_b` [ESTIMATE, ratio of the configured target to the measured baseline].
- Official objective: SOL ≥ `0.837098` [MEASURED, public B200 leader in `prior/B200_CAMPAIGN.json`], with every workload timed. Use the matched, full-coverage seed as the dispatch control in the Worked Example.
- Hardware [ESTIMATE, specified ceilings from `prior/HARDWARE.md` and the B200 profile]: use B200 SM100/SM100a, 148 SMs and 8 TB/s peak HBM bandwidth for resource and throughput estimates. The local GB300 uses SM103 for launch and correctness diagnostics. Normalize local capacity to at most B200 = 1.0 for the same operation and dtype. The seed uses BF16 storage and FP32 arithmetic, including packed FP32 on its aligned streaming route. Its tensor MMA, INT4 and NVFP4 work are zero [ESTIMATE, seed source inspection].

target_ms: 0.0012134203
target_window: device

## 1. Problem contract (Math Spec)

- ABI: `run(hidden_states, weight, output)` writes the preallocated CUDA `output`. `hidden_states` and `output` have shape `[B, H]`, and `weight` has shape `[H]`. All three tensors store BF16. Each row uses the same weight vector. The result must respect the actual tensor strides.
- For each row `i`, let `x` and `w` denote the inputs converted to FP32. The row scale is `r[i] = rsqrt(mean_j(x[i,j]^2) + ε)`. Write `BF16((x[i,j] · r[i]) · w[j])` to each output element. Keep arithmetic in FP32 through the weight multiply and cast at the output. The fixed `H` and `ε` are in the Worked Example.

## 2. Decision DAG + phase order

| Phase | Decision | Prerequisite | Closing gate |
| --- | --- | --- | --- |
| M0 | D0.1 Establish workload dispatch and launch coverage | Root | `M0-gate` |

## 3. Decision details

### D0.1 Establish workload dispatch and launch coverage

- **Action:** Establish the seed's destination-passing dispatch contract on the current tree and certify it through the normal entry point using shape, strides, alignment and runtime capability.
- **Purpose:** Establish a runnable SM100 dispatch foundation and isolate the incomplete official trial's launch failure before speed tuning. The exact trials and failed workload are in the Worked Example.
- **Trigger condition:** First M0 delivery, with an empty student trajectory and an official runtime failure on the smallest card workload. Compile the exported Triton source for SM100 with the real dispatch specializations, including the aligned streaming route's full-tile and tail cases. On the local GPU, run a focused synchronized launch smoke for the failed workload through `run` on the control and the delivery. Log the branch actually launched, grid and warp count, dtype, shapes, element strides, pointer remainders at the vector alignment, target, and compile or synchronized launch status. If the failed source becomes available, run the same diagnostic on it and capture the first error. Record D0.1 with the job evidence once the dispatch contract is verified on the delivery tree.
- **Cost:** The row route repeats FP32 statistics work when a row has multiple output shards. The streaming route amortizes scheduling over row tiles and requires contiguous aligned operands and a supported target. SM100 compilation and local synchronized smoke add verification jobs. Collect launch details in the smoke probe outside timed evaluation.
- **Depends on:** None (M0 root).

**Topology contract** [ESTIMATE, static inspection of the matched control]: a nonempty call uses one fused launch and writes its destination directly. The row route consumes a full row per output shard for normalization and gives each shard exclusive ownership of its output columns. The aligned streaming route assigns disjoint row tiles and guards the tail. Calls outside the streaming predicates use the stride-aware row route. Both routes keep the reduction state within the CTA through writeback. The intermediate consumption-path ledger is empty because there is no MMA producer or consumer. There are no cross-kernel buffers, explicit shared-memory exchange buffers or TMEM allocations. Account for compiler-generated reduction scratch and registers using the built artifact's metadata. [SYNC: none] for cross-role supply, [GATHER: none] for data-dependent addressing, and [PHASE: none] for multi-consumer MMA scheduling. [VERIFY: correctness] via the launch probe and the full-group judge. The Worked Example records the control's dispatch parameters and the initial stage value.

### M0-gate · Gate

1. **Prerequisite — whole-machine smoke certificate.** Record a launch-only GPU probe with `PROBE PASS max_diff=n/a` on the delivered tree. Lower and synchronize each delivered route at real card shapes across the entire group. Attach the SM100 compile result for the exported specializations and the focused smoke record from D0.1. Compare output values at the correctness gate.
2. **Architecture conformance and mechanism-verification line** [VERIFY: correctness]: [ESTIMATE, from the control's dispatch and its measured full B200 coverage in the Worked Example] expect one completed kernel launch per nonempty workload and zero unexpected branches or compile/launch failures. Use the observed operand properties to check the smoke job's branch and launch geometry against the dispatch contract. For the focused case, require the row route and the geometry in the Worked Example and retain the stride and alignment report from the actual operands. Check compiled resource metadata against the B200 ceilings in §6. A branch, resource or launch mismatch falsifies dispatch conformance and blocks closure even if the numerical comparison passes.
3. **Correctness** [VERIFY: correctness]: the unmodified full-group judge in §5 must pass every workload [ESTIMATE, required coverage from the card group]. File `M0-gate` as its own whole-machine acceptance row. Its timing is diagnostic at M0. Speed tuning requires a later decision after this gate.

**Four-state ruling**

| State | Required evidence and disposition |
| --- | --- |
| PASS | Record one line with the observation and `[MEASURED, job N]`. |
| DEFERRED | For a deferrable metric, record that the reference meets it in the same resource envelope, local measured levers failed to move it with a mechanism explanation, and a named later gate owns the falsifiable receiving change. Each hop reissues all three conditions. Correctness and structural completion are rigid. The last structural gate must close every deferred line or give a final INFEASIBLE ruling. |
| INFEASIBLE | Apply §6 with a metric-by-metric reference comparison and a reachability counter-proof. |
| N/A | Remove a line only when runtime evidence shows it is structurally inapplicable. |

## 4. Known dead ends

- [MEASURED, official B200] The failed workload in the Worked Example establishes a coverage failure for submission 106672. The grader returned `RUNTIME_ERROR` with empty detail. Its failing instruction, branch and runtime prerequisite are unresolved. `run.log` and the empty student ledger supply no local implementation verdicts.

## 5. Global correctness / performance gate

- Correctness: use the SOL-ExecBench definition and unmodified card inputs, rounds and integrity checks over the entire group. Require the destination shape and dtype, valid finite outputs, and all card sanity checks. The per-element bound is `abs(error) ≤ atol + rtol × abs(reference)`. Use the card's `atol`, `rtol` and required matched ratio in the Worked Example. Every workload must pass.
- Dispatch health: separate SM100 lowering failures from synchronized local launch failures, then diagnose numerical differences using the card's output checks. Record observed branch, strides and alignment before attributing an error to vector access. An observed local pass establishes local behavior. Confirmation on B200 requires official evaluation.
- Timing: preserve the card's CUPTI kernel-span device window and geometric mean across the entire group. The §0 device target is the RSI stop threshold. Use official B200 SOL with full workload coverage for candidate ranking and promotion.

## 6. Rules

- Deliver decisions in DAG order. Before the first whole-machine correctness pass, record build commits as `NEUTRAL` with compile and probe evidence. File the closing gate separately. After green, record one measurement per commit or reuse the same tree's KEEP reading for a gate-only row. Use `[MEASURED, job N]` for job evidence and `[ESTIMATE]` with its basis for predictions.
- Apply the watermark ratchet above the measurement noise floor. For bundled deliveries, join decision IDs with `+` and record shared resource budgets and knobs. A bundle revert applies to the composite ID. Intermediate performance regression is allowed only for a declared companion group and is settled at its closing gate.
- Mount newly introduced high-risk runtime mechanisms individually and smoke each mount. If the same multi-decision bundle fails whole-machine twice, unbundle it before retrying. If a conservative form is needed under that trigger, record `[PLACEHOLDER: <id> → <real form>]` and `[RESTORED: <id>]` when restored. Clear the placeholder ledger for gate acceptance.
- Freeze the ABI and resource topology at M0. Tune levers only through later explicit DAG decisions. Keep the card's harness, input generation, timing, and integrity checks intact.
- B200 resource ceilings [ESTIMATE, hardware policy]: 48 KiB default/static and 227 KiB opt-in shared memory per CTA, 228 KiB per SM including padding and concurrent CTAs, 65,536 registers per SM and 255 per thread, up to 64 warps, 2,048 threads and 32 CTAs per SM, and 1,024 threads per CTA. Cluster size is at most 8 CTAs unless explicit SM100 support and opt-in permit up to 16. TMEM is capped at 512 columns per SM with allocation granularity and concurrent allocations counted. HBM is capped at 180,000,000,000 bytes including harness and native allocations. Apply the strictest limit locally and on B200. For persistent grids, split counts or per-SM workspace, clamp `FK_TARGET_SMS` to the queried device count when set and use the queried count otherwise. Derive the submitted runtime architecture from the actual device.
- Read the card, checked-in seed, `prior/` metadata, documented `hw_kb/` entries and public material. Reuse local implementation code only where the license permits it. The contents of any protected oracle are off-limits to the student. Keep kernel bodies and copied online code out of the milestone, KB and probes. Reject copied implementation bodies or harness/integrity modifications.
- For an INFEASIBLE ruling, supply a metric-by-metric comparison with the reference. A driver stop requires meta diagnosis `cause_class: INFEASIBLE`, reachability `BLOCKED`, and `floor_opt > target × 1.20` [ESTIMATE, policy margin].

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

- [ESTIMATE, fixed card inputs and judge settings from `eval/leaderboard/problem.json` and `eval/leaderboard.py`] `H = 2048`, `ε = 1e-6`, `atol = rtol = 1e-2`, required matched ratio `0.99`. The workload table lists batch sizes and derives the expected dispatch from the seed for contiguous, allocator-aligned card tensors.
- [MEASURED, official B200, `prior/B200_CAMPAIGN.json`] Control submission **106629** scored **0.677491** and timed **7/7** workloads. `kernel.py` and `prior/submission.py` match its recorded source SHA-256 (`f21be2479b207d02f46262624afc51df8db7e4398949a189fb655c0ca0b31b53`). Submission **106672** reported **0.574485** with **6/7** timed and `RUNTIME_ERROR` on **b8b3dda7-8959-4a11-bd6a-59863bc6fffc**. The available seed is the control for this workload.

| Card workload | Batch `B` | Expected branch | Expected grid | Warps/CTA |
| --- | ---: | --- | --- | ---: |
| `wl0` [ESTIMATE, card and seed] | 6 | Row | `(6, 4)` | 8 |
| `wl1` [ESTIMATE, card and seed] | 1 | Row | `(1, 4)` | 8 |
| `wl2` [ESTIMATE, card and seed] | 34 | Row | `(34, 4)` | 4 |
| `wl3` [ESTIMATE, card and seed] | 79 | Row | `(79, 2)` | 4 |
| `wl4` [ESTIMATE, card and seed] | 16254 | Aligned stream, full tiles | `(8127,)` | 8 |
| `wl5` [ESTIMATE, card and seed] | 12383 | Aligned stream, guarded tail | `(6192,)` | 8 |
| `wl6` [ESTIMATE, card and seed] | 64 | Row | `(64, 2)` | 4 |

- [ESTIMATE, seed dispatch] For contiguous tensors, the row regime upper bounds are `B ≤ 6`, `B ≤ 34`, and `B ≤ 79` with the shard and warp counts shown above. The default stride-aware route uses one output shard and four warps. The stream regime uses two rows per CTA and eight warps when `B > 79`, all operands are contiguous and their pointers are 32-byte aligned, and the runtime capability qualifies. The starting stage count is one in both routes.
- [ESTIMATE, `wl1` card shapes and contiguous layout] The focused input and output are BF16 `(1, 2048)` and the weight is BF16 `(2048,)`. For dense allocations expect input/output strides `(2048, 1)` and weight stride `(1,)`. Record actual strides and `data_ptr mod 32` for each tensor. Any pointer remainder must be handled by the selected route under its own load/store assumptions.
