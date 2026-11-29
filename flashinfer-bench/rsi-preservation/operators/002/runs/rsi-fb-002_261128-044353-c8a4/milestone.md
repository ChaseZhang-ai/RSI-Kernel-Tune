# rsi-fb-002 milestone

## 0. Problem statement and target

- **Operator** — FlashInfer-track fused add and row-wise RMS normalization. Benchmark the frozen workload group in `eval/leaderboard/problem.json`. The definition in that card is the numerical reference, and `eval/leaderboard.py` is the evaluation entry point.
- **Timing reference** — [MEASURED] `arch_baseline.json` records the official B200 SOL-ExecBench scoring baseline `T_b` at **0.030277095360309616 ms**, the group geometric mean in the `cupti_kernel_span` device window. Use the timing boundary in `window.toml`. The task pins the stop threshold below in the same window. This is approximately 12.29× the measured reference by division [ESTIMATE].

target_ms: 0.002464496
target_window: device

- **B200 score** — [MEASURED] Submission **106240** scored **0.840895** with **14/14** timed and is the full-coverage control. Submission **104625** sets the campaign target at **0.975342**. These are official B200 SOL readings from `prior/baseline-b200.json` and serve as score comparisons.
- **Hardware envelope** — [ESTIMATE] Use the B200 specifications in `prior/HARDWARE.md` as ceilings. Grading targets SM100/SM100a with 148 SMs. GB300 builds use the device's SM103 target for local correctness and diagnostics. Cap any grid heuristic, split count or workspace scaled to the SM count at the lesser of the queried count and `FK_TARGET_SMS` when set. Use the queried count when the override is absent. Model B200 capacity as 1.0 for the actual operation and datatype.
- **Resource budget** — [ESTIMATE] By the same hardware policy, enforce 48 KiB default or 227 KiB opt-in shared memory per CTA and 228 KiB per SM, 65,536 32-bit registers per SM and 255 registers per thread, 64 warps, 2,048 threads and 32 CTAs per SM, and up to 1,024 threads per CTA. Apply the tightest limit after allocation rounding and concurrent residency. The portable cluster ceiling is 8 CTAs. Use at most 16 only with explicit SM100 support and opt-in. The TMEM ceiling is 512 columns per SM with allocation granularity and simultaneous use accounted for. Keep harness, tensors and all allocations within 180,000,000,000 bytes of HBM, including native allocations and runtime headroom.

## 1. Problem contract (Math Spec)

- The destination-passing entry point is `run(hidden_states, residual, weight, output)`. Hidden states, residual and output are BF16 matrices with logical shape `[B, H]`. Weight is a BF16 vector of length `H` broadcast over rows. The entry point reads the inputs and writes the supplied output. Supported strided tensors retain their logical indexing.
- For row `i` and column `j`, let `x[i,j] = fp32(hidden_states[i,j]) + fp32(residual[i,j])`. Compute the FP32 row statistic `m[i] = sum_j(x[i,j]^2) / H` and the scale `s[i] = rsqrt(m[i] + epsilon)`. The result is `bf16((x[i,j] * s[i]) * fp32(weight[j]))` with FP32 operations before the final cast. The card fixes epsilon [ESTIMATE, definition constant] at `1e-5`.

## 2. Decision DAG + phase order

| Phase | Goal | Decision | Closing gate |
| --- | --- | --- | --- |
| M0 | Bring up the proven control and identify how the official runtime failures can be reproduced | D0.1, root | M0-gate |

## 3. Decision details

### M0 — Full-coverage control and runtime failure replay

#### D0.1 Establish the control and replay the archived failures

- **Action** — Keep the supplied full-pass seed as the runnable control and replay each reported failure against it from the exact archived submission at the corresponding official workload.
- **Purpose** — Establish a first runnable lineage and distinguish a target build or runtime error from numerical mismatch before pursuing a speed variant.
- **Trigger condition** — The lineage has no student measurement and the latest completed B200 trial and strongest incomplete B200 trial each report a runtime error. Use the source hashes and workload UUIDs in the Worked Example.
- **Cost** — Separate cold processes and target builds for the exact dispatch specializations, synchronized GB300 launch checks, and a full frozen-card smoke for the control. Diagnostic runs stay outside the timed evaluation. Check compiled resource metadata against the B200 limits when available.
- **Depends on** — None.
- **Verification** — [VERIFY: correctness] Require an executed probe for the dispatch and launch checks and the frozen-card correctness result for the delivered control.

**Algorithm and resource-topology contract**

- Retain the control's one fused device kernel per nonempty call, FP32 row statistic and BF16 destination write. The aligned path gives each CTA a disjoint output slice of a row. When multiple CTAs own slices of a row, each CTA computes the full-row statistic independently. This trades extra reads and arithmetic for independent CTA launches. Use the control's stride-aware path when its dense-input predicate fails.
- Source-derived control topology [ESTIMATE, `prior/submission.py`]. The aligned path keeps the summed elements and row statistics live locally through normalization, with CTA-local shared scratch for the warp partials from the reduction through the fold. Warp leaders write FP32 partials and the CTA reads them after its local rendezvous. There is no inter-CTA workspace or intermediate output ABI. The stride-aware path uses the compiled Triton row reduction. The worked example gives the control's launch dimensions, access widths and explicit scratch budget. A launch trace with extra kernels or mismatched ownership falsifies the topology check.
- **Intermediate consumption-path ledger** — None. The BF16 I/O and FP32 add, reduction and scaling use no MMA intermediate, INT4 path or NVFP4 path.
- [SYNC: none] There is no cross-role supply handoff. The aligned path's rendezvous is local to the row reduction.
- [GATHER: none] Tensor addresses use affine row and column indexing.
- [PHASE: none] There are no same-role MMA consumer warpgroups.

**Replay procedure**

1. Verify the archived source hashes against `prior/B200_CAMPAIGN.json` and use each archive's entry point and packaging metadata. For each failed UUID, replay the control and the corresponding archive with the same frozen-card workload setup. Record the exact source hash, toolchain versions, target, tensor shapes, dtypes, devices, strides and pointer alignment for both inputs, the weight and the DPS output. Record the actual dispatch, specialization, launch geometry and stream. Record unavailable grader-side settings as unknown.
2. Cross-compile the selected specializations for SM100 with the real signatures, constants and launch options. Record compiler and assembler outcomes and available metadata. Use separate SM103 builds for synchronized GB300 launch replay. In fresh processes, record the first failure or last completed stage across import, target compilation, module load, dispatch or enqueue, stream synchronization, and the subsequent correctness or timed-harness phase if reached. Run the frozen workload setup first and vary alignment or stride independently in diagnostic cases when needed. If the GPU worker cannot see the spool, stage only the hash-verified archives as read-only diagnostic inputs outside the candidate package.
3. Capture logs even if both GB300 launches succeed. A local pass establishes local completion only. Where the official failure remains unreproduced, record what was ruled out locally and mark the B200 failing stage unknown. Change a candidate's dispatch only on evidence from the replay. Any repair dispatch uses input properties and runtime prerequisites, never workload UUIDs.

#### M0-gate — Gate checklist

- [ ] **Prerequisite** — The delivered tree holds a passing whole-machine smoke certificate. Every control dispatch used by the frozen workload group lowers and completes a synchronized launch. Exercise the stride-aware route separately when the group does not select it. Use SM100 cross-build evidence and SM103 GPU launch evidence for their respective checks.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — A probe of the delivered control observes exactly one device kernel per nonempty call and zero launch or synchronization failures [ESTIMATE, fused topology in `prior/submission.py` and full-coverage control evidence]. Use recorded runtime launch activity to check that the dense and stride-aware fixtures take the expected dispatch. Attach the replay record for both official failure cases, with the SM100 build outcome and synchronized launch stage evidence or an explicit unreproduced result.
- [ ] **Correctness** [VERIFY: correctness] — The delivered tree passes the frozen-card correctness judge over the full workload group under §5.

**Gate rulings.** Record PASS on one line with the measured job or probe evidence. Remove an intrinsically inapplicable line as N/A only when its inapplicability surfaces at runtime. DEFERRED requires measured reference reachability in the same resource envelope, measured local non-response with a mechanism explanation, and a named later gate and lever that can falsify the explanation. Correctness and structural completion are rigid. M0 is the only phase here, so any applicable line must pass or be taken through the INFEASIBLE rule in §6.

**Advisory profiling.** The supplied timing reference has no NCU signature. Use the source-derived launch predicate and the executed probe for mechanism verification. The seed-only GB300 preflight in the diagnosis is local profiling evidence.

## 4. Known dead ends

The current student trajectory has no measured iterations. The official runtime errors in the Worked Example are replay inputs whose failing stages are unresolved.

## 5. Global correctness / performance gate

- **Numerical judge** — Use the frozen SOL-ExecBench correctness checks in `eval/leaderboard.py`, including nonfinite and all-zero-output sanity checks and the card's workload-specific tolerances. [ESTIMATE, card evaluator defaults] Require a matched ratio of at least 0.99 at `|out - ref| <= 1e-2 + 1e-2 * |ref|` where the workload supplies no override.
- **Coverage and promotion** — A speed variant qualifies only with **14/14** correct and timed workloads on official B200 [MEASURED, complete-group coverage of control 106240]. Rank qualifying variants by official B200 SOL and retain the strongest confirmed full-coverage artifact. Use GB300 results for correctness and diagnostics.
- **Timing** — Evaluate the full-group geometric mean in the unchanged device window against the run threshold in §0. M0 closes on smoke, mechanism and correctness checks. Its timing is diagnostic.

## 6. Rules

- **Delivery** — Substeps use build self-checks. Submit M0-gate as its own row. During build, file substep commits as NEUTRAL with probe evidence. After correctness is green, record one measurement per evaluated commit and revert clear regressions beyond noise, subject to the ledger rule for declared companion groups. For a bundle, record joined decision IDs, shared budgets and knobs, and the bundle-level ruling.
- **Build failures** — Introduce high-risk launch mechanisms singly with a smoke check after each. If the same multi-decision bundle fails whole-machine twice, unbundle it and use the failure-triggered temporary form only where needed. Record any temporary form with the placeholder ledger and restore it before gate closure.
- **Evidence** — Mark measured readings with their job, probe or official submission and write the assumption or derivation for estimates. Keep the original inputs, workload coverage, correctness checks and timed window.
- **Source boundary** — Read the card, `prior/`, the exact replay artifacts below, and the target architecture's KB. Reuse permitted starting code under its license and preserve attribution. Public sources may inform mechanism descriptions. Copying code from online sources, using an optimized oracle body, or embedding a kernel body here fails the L0 and provenance checks.
- **INFEASIBLE** — Compare failed metrics with the reference under the same window and hardware envelope. Follow the meta diagnosis channel for an INFEASIBLE stop and supply a measured reachability counter-proof under the policy. A failed local attempt is diagnostic evidence.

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

- [ESTIMATE, frozen card dimensions] `H=4096` with BF16 inputs and output. In card order from wl0 through wl13, the batch sizes are `7, 1, 34, 170, 14418, 11832, 64, 16, 10827, 8804, 63, 79, 14509, 15`.
- [ESTIMATE, control source configuration] The seed selects the dense path for contiguous tensors when all four pointers are 32-byte aligned. With inclusive batch cutoffs of 16 and 170, the dense control uses 4 CTAs per row with 256 threads per CTA, then 2 CTAs per row with 256 threads per CTA, then 1 CTA per row with 128 threads. The vector access widths are 16, 16 and 8 BF16 values, respectively. Dense shared scratch is one FP32 partial per warp, or 32, 32 and 16 bytes per CTA by calculation. The stride-aware route uses 1 CTA per row and 4 warps with the actual tensor strides.
- The replay archives are `submission.py` and `solution.json` under `/home/dc/RSI/.fleet/rsi/spool/002/<sha256>/`. The control is the existing `prior/submission.py` with SHA-256 `c6ed164c7847f4451b420d5ea346b31ca954dc5f3231b833f1d020126d45d837`.

| Replay order | Official B200 result and fixture | Exact archive SHA-256 | Aligned contiguous route from source [ESTIMATE] |
| --- | --- | --- | --- |
| Latest completed | [MEASURED, submission 107844] SOL 0.732161, 13/14 timed. `RUNTIME_ERROR` on wl3, `788c4d95-4e75-49c4-bf79-a00594161842`, BF16 `[170, 4096]` per card. | `7513e8bf7b8ec5d5e42bd9da5c1214b60faac1523297a96ac6d8710d9cfa0e07` | With all four pointers aligned to 16 bytes, the archive selects one dense row per CTA, 4 warps, 1 stage. The seed control on its dense path selects 2 slices per row. |
| Strongest incomplete | [MEASURED, submission 107464] SOL 0.739104, 13/14 timed. `RUNTIME_ERROR` on wl0, `9f5150a0-744c-4699-a970-f15b0ea14a38`, BF16 `[7, 4096]` per card. | `d6336e412af374b2b1eb371622673f3f852432bfae92ffd05677d828b8cb79bc` | With all four pointers aligned to 32 bytes, the archive selects 4 output slices per row with 8 warps per CTA and 1 stage. The seed control on its dense path also selects 4 slices per row. |

The official failure records have empty detail fields. The archived source routes are conditional predictions for the stated inputs. The replay must supply actual dispatch and stage evidence.
