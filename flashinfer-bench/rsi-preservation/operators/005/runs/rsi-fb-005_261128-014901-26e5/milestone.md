# rsi-fb-005 milestone

## 0. Problem statement and target

- Compute the card's dense FP16 GEMM for the frozen workload group in the Worked Example. The eager `torch.matmul(A, B.T)` in `eval/leaderboard/problem.json` is the correctness reference. `gpu_entry.sh` runs `eval/bench.py` for correctness and timing. [Workload card](eval/leaderboard/problem.json)
- [MEASURED, official B200 board] The scoring reference `T_b` is 0.014949060133160351 ms, the full-group device-time geometric mean. [ESTIMATE, target divided by reference] The RSI threshold is 9.456% of that time in the same device window. It is derived from the card's measured `T_SOL` values. The card times one call per sample with a cold-L2 CUPTI kernel span. [Architecture baseline](arch_baseline.json) · [Window contract](window.toml)
- [MEASURED, official B200 campaign] The leader is submission 104632 at 0.915728 SOL. Submission 106581 is the confirmed full-coverage seed at 0.669531 SOL with 17/17 workloads timed. Rank and promote candidates on official B200 with full coverage. [Campaign record](prior/B200_CAMPAIGN.json)
- **Hardware** — Grade on B200 SM100 with 148 SMs. Use GB300 SM103 for local correctness, compatibility, and diagnostics. [ESTIMATE, B200 rated limits] Use 2.25 PFLOP/s dense FP16 and 8 TB/s HBM as optimistic ceilings, from the diagnosis and repository hardware profile. Enforce the B200 resource ceilings in `prior/HARDWARE.md` on both devices, including simultaneous CTA resource use. For persistent grids, splits, and per-SM workspaces, clamp a positive `FK_TARGET_SMS` to the queried SM count and otherwise use the queried count. Derive the deployment architecture from the active device. [Hardware policy](prior/HARDWARE.md) · [Repository hardware profile](../../../../docs/target-hardware.md)

target_ms: 0.0014135234
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Dtype | Layout and role |
| --- | --- | --- | --- |
| `A` | `[M, K]` | FP16 | Input with rows indexed by `m` |
| `B` | `[N, K]` | FP16 | Input with rows indexed by `n` |
| `C` | `[M, N]` | FP16 | Caller-allocated destination with rows indexed by `m` |

- For each valid `m, n`, `C[m,n]` is the FP16 result of `sum_k A[m,k] * B[n,k]`. The card supplies contiguous inputs. Preserve the seed's stride and alignment handling, destination-passing interface `run(A, B, C)`, and input contents. An empty output has no elements to write.

## 2. Decision DAG + phase order

| Phase | Order | Deliverable |
| --- | --- | --- |
| M0 | `D0.1` → `M0-gate` | Deliver the guarded tail dispatch on the confirmed seed, then close the gate in its own row. |

The board reference supplies timing only. The architecture comparator for the launch check is the shipped source of submission 106581. Obtain a matched seed launch observation in the smoke probe because the run has no workload-matched NCU baseline for the failing branch. [Architecture baseline](arch_baseline.json) · [Seed source](prior/submission.py)

## 3. Decision details

### D0.1 Masked dispatch for a partial final row tile

- **Action** — Route a partial final row tile in the affected seed regime to the existing pointer-fed, stride-aware Triton specialization as one non-clustered launch. The selected route uses dense FP16 operands, CTA-owned FP32 accumulation over the full reduction, and a direct FP16 write to the destination. Mask out-of-range input rows to zero and suppress writes outside the valid rows. Retain the seed's dispatch priority for empty or unsupported-layout inputs and retain its other routes. [VERIFY: correctness] [Seed source](prior/submission.py)
- **Purpose** — Test whether replacing clustered execution for the partial-tile regime recovers the failed official workload. The official record has no exception detail. Treat the clustered tail as an [ESTIMATE] hypothesis and keep the confirmed seed available for comparison and rollback. [Campaign record](prior/B200_CAMPAIGN.json)
- **Trigger condition** — Apply the route only after the seed's layout and alignment check passes, within the affected clustered row regime, when the row count has a nonzero remainder modulo that regime's row tile. Start with the failure and controls in the Worked Example. Record actual shape, strides, dtype, alignment, selected kernel and the first failing stage for paired seed and candidate replays. Both recent worker-cap variants already tested the persistent scheduling mechanism. [MEASURED, official B200 submissions 107831 and 107674] [Campaign record](prior/B200_CAMPAIGN.json)
- **Cost** — The fallback removes cross-CTA partials and cluster rendezvous, giving each CTA a longer reduction and potentially fewer independent CTAs. Tail predication leaves some lanes idle. Bound the live set by one CTA-owned FP32 output tile, operand tiles for the compiler-managed stages, and address and mask temporaries. Conversion ends the accumulator's live range. There is no explicit exchange buffer or external scratch for the fallback. Check compiled SMEM, register, thread and any TMEM usage against the B200 limits before running the candidate. Use the starting launch values in the Worked Example. [ESTIMATE, seed specialization and B200 policy] [Hardware policy](prior/HARDWARE.md)
- **Depends on** — Root.

- [SYNC: none] The fallback uses compiler-managed staging within a CTA and has no explicit cross-role streaming handoff. [GATHER: none] The inputs use affine strides. [PHASE: none] The fallback has no separate scalar schedule across consumer warpgroups.

### M0-gate

- [ ] **Prerequisite — Whole-machine smoke.** Obtain a driver-recorded probe PASS on the delivered tree before submitting the gate. Start with the failing workload, then its controls, then cover every official case through `run` at its real shape. Synchronize each call and report build, launch and completion separately. Cover the full-tile dispatch boundary and existing layout guard as specified in the Worked Example.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — Use a launch probe with warmed CUDA activity for actual compute kernel identity, count and grid. Check launch metadata for cluster width. Compare the seed and delivered tree at the same eligible workload. [ESTIMATE, seed launch configuration and fallback geometry] Require one compute launch per call and a change from the seed's clustered width and grid to the single-CTA width and fallback grid in the Worked Example. Outside the trigger, the controls must follow their seed routes. Record the trace and configuration as [MEASURED, probe job] and require the probe verdict to pass. An extra launch, wrong kernel, cluster launch on an eligible shape, wrong control dispatch, or synchronization failure falsifies the delivered mechanism even if a timing is available.
- [ ] **B200 architecture conformance** [VERIFY: correctness] — Verify the same exported source lowers the selected specializations for SM100, including the fallback's dense FP16 input and FP32 accumulator path. Check compiler resource metadata and combined resident allocations against the B200 bounds. The synchronized local smoke runs on the runtime-derived SM103 build.
- [ ] **Full correctness and timing health** [VERIFY: correctness] — Require the unchanged card to pass every workload before official scoring. Require valid full-group device-window coverage for an RSI time reading. The M0 performance check catches missing or invalid kernel spans and allows any valid measured latency while the launch architecture is verified. [MEASURED, official B200 board] Compare reported times with `T_b` from §0.

| Ruling | Required evidence |
| --- | --- |
| PASS | Record the mechanism and matching [MEASURED, job] reading on one line. |
| N/A | Remove a line only when a structural inapplicability is discovered at runtime. |
| DEFERRED | Require same-envelope reference reachability, measured local nonresponse with a mechanism explanation, and a named later gate with a falsification check. Repeat all conditions at each handoff and settle at the last gate. Correctness, structural completion and locally controllable checks must be settled in this phase. |
| INFEASIBLE | Give a metric-by-metric reference comparison and use the stop procedure in §6. |

## 4. Known dead ends

- The current trajectory stopped at iteration zero before any evaluated delivery. [Run log](../../run.log)

## 5. Global correctness / performance gate

- **Correctness** — Preserve the card's output shape, FP16 dtype, output sanity, and integrity checks. The frozen SOL judge uses `abs(C - ref) <= 0.01 + 0.01 * abs(ref)` with a minimum matched ratio of `0.99` per check. These are read-only evaluator settings. [Evaluator](eval/leaderboard.py)
- **Health and ranking** — A missing workload, invalid device span, or wrong launch path requires attribution to that workload and first failing stage. Use the full-group device geomean and §0 threshold for the RSI reading. Require full official B200 timing coverage to compare with the confirmed seed for promotion. Use local timings for diagnosis only. If the same official workload fails with the verified fallback, the proposed dispatch has failed to recover coverage. Report its exact official result.

## 6. Rules

- Follow the DAG and choose delivery granularity within its dependencies. Each build substep compiles and gets a contract probe. Before first whole-machine correctness PASS, substep commits are NEUTRAL. Submit the gate as a separate row. After green, record one sourced whole-machine reading per delivery or reuse a same-tree KEEP reading for a gate-only row. Freeze the API and M0 topology at acceptance.
- Smoke each newly mounted high-risk mechanism before mounting the next. If the same bundle fails whole-machine twice in a row, unbundle it before retrying. Any temporary downgrade after that trigger follows the policy's placeholder and restoration ledger, with restoration required for closure.
- Keep the best-tree watermark within the harness noise allowance. For a multi-decision bundle, join IDs with `+` and record the shared knobs and resource budgets. Record a failed bundle under the combined ID. Use independent retries for member attribution, or record a changed precondition before repeating the bundle.
- Mark observed evidence [MEASURED] with its job or official source. Mark analytical expectations [ESTIMATE] with their derivation. Record compiler and disassembly findings as evidence.
- Read the delivered workspace `kernel.py`, `prior/`, frozen card and evaluator, and the SM100 Triton KB. Restricted reference or oracle source locations and other branches are outside the read set. Reuse source only where its license permits it. Reject copied online code, protected reference transcriptions, and kernel bodies in the milestone. Preserve the harness and its integrity checks. Hardware-interface examples belong in the KB and require GPU certification.
- Declare INFEASIBLE through meta diagnosis only after a metric-by-metric comparison and a blocked reachability counter-proof. A reference PASS in the same envelope establishes reachability. The driver stops only when `floor_opt > 1.20 × target`.

**Template B — Tightness rules for performance metric lines**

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

Frozen card dimensions are `N=256`, `K=7168`. The workload order and dimensions come from the card. [Workload card](eval/leaderboard/problem.json)

| Workloads | `M` in card order |
| --- | --- |
| `wl0`–`wl7` | 1, 32, 80, 901, 16, 15, 14, 4 |
| `wl8`–`wl16` | 14104, 11948, 63, 58, 57, 56, 55, 54, 53 |

| Check | Inputs and evidence |
| --- | --- |
| Failure first | `wl14`, `M=55`, UUID `00dcf020-d394-49fe-bec8-6071a4043eec`. [MEASURED, official B200 submission 107831] `RUNTIME_ERROR`, 0.630355 SOL, 16/17 timed. The case timed in 106581. |
| Eligible controls | `wl10`–`wl13` and `wl15`–`wl16`. [MEASURED, official B200 submission 107831] All timed. Require the guarded fallback on these shapes with contiguous inputs and proper alignment. |
| Excluded controls | `wl1` (`M=32`), `wl6` (`M=14`, timed in 107831), and a derived full-tile smoke at `M=64` follow their clustered seed routes. A stride or alignment control at `M=55` follows the seed's existing layout guard. [ESTIMATE, seed dispatch] |

- [ESTIMATE, shipped seed source] The predicate applies to `33 ≤ M ≤ 64` with `M % 32 != 0` and contiguous `A`, `B` and `C`, each with at least 32-byte pointer alignment. At `M=55` the last 32-row tile has 23 valid rows. The clustered seed uses 32×16 output tiles, a grid of `112 × 2 × 1` CTAs, 7 CTAs per cluster and 8 warps per CTA. Verify the actual launch in the paired probe. [Seed source](prior/submission.py) · [Campaign record](prior/B200_CAMPAIGN.json)
- [ESTIMATE, existing stride-aware specialization] Start the fallback at a 32×32×64 `M/N/K` tile, 4 warps and 3 compiler-managed stages. Its nonpersistent grid at `M=55` is `2 × 8 × 1` CTAs with one CTA per cluster. Unpadded FP16 operand staging accounts for 8 KiB per stage or 24 KiB at the starting depth. Check compiler padding and all other allocations against the B200 48 KiB default CTA shared-memory budget. Apply the opt-in ceiling only when the compiled launch uses supported opt-in. [Seed source](prior/submission.py) · [Hardware policy](prior/HARDWARE.md)
