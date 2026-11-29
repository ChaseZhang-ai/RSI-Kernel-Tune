# 022_rmsnorm_h512 milestone

## 0. Problem statement and target

- Compute weighted RMSNorm independently for each contiguous BF16 hidden-state row. The frozen shapes, workload identities and board timings are in the Worked Example.
- The destination-passing entry is `run(hidden_states, weight, output)`. The frozen `eval/leaderboard/problem.json` supplies the eager PyTorch FP32 correctness reference. `eval/bench.py` runs the card judge and `eval/ncu_run.py` is its profiler entry point.
- [MEASURED] The official B200 board reference is `T_b`, with device-time geomean 0.0059959335 ms in `arch_baseline.json`. The official SOL objective is to match or exceed the leader with complete workload coverage. The RSI stop line is the geometric mean of the card's frozen B200 `T_SOL` values, in the same device window as `T_b`.
- target_ms: 0.0007284171 [MEASURED] Derived from the frozen board values in `eval/leaderboard/problem.json`.
- target_window: device
- [ESTIMATE] Design ceilings from `prior/HARDWARE.md` and the card's student hardware profile. Target B200 SM100/SM100a, 148 SMs and 8 TB/s HBM. Local GB300 SM103 is for diagnostics and correctness. Base capacity models on B200 and use the stricter device or B200 limit for each resource. Shared memory is capped at 48 KiB default or 227 KiB opt-in per CTA and 228 KiB per SM. Count padded and concurrent allocations. Respect 65,536 registers per SM, 255 per thread, 64 warps, 2,048 threads and 32 CTAs per SM, and 1,024 threads per CTA. Bound clusters to 8 CTAs unless SM100 support and opt-in are established, then cap at 16. Bound concurrent TMEM to 512 columns per SM with the target allocation granularity. Keep total device allocations within 180,000,000,000 bytes, accounting for harness and native allocations with runtime headroom. For SM-scaled scheduling, clamp `FK_TARGET_SMS` to the queried count when present and otherwise use the queried count. The seed uses scalar FP32 arithmetic on BF16 data, so a tensor or four-bit peak does not enter its cost model.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Type and layout |
| --- | --- | --- |
| `hidden_states` | `(N, H)` | BF16, contiguous row-major |
| `weight` | `(H,)` | BF16, contiguous and shared across rows |
| `output` | `(N, H)` | BF16, contiguous row-major, caller-allocated |

- For row `r`, let `m[r] = sum_j(float32(hidden_states[r,j])²) / H`. The result is `output[r,j] = BF16((float32(hidden_states[r,j]) / sqrt(m[r] + ε)) * float32(weight[j]))`, with FP32 intermediate arithmetic. See the Worked Example for the card constants.
- Each row has its own statistic. The feature index selects the same weight on every row. The output covers each valid input element.

## 2. Decision DAG + phase order

| Phase | Delivery order | Goal |
| --- | --- | --- |
| M0 | D0.1 → M0-gate | Certify the verified seed architecture and full workload coverage in the frozen harness. |

- Reference anchors are the board's `T_b` timing in §0 and submission 106855 as the architecture control. `arch_baseline.json` provides timing without a reference NCU signature. The substitute launch observable is the CUDA kernel count, with the measured seed control in the Worked Example.

## 3. Decision details

### D0.1 Qualify the verified seed for full workload coverage

- Action: Establish the existing 106855 source as the runnable M0 architecture through the frozen destination-passing entry and qualify its launch path in Worked Example order. [VERIFY: correctness]
- Purpose: Restore an eligible first decision and isolate a compile or launch failure from numerical failure before a speed variant can be promoted. The verified seed is the control for the reported failures in the Worked Example.
- Trigger condition: The lineage has no evaluated decision or passing M0 gate. Identify the current source against the seed hash. Replay the latest official failing workload first, then the earlier failing workload, then the entire frozen group. For each replay use the card's own tensors and record dtype, shape, strides, pointer alignment, selected launch configuration and synchronized completion. Compile the exported source's actual BF16 specializations for SM100 and check launch and resource prerequisites. Use SM103 for local execution and capture the first compiler diagnostic or synchronized runtime error if a replay fails. The available seed establishes a control result. Root-cause attribution for the incomplete trials requires the exact corresponding source or grader diagnostic.
- Cost: [ESTIMATE] A fused launch owns each row tile from the BF16 input through the FP32 reduction and output write. Input fragments and row statistics are CTA-local, and normalization consumes the statistic before the BF16 store. The small-row regime uses CTA-local inter-warp reduction scratch. The bulk regimes use warp-local row reductions. The resource check accounts for compiler registers, reduction scratch and resident CTAs under §0. The seed grid covers the row tiles and predicates a partial final tile. Launch settings and compiler-reported shared memory are in the Worked Example. The stage value is a starting setting. [SYNC: none] [GATHER: none] [PHASE: none]
- Depends on: None. This is the DAG root. Deliver D0.1 with the new replay and smoke evidence on the seed even when the checkout already matches its source hash. Submit the gate as its own row.

### M0 Gate

- [ ] **Whole-machine smoke prerequisite.** On the delivered source, obtain a passing smoke certificate for every frozen workload, starting with the two replays in the Worked Example. Verify actual SM100 compilation, and on GB300 exercise the public entry at each real shape and synchronize successful launches before submitting `M0-gate`. The smoke tests launch behavior. The gate evaluates output values.
- [ ] **Correctness.** [VERIFY: correctness] The unscoped frozen card judge passes every workload under §5. Attach the gate job evidence and record the device-window reading against the measured board reference in §0 for diagnosis. M0 closes on correctness and architecture conformance.
- [ ] **Mechanism-verification line.** [VERIFY: ncu-direct] The CUDA launch trace in the smoke job must show the same single compute launch per call across the group as the [MEASURED] seed trace in the Worked Example. Use the trace as the direct launch-footprint substitute for NCU. Require exactly `ceil(N / rows_per_CTA)` CTAs and the seed's warp count per CTA. A mismatch falsifies the fused ownership contract and keeps the gate open.

**Per-line ruling.** Record PASS with one [MEASURED] job citation. Remove a structurally inapplicable line as N/A only when the inapplicability surfaces at runtime. DEFERRED requires a measured reference pass within the same resource envelope, measured local non-response with a mechanism explanation, and a named later gate with a falsifiable receiving decision. Correctness and structural completion are rigid. At the final structural gate, close every deferred line or rule it INFEASIBLE under §6.

## 4. Known dead ends

- The iteration-zero stop was a missing blueprint. `student/status.jsonl` has no evaluated iteration to harvest. The official runtime errors identify replay priorities in the Worked Example.

## 5. Global correctness / performance gate

- [MEASURED] The frozen SOL correctness configuration in `eval/leaderboard.py` requires a matched ratio of at least 0.99 on each comparison under `|output − ref| ≤ 0.01 + 0.01 × |ref|`, with the card's output, mutation, sanity and integrity checks. Use every workload and the card's own input protocol.
- Record the unscoped device geomean and its timing basis against `T_b` as in §0. The frozen board timing uses a destination-passing call, cold L2 and the CUPTI kernel span. Official promotion requires full B200 coverage and comparison by official B200 SOL. GB300 correctness, compiler metadata and launch traces serve as diagnostics.

## 6. Rules

- Choose delivery granularity within DAG dependencies. Build-phase deliveries get compile and probe self-checks and a NEUTRAL checkpoint. Submit each closing gate as a separate record. After green, record one reading per delivery and revert clear regressions beyond noise. Declare shared budgets and combine IDs with `+` for a bundle. Attribute a bundle's reading and any dead end to that combination. Retry a failed bundle by unbundling or by showing a changed prerequisite.
- Smoke-test each high-risk runtime mechanism on its own when mounted. If the same bundle FAILs whole-machine twice in a row, unbundle it and temporarily use a conservative form only as needed. Record `[PLACEHOLDER: <decision> → <real form>]`, restore independent mechanisms individually after green, and record `[RESTORED: <decision>]`. A coupled restoration uses a declared step package. Gate submission requires a cleared placeholder ledger.
- Freeze the signature and resource topology at M0. Use named later decisions to tune levers. Mark measurements with their source and projections with [ESTIMATE] and their derivation. Apply the B200 budgets and frozen judge to every relevant run.
- The read set includes the existing seed, frozen card, permitted `prior/` material, the matching Triton hardware KB and public material for mechanism research. Exclude the oracle and hidden grader material. Reuse local implementation code only when licensed. Reject implementation bodies in the milestone, copied online code in milestones, KB entries or probes, and changes to the frozen evaluation contract.
- An INFEASIBLE ruling needs a metric-by-metric reference comparison and a demonstrated lower bound beyond the driver's reachability threshold. Only the meta diagnosis can stop the run on that ruling.

**Tightness rules for performance metric lines**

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

- [MEASURED] Frozen card inputs in `eval/leaderboard/problem.json` specify `H = 512` and `ε = 1e-6`. The GB300 seed replay observed hidden-state/output strides `(512, 1)`, weight stride `(1,)`, and all three pointers aligned to 16 bytes for the sampled card allocations. Recheck those properties on each replay.
- [MEASURED] Official B200 submission 106855 scored 0.495198 with 8/8 timed versus the latest leader at 0.818436 (`prior/B200_CAMPAIGN.json`). Its source SHA-256 is `8433d9cfa9a887aaa0b5afee2946a2a06e0bd042f3e1cfad763942c529c5ac61`, matching the existing `kernel.py`.
- [MEASURED] Replay `wl3` first (`4b5050f5-d6ab-4b20-bb9c-409c073f4d37`, 18 rows). Submission 107618 scored 0.421557 with 7/8 timed and reported `RUNTIME_ERROR` on this case. Replay `wl2` next (`0315f2ba-9254-4de4-854e-7aafe6460edc`, 32 rows). Submission 107480 scored 0.419804 with 7/8 timed and reported `RUNTIME_ERROR` on this case. The campaign has the failing source hashes and empty error details. The exact failed sources are absent from the supplied prior.
- For isolated frozen correctness replay, set `FK_LB_WORKLOAD_SCOPE` to the workload name and run `python3 eval/bench.py --mode correctness`. Clear the scope for the full-group run and gate.
- [MEASURED] On the hash-matched seed, the GB300 frozen correctness checks passed for `wl3`, `wl2` and then the full 8/8 group. A CUDA activity trace using the frozen input builder recorded `kernel_count = 1`, the grid counts below and 128 threads per CTA on every workload. Triton 3.6.0 offline SM100 compilation produced BF16 cubins for the card's launch regimes, including the two replay workloads. These are seed controls. Obtain the smoke and gate evidence on the delivered tree.

[MEASURED] `T_b` and `T_SOL` are the frozen board card values. Batch sizes are frozen card inputs. Grid sizes are from the GB300 launch trace, and dynamic shared memory is from the seed SM100 compiler report.

| Workload | Rows | `T_b` (ms) | `T_SOL` (ms) | Grid CTAs | Dynamic SMEM (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `wl0` | 7 | 0.003712 | 0.0004 | 7 | 16 |
| `wl1` | 1 | 0.0040635 | 0.0004 | 1 | 16 |
| `wl2` | 32 | 0.003696 | 0.0004 | 32 | 16 |
| `wl3` | 18 | 0.003680 | 0.0004 | 18 | 16 |
| `wl4` | 539 | 0.003920 | 0.0005 | 135 | 0 |
| `wl5` | 14521 | 0.025248 | 0.0043 | 1816 | 0 |
| `wl6` | 11949 | 0.021248 | 0.0036 | 1494 | 0 |
| `wl7` | 64 | 0.003872 | 0.0004 | 64 | 16 |

[ESTIMATE] Seed parameter transcription from `kernel.py`. The grid is derived from this mapping. Pipeline stages are a starting value.

| Batch regime | Rows per CTA | Warps per CTA | Starting stages |
| --- | ---: | ---: | ---: |
| `N ≤ 64` | 1 | 4 | 1 |
| `64 < N ≤ 1024` | 4 | 4 | 1 |
| `N > 1024` | 8 | 4 | 1 |
