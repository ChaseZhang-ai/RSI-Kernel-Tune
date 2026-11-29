# rsi-fb-002 milestone

## 0. Problem statement and target

- Operator — fused residual addition and RMS normalization across each hidden row, followed by elementwise weighting. The frozen workload group is listed in the Worked Example.
- Architecture reference — [MEASURED] `arch_baseline.json` records the SOL-ExecBench board baseline $T_b$ at **0.030277095 ms** on B200, using the group geometric mean of the `cupti_kernel_span` device window. `eval/bench.py` and `eval/leaderboard.py` supply the evaluation path. The definition in `eval/leaderboard/problem.json` supplies the numerical golden.
- Architecture evidence — `loop.toml` disables NCU and the baseline has no NCU signature. The launch design comes from the supplied `prior/submission.py`. Its transfer into Triton is [ESTIMATE] until checked on the GPU.
- Hardware — local GB300 (SM103) and graded B200 (SM100). Query device capability and SM count for device-sensitive implementation choices. Use local readings for development and the pinned B200 stack for official qualification.
- Equivalence judge — the governor ledger supplies the converted target for the same device window. The implied ratio is about **12.2853** from the [MEASURED] reference latency divided by the ledger target.

target_ms: 0.002464496
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Type and layout |
|---|---|---|
| `hidden_states`, `residual` | `[B, H]` each | BF16 with rows indexed by batch and columns by hidden feature |
| `weight` | `[H]` | BF16 feature vector shared across rows |
| `output` | `[B, H]` | BF16 caller-allocated destination |

- Entry point — `run(hidden_states, residual, weight, output)` writes the destination and preserves the inputs. Honor tensor strides on the general layout path. An empty batch returns without a launch.
- Let $x_{b,j}=\operatorname{fp32}(\mathrm{hidden\_states}_{b,j})+\operatorname{fp32}(\mathrm{residual}_{b,j})$ and $m_b=H^{-1}\sum_j x_{b,j}^2$. The destination is the BF16 rounding of $(x_{b,j}\,(m_b+\epsilon)^{-1/2})\operatorname{fp32}(\mathrm{weight}_j)$.
- The sum, row statistic, scale and weighting use FP32 before the final conversion. The fixed $H$ and $\epsilon$ are in the Worked Example.

## 2. Decision DAG + phase order

| Phase | Decision order | Delivery | Closing gate |
|---|---|---|---|
| M0 | `D0.1` | Runnable Triton fused row reduction with disjoint output ownership and no inter-kernel intermediate | `M0-gate` |

## 3. Decision details

### D0.1 Fused row reduction and output ownership

- **Action** — Implement a single Triton launch in which each program computes a full-row RMS and writes its assigned slice of that row.
- **Purpose** — Keep the add, reduction and weighted output in one device launch. Across small batches, output partitioning exposes parallelism even when the row count is low. Across large batches, a full row per program avoids redundant input work.
- **Trigger condition** — Execute on the initial build. For nonempty dense, aligned calls select the partition count $P$ and warps per program from the Worked Example using the batch thresholds. For the general stride or alignment case use one complete row per program.
- **Cost** — [ESTIMATE] For batch $B$, the dense grid has $BP$ programs, with $P$ times the logical hidden and residual reads and reduction work of the unpartitioned path. Weight loads and output writes each cover one row's worth of elements across the programs assigned to that row.
- **Depends on** — None.

[VERIFY: correctness] Check the writable output, precision and layout contract through the frozen evaluator and the branch-specific correctness check at M0.

[SYNC: none] All warps participate in a CTA-local reduction, with no dedicated supply role or inter-CTA handoff. [GATHER: none] Global addresses are determined by the logical row, column and tensor strides. [PHASE: none] There are no independently scheduled consumer warpgroups.

| Topology contract | Decision and basis |
|---|---|
| Algorithm and intermediate ABI | The prior's full-row reduction supplies the design. Each program derives its own scalar row scale from both inputs. Its output columns are exclusive to that program. The intermediate consumption-path ledger has no MMA-to-MMA rows and there is no cross-kernel workspace. |
| Reduction and storage | Use the compiler's CTA-local FP32 reduction, with intra-warp exchange and compiler-managed warp-partial scratch as needed. The prior uses CTA-local warp partials. There are no explicit staging buffers or MMA atoms. |
| Issue order and residency | Read the two input streams for the row statistic before scaling the output. Keep the scale and the owned output data on chip through the write. The [ESTIMATE] logical live-set envelope is one row of FP32 sums during the statistic and one owned output slice plus the scale in the epilogue, with weight and arithmetic temporaries. Compiler register allocation is free. |

### M0 Gate

- [ ] Whole-machine smoke certificate first. Obtain a GPU `PROBE PASS max_diff=n/a` on the delivery tree by calling the frozen entry point at the real workload shapes and synchronizing each launch. Cover every dense dispatch regime and the general layout route. Save the probe job ID before submitting `M0-gate`.
- [ ] [VERIFY: correctness] Pass the frozen evaluator on the complete workload group. Also check a noncontiguous or misaligned input and destination against the definition in a GPU probe, with a recorded per-output comparison and unchanged inputs.
- [ ] Mechanism-verification line — [ESTIMATE] Each nonempty call produces exactly one GPU kernel event. Output ownership implies $BP$ CTAs in the dense regimes and $B$ CTAs on the general layout route. Block size must match the declared warp count times the device warp width. In a GPU probe, warm the public entry point, then record a launch trace for a call in each regime with setup outside the capture. Report observed kernel count, grid size and block size and attach the `PROBE PASS` job. An extra kernel or a mismatched launch footprint falsifies the topology even if correctness and latency are acceptable.

Submit `M0-gate` as its own row. Collect the complete device-window timing for §5. M0 closes on correctness and architecture conformance.

| Per-line ruling | Required record |
|---|---|
| PASS | Record the observed result in one line with `[MEASURED, job N]`. |
| N/A | Remove a line only when runtime evidence reveals structural inapplicability. |
| DEFERRED | Require measured reference reachability in the same resource envelope, measured lack of response to local levers with a mechanism explanation, and a named later gate with a falsifiable receiving decision. Correctness and structural completion are rigid. The last gate must settle every deferred line. |
| INFEASIBLE | Provide the metric-by-metric reference comparison and follow §6. |

## 4. Known dead ends

| Decision | Evidence |
|---|---|
| None | The student status ledger is empty. |

## 5. Global correctness / performance gate

| Signal | Criterion |
|---|---|
| Correctness | PASS on every frozen workload under the SOL-ExecBench judge. The configured default elementwise bound is `abs_error <= atol + rtol * abs(reference)` with `atol = rtol = 1e-2` and a matched fraction of at least `0.99` per output, from `eval/leaderboard.py`. Apply the evaluator's finite-value and nonzero-reference checks. |
| Architecture health | Apply the M0 mechanism check. Inspect per-workload readings for missing timing activities and launch footprint mismatches. Check dispatch and slice ownership if the launch probe misses. |
| Performance | Record the geometric mean of the complete group in the `cupti_kernel_span` device window. The driver compares it with §0's target using the [MEASURED] B200 board reference for context. |

## 6. Rules

- Delivery granularity — choose build commit granularity within the DAG. Build-phase sub-steps use compile and GPU probe self-checks and are recorded as NEUTRAL until the first correctness PASS. After green, each new delivered tree gets one whole-machine evaluation. Keep regressions beyond noise out of the foundation. Record shared budgets and knobs in any bundled change, join decision IDs with `+`, and attribute a reverted bundle to the composite ID. Submit each gate in its own row.
- Build failure handling — smoke any new launch-risk mechanism individually. If the same bundle fails whole-machine evaluation twice, unbundle before retrying. Any temporary fallback taken on that trigger must be recorded with `[PLACEHOLDER: <decision> → <real form>]` and cleared with `[RESTORED: <decision>]` before gate closure.
- Evidence — mark GPU readings `[MEASURED, job N]` with their actual source. Mark derived expectations `[ESTIMATE]` with their basis. Frozen card constants and evaluator settings are quoted as specification values.
- Source boundary — allowed reads include this milestone, the working `kernel.py`, the frozen evaluator and card, the configured Triton hardware KB, installed DSL sources, and the supplied `prior/` files. Reuse prior code only where the license covers the code taken. Public material can inform mechanisms in original wording and requires GPU certification before reuse in a KB entry. Reject copied online code in milestones, KB entries and probes. Reject use of a withheld oracle, its equivalent upstream source or other branches to reconstruct it. Reject any kernel implementation body in this milestone.
- INFEASIBLE — require a metric-by-metric reference comparison and a measured reachability counter-proof through the driver's diagnosis. A reference that meets the line with the same resources rules out declaring the line infeasible. The driver owns the stop decision.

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

Frozen definition in `eval/leaderboard/problem.json` — $H=4096$ and $\epsilon=10^{-5}$.

| Workload | Batch $B$ | Workload | Batch $B$ |
|---|---:|---|---:|
| wl0 | 7 | wl7 | 16 |
| wl1 | 1 | wl8 | 10827 |
| wl2 | 34 | wl9 | 8804 |
| wl3 | 170 | wl10 | 63 |
| wl4 | 14418 | wl11 | 79 |
| wl5 | 11832 | wl12 | 14509 |
| wl6 | 64 | wl13 | 15 |

Dispatch parameters from `prior/submission.py`. [ESTIMATE] Their Triton transfer is the M0 construction contract. Dense dispatch requires contiguous tensors and 32-byte-aligned pointers for all inputs and the output.

| Regime | Partition count $P$ | Output columns per CTA | Warps per CTA |
|---|---:|---:|---:|
| Dense, $B\leq16$ | 4 | 1024 | 8 |
| Dense, $16<B\leq170$ | 2 | 2048 | 8 |
| Dense, $B>170$ | 1 | 4096 | 4 |
| General strides or alignment | 1 | 4096 | 4 |
