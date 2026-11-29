# Fused Add + RMSNorm milestone

## 0. Problem statement and target

- Compute residual addition and weighted row RMS normalization over the frozen workload group in `eval/leaderboard/problem.json`. Shape values and workload order are in the Worked Example.
- [MEASURED] The B200 SOL-ExecBench scoring reference is the board's `T_b` from `arch_baseline.json`, with a device-window geometric mean of **0.0062792267 ms**. The target is about 22.33% of that measured reference, using the configured threshold in `task/task.toml` and `student/governor_ledger.jsonl`.
- The frozen definition's FP32 eager reference is the correctness judge. Use `eval/bench.py --mode all` through the GPU job for the closing evaluation. The card's device basis is the CUPTI kernel span per call. Record the separate end-to-end reading when the card supplies it.
- Develop on GB300 (SM103, 152 SMs) and validate for official B200 (SM100/SM100a, 148 SMs) per `prior/HARDWARE.md`. [MEASURED, job 1795756978] Local clocks read 1500 MHz graphics and 3996 MHz memory. The target hardware profile lists 8 TB/s peak memory bandwidth and 5 PFLOPS dense FP8 tensor throughput for B200. The frozen math requires zero MMA FLOPs. Use the queried device capability for runtime compilation and the pinned B200 stack for board validation.

target_ms: 0.0014023456
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype and layout |
|---|---|---|
| `hidden_states`, `residual` | `[B, H]` | BF16, contiguous rows |
| `weight` | `[H]` | BF16, contiguous and shared by all rows |
| `output` | `[B, H]` | BF16, contiguous rows, caller-allocated |

- Interface: `run(hidden_states, residual, weight, output)` writes `output` in place and preserves all inputs. There is no residual output.
- For row \(b\) and column \(j\), let \(x_{bj}=\operatorname{fp32}(\mathrm{hidden\_states}_{bj})+\operatorname{fp32}(\mathrm{residual}_{bj})\). The row's squared RMS is \(q_b=\frac{1}{H}\sum_{j=0}^{H-1}x_{bj}^2\).
- The result is \(\operatorname{bf16}\big((x_{bj}/\sqrt{q_b+\varepsilon})\,\operatorname{fp32}(\mathrm{weight}_j)\big)\). Addition, the statistic, and weighting use FP32 before the final BF16 conversion. The fixed epsilon is in the Worked Example.

## 2. Decision DAG + phase order

- **M0 — First runnable Triton foundation**. Deliver `D0.1` and then submit its separate `M0-gate` row. Fusion and row ownership are settled together because the row statistic and the output share the same live add result.
- The board reference has group timing and an empty NCU record. [MEASURED, job 1795756978] The supplied starter preflight provides a local launch-footprint comparison for the representative workload. The sampled calls each issued a single kernel with zero tensor-pipe activity. The starter's grid is recorded in the Worked Example.

## 3. Decision details

### D0.1 — Fused Triton row kernel

- **Action** — Use the supplied starter's portable Triton row design as the sole implementation behind the frozen entry point in `kernel.py`, with one full row owned by each CTA.
- **Purpose** — Deliver the destination-passing contract in one device launch and keep the additive intermediate local through the statistic and the row write.
- **Trigger condition** — This is the entry decision on an empty student ledger. Each workload consists of independent rows that fit the full-row tile.
- **Cost** — The FP32 add result stays live through the CTA's reduction, and inter-warp partials may use compiler-managed shared scratch. A grid with fewer rows than SMs can leave SMs idle.
- **Depends on** — None.

| M0 topology item | Contract |
|---|---|
| Ownership and layout | CTA owns one row across all hidden columns. Launch one CTA per row on the caller's current stream. All warps share the row work. Starting width is in the Worked Example. [VERIFY: ncu-direct] |
| Live intermediates and precision | Per-lane FP32 add values are row-local through the reduction. The row scale and the broadcast-by-column weight feed the BF16 output. External intermediate ABI is empty. [VERIFY: correctness] |
| Shared exchange | Any shared scratch is limited to compiler-managed intra-CTA reduction partials, owned by the CTA for the reduction lifetime. Triton determines the access atoms and register allocation. |
| Intermediate consumption-path ledger | No MMA producer or consumer. The only potential shared exchange is the reduction scratch above. |
| Handoff and feed | [SYNC: none] Warps participate in the same row reduction. [GATHER: none] All input addresses are affine in row or column. [PHASE: none] One CTA consumer team owns the row. |

### M0 Gate — `M0-gate`

- [ ] **Entry prerequisite — whole-machine smoke.** Submit a GPU probe from `notes/` that calls the delivered `run` for each frozen shape and synchronizes each launch. Capture a passing nonnumeric verdict (`PROBE PASS max_diff=n/a`) for the delivered tree. Collect the launch footprint below on the representative workload in that probe.
- [ ] **Correctness and timing** [VERIFY: correctness]. Obtain the card's full-group correctness PASS, and record the device-window geometric mean and its ratio to the measured board reference. First-runnable acceptance uses correctness and topology, with timing recorded for subsequent comparisons.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct]. Count exactly one device kernel for one warmed `run` call on the representative workload, with the CTA block width and candidate grid from the Worked Example. [MEASURED, job 1795756978] The starter preflight shows one kernel per call and the same block width. [ESTIMATE] The candidate must preserve the one-launch footprint and use the grid specified by its one-row ownership. Use the GPU probe's CUDA activity trace (e.g. PyTorch profiler's CUDA kernel events with grid and block metadata) as the observable when automatic NCU collection is disabled. Trace the call after setup and warm-up, with synchronization before reading the result. Extra launches or a grid mismatch require fixing the entry path or row mapping before closure.

| Gate ruling | Evidence and disposition |
|---|---|
| PASS | Record one line with the check, `[MEASURED, job N]`, and the observed result. |
| DEFERRED | A deferrable metric requires all three conditions: a reference reading within the same resource envelope, measured local attempts with no response plus an explanation, and a named later gate with a controlling change. Falsify the deferral if that change lands and the metric still misses. M0 has no receiving milestone in this version. |
| INFEASIBLE | Provide metric-by-metric evidence and use the diagnosis route in §6 if its reachability condition holds. Close or rule on every deferred line by the final structural gate. |
| N/A | Remove a check whose structural inapplicability is established at runtime. |

## 4. Known dead ends

- The existing run exhausted before its first evaluation. The student ledger contains no measured dead ends.

## 5. Global correctness / performance gate

| Signal | Criterion and response |
|---|---|
| Correctness | Every frozen workload must pass the card's shape, dtype, sanity, and numeric checks. The card's fixed defaults in `eval/leaderboard.py` require at least 0.99 of elements within `1e-2 + 1e-2 × abs(ref)` for each output and round. Diagnose failures using output ownership, the FP32 add and accumulation, epsilon placement, and the final BF16 conversion. |
| Launch footprint | Use the M0 mechanism line. On a miss, check the dispatched entry and row grid. A correctness PASS leaves this check binding. |
| Timing | Use the full group and the device window declared in §0. Compare like timing bases and report any basis mismatch. Local GB300 results establish local comparisons. Official B200 validation establishes board performance. |

## 6. Rules

- Deliver any number of dependency-respecting decisions per commit. Submit the closing gate as its own ledger row. Before the lineage turns green, build submissions use compile and probe self-checks and may be recorded as NEUTRAL. After green, measure each code commit once and reuse the same tree's last KEEP reading for a notes-only gate report. A qualifying `[CLOSES: M0-gate]` delivery may file a separate gate row from that same reading after green.
- Smoke-test each newly mounted high-risk runtime mechanism separately. If the same bundle FAILs twice in a row, unbundle it and rerun the smoke for each isolated mechanism. For a temporary form, record `[PLACEHOLDER: <decision> → <required form>]` and clear it with `[RESTORED: <decision>]` before gate closure.
- Revert clear regressions outside measurement noise. [ESTIMATE] Treat differences within about ±1% as noise. For a bundle, join its decision IDs with `+`, declare the shared resource budgets and knobs, and attribute its verdict and any dead-end entry to the composite ID. Attribute individual effects through separate measurements.
- Mark observations `[MEASURED]` with the job or artifact and untested predictions `[ESTIMATE]`. Freeze the destination-passing signature and M0 topology on PASS.
- Read the student's `kernel.py`, the frozen card under `eval/`, `window.toml`, permitted `prior/` files, and `hw_kb/`. The supplied starter's source declares Apache-2.0. Preserve applicable notices on reuse. Oracle or reference implementation trees identified by `ref_source_paths`, teacher-only trees, and other solutions outside the supplied prior are forbidden. Public documentation may inform original work under the harness rules. The harness blocks forbidden source access and rejects frozen-card edits. Keep implementation bodies out of the milestone and online code out of the milestone, KB, and probes.
- Before proposing INFEASIBLE, compare against the reference metric by metric. Use `cause_class: INFEASIBLE` only if reachability is BLOCKED and `floor_opt > target × 1.20`. A reference meeting the metric within the same resource envelope supports local repair or an evidenced deferral.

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

- Fixed values from `eval/leaderboard/problem.json`: `H = 2048`, `epsilon = 1e-6`, BF16 inputs and output.

| Workload | Batch rows (frozen card) | Board `T_b`, device ms [MEASURED] | D0.1 grid, CTAs [ESTIMATE] |
|---|---:|---:|---:|
| wl0 (representative) | 6 | 0.003280 | 6 |
| wl1 | 1 | 0.003264 | 1 |
| wl2 | 34 | 0.0031995 | 34 |
| wl3 | 79 | 0.003072 | 79 |
| wl4 | 16254 | 0.0385445 | 16254 |
| wl5 | 12383 | 0.0318875 | 12383 |
| wl6 | 64 | 0.002976 | 64 |

- [MEASURED, job 1795756978] The starter's representative workload trace has 8 kernels for 8 calls, with a 12-CTA grid, 128 threads per CTA, and `tensor_pct = 0%` on the sampled launches.
- [ESTIMATE] D0.1 uses the portable starter path's `num_warps = 4` (128 threads per CTA), a full-row tile of 2048 columns, and a grid of `B` CTAs over the entire group. The representative candidate grid is 6 CTAs.
