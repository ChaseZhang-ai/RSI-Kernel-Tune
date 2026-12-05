# FP16 GEMM milestone

## 0. Problem statement and target

- Compute the dense projection `A @ B.T` over the frozen SOL-ExecBench workload group in the Worked Example.
- Target hardware is NVIDIA B200, Blackwell `sm_100a` per `loop.toml` and `submit.toml`. Use Triton. The run inputs supply neither a measured peak nor a usable reference NCU signature.
- Performance reference is SOL-ExecBench's board baseline `T_b` recorded in `arch_baseline.json` (`ms_device`, `cupti_kernel_span`). [MEASURED, board baseline] Its device-time geometric mean is 0.07118616651002772 ms. The eager PyTorch definition in `eval/leaderboard/problem.json` supplies the correctness golden. The local card does not time that eager reference as the baseline.
- The driver runs `eval/bench.py` in all mode. Compare the geometric mean of the per-workload device medians over the complete group in the board's CUPTI kernel-span window. `task/task.toml` supplies the stop threshold, about 55.58% of the recorded baseline [ESTIMATE, configured target divided by measured reference].

target_ms: 0.0395617509
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Type and layout |
|---|---|---|
| A | `[M, K]` | FP16, row-major input |
| B | `[N, K]` | FP16, row-major input |
| C | `[M, N]` | FP16, row-major preallocated output |

- Each `C[m,n]` is the FP16 output of the dot product of row `m` of A with row `n` of B, summed over the full K axis.
- The positional entry contract is `run(A, B, C)`. Write C in place, preserve A and B, and return `None`. The local card loads `kernel.py`. The board submission uses the same contract in a single `submission.py`.

## 2. Decision DAG + phase order

| Phase | Decisions | Deliverable |
|---|---|---|
| M0 | D0.1 is the root | Runnable Triton GEMM, whole-kernel GPU smoke certificate, then the standalone `M0-gate` evaluation |

- Reference profiling setup reached a Triton CUDA helper build that failed on missing `Python.h` (setup job 1796479124). The M0 mechanism check uses the output contract on real inputs.

## 3. Decision details

### D0.1 Output-tile ownership and direct writeback

- **Action:** Deliver a single Triton GEMM launch per call. Give each CTA exclusive ownership of one rectangular output tile and the full K reduction for that tile. Keep the FP32 accumulator local to the CTA through reduction, then convert to FP16 at the direct write to C. Use affine input tiles with zero fill for out-of-range operands and mask the output edge. Use the tile regimes in the Worked Example. A cooperative CTA consumes successive paired A/B operand tiles, one K slab per compiler-managed stage. Warps share the tile's work. The compiler selects the MMA lowering, operand staging layout and register allocation. Any compiler staging is local to the CTA. The global intermediate inventory is empty. [SYNC: none] [GATHER: none] [PHASE: none]
- **Purpose:** Establish complete, nonoverlapping output ownership and a runnable foundation with a single final writeback. The short-row tile limits inactive rows, and the larger tile reuses more of each operand slab.
- **Trigger condition:** The run starts without a milestone decision or a full correctness reading.
- **Cost:** [ESTIMATE] The grid has `ceil(M / BM) × ceil(N / BN)` tiles. The logical accumulator and operand payloads are `BM × BN` FP32 elements and `(BM + BN) × BK` FP16 elements per paired K slab. Operand pipeline depth scales the live staged payload. A and B can be reread by different CTAs, and masked lanes can waste work at edges.
- **Depends on:** none (root).
- **Verification:** [VERIFY: correctness] Complete in-place writeback at ragged and aligned card shapes. Confirm successful lowering and launch separately in the smoke certificate.

### M0 Gate

- [ ] **Smoke prerequisite:** On the delivered tree, obtain a GPU `PROBE PASS` that imports the real entry, makes real-shape calls with the card's input and output dtypes, synchronizes after each launch, and covers every delivered kernel and launch regime. Use the Worked Example smoke cases. Record the job and tested cases with `max_diff=n/a`. Submit the gate separately once the smoke is green.
- [ ] **Correctness:** The full SOL-ExecBench evaluator reports PASS for every workload and round under §5.
- [ ] **Mechanism-verification line** [VERIFY: correctness] **Complete direct writeback.** In a correctness probe, initialize the supplied C to NaN before calling the delivered entry on the ragged-row case in the Worked Example. Require zero unwritten entries and a board-tolerance match on the last valid output row and last valid output column, including their intersection. The expected unwritten count is zero by §1. A finite but otherwise uninitialized destination could hide a missing store in the board's matched-ratio allowance. Record the probe's count and tail verdict as [MEASURED, job].
- [ ] **M0 performance:** Device-time geometric mean ≤ 0.07118616651002772 ms [MEASURED, board baseline in `arch_baseline.json`]. This catches a foundation slower than the board baseline and admits baseline parity even when the run's faster stop threshold is still unmet.

| Ruling | Evidence and disposition |
|---|---|
| PASS | The line meets its criterion. Record the reading and evidence job on one line. |
| N/A | Remove a line only if runtime evidence establishes that it is structurally inapplicable. |
| DEFERRED | Requires evidence that the reference meets the line within the same resource envelope, measured attempts showing no local response, and a named later gate with a falsifiable receiving lever. Repeat the analysis at every handoff. Correctness and structural completion are rigid. M0 currently has no receiving gate. |
| INFEASIBLE | Follow §6. The last structural gate must close each deferred line or give an evidence-backed INFEASIBLE ruling. |

Keep the gate open when timing passes and the mechanism line misses. Attribute the timing result and resolve the missing evidence before closure.

## 4. Known dead ends

- No student iteration or measured kernel dead end is recorded.

## 5. Global correctness / performance gate

- **Board correctness:** Use the definition golden `torch.matmul(A, B.T)`, called on the evaluator's fresh inputs. The card's SOL defaults in `eval/leaderboard.py` require `abs(C - ref) <= 0.01 + 0.01 × abs(ref)` on at least 99% of elements in each of 10 rounds (evaluator contract). The solver output must be a real tensor of the expected shape and dtype. NaN, infinity and all-zero output against a nonzero golden fail the sanity check.
- **Timing health:** Require a finite positive device median for every workload after correctness and a full-group geometric mean on the `cupti_kernel_span` basis. Evaluate the M0 threshold and the configured run stop threshold against that same reading.
- **Environment failures:** Log the failed smoke or evaluation and its diagnostic. A compiler or launch error supplies neither passing correctness nor a timing reading.

## 6. Rules

- Choose commit granularity within the phase. Deliver decision changes before the standalone gate row. Build deliveries before the first correctness PASS are NEUTRAL and use local GPU smoke/probe checks. After first green use one measured reading per delivery and mark its provenance. A notes-only gate row may reuse its tree's last KEEP when the driver provides it. A green delivery that carries `[CLOSES: M0-gate]` gets a separate gate row only on KEEP per the driver.
- Apply the performance ratchet after first green and ignore differences within measurement noise. For a multi-decision delivery, join the decision IDs with `+` and record shared tile, register, memory or synchronization constraints. Attribute a bundle's reading and any revert to the composite ID. Retry independently or with a changed precondition for the original bundle.
- Mark measured results with their source or GPU job. Mark modeled costs and starting parameters [ESTIMATE] and give their basis. Card literals and evaluator thresholds are fixed contract values.
- Read the milestone, the current workspace file and read-only harness, the installed Triton packages, certified `hw_kb/triton/sm100/` entries, and the declared prior material under `prior/` and `task/prior.md`. The manifest records unknown incorporation licences for the supplied prior kernels. Use their architecture as reference and author the delivery independently. Other branches, the oracle and undeclared equivalent implementations are outside the student source scope. Copied or mechanically transcribed optimized bodies void the iteration. Public material, where the harness permits lookup, may inform mechanisms in your own words. Certify such mechanisms on the GPU under the KB rules.
- Follow the board prohibitions on timing hooks, streams started outside the measured path, background work, lazy outputs and degenerate results. End the phase at its listed gate and report exhaustion under the student protocol if the run target remains unmet.
- INFEASIBLE requires a metric-by-metric reference comparison and a reachability counter-proof. A metric achieved by the reference in the same envelope cannot support that ruling. Stop the loop only through meta diagnosis `cause_class: INFEASIBLE`, with BLOCKED reachability and `floor_opt > target × 1.20` (driver rule).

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

- **Frozen workloads** (card `eval/leaderboard/problem.json` and `task/prior.md`). All 43 workloads use N = 28672 and K = 4096.

| Workloads | M values in workload order |
|---|---|
| wl0–wl16 | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136, 128 |
| wl17–wl31 | 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16, 8 |
| wl32–wl42 | 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 |

| D0.1 regime | Output/K tile `(BM, BN, BK)` | Warps | Starting stages |
|---|---|---|---|
| M ≤ 16 | `(16, 64, 64)` | 4 | 2 |
| M > 16 | `(64, 128, 64)` | 4 | 2 |

- [ESTIMATE] These are initial architecture values. The manifest's prior sources motivate a narrow short-row tile and wider N tiles at larger M. The stage setting bounds the staged operand payload and awaits a GPU reading.
- **Smoke subset** (card IDs and dimensions) uses wl34 (M = 1), wl36 (M = 35, also the ragged-row mechanism case), wl0 (M = 256), and wl40 (M = 8192). The closing evaluation covers wl0 through wl42.
