# rsi-fb-010 milestone

## 0. Problem statement and target

- **Operator** — FP16 destination-passing GEMM for the frozen SOL-ExecBench workload group in `eval/leaderboard/problem.json`. The card varies the output row count and fixes the output column and reduction extents. See Worked Example for the workload axes.
- **Correctness reference** — the frozen definition's PyTorch matmul in `eval/leaderboard/problem.json`, judged by `eval/leaderboard.py` through `eval/bench.py`.
- **Timing reference** — SOL-ExecBench B200 board baseline, device-time geometric mean of `0.021029904675352106 ms` [MEASURED, `arch_baseline.json`]. Use the frozen per-workload device window and complete group. The archived device timing basis is `cupti_kernel_span`.
- **Target** — approximately 42.0% of that reference [ESTIMATE, configured target divided by the archived reference]. M0 records timing for the next diagnosis and closes on correctness and architecture evidence.
- **Hardware** — local GB300 SM103 and official B200 SM100/SM100a, as specified in `prior/HARDWARE.md`. Query active-device SM count and resource limits. Qualify local launches on the pinned local stack, cross-compile the portable source for SM100, and obtain official B200 results on the pinned evaluation stack for grading.

target_ms: 0.0088362181
target_window: device

The target is [ESTIMATE, run policy in `student/governor_ledger.jsonl`]. Local comparisons use the locked clock settings in `prior/HARDWARE.md`.

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Type | Layout and ownership |
|---|---|---|---|
| `A` | `(M, K)` | FP16 | CUDA input with rows along `M` and reduction elements along `K` |
| `B` | `(N, K)` | FP16 | CUDA input with output columns indexed by rows of `B` |
| `C` | `(M, N)` | FP16 | Caller-owned CUDA destination with rows along `M` and columns along `N` |

- **Entry** — `run(A, B, C)` writes the result into `C`. Respect the tensor strides for views accepted by the seeded entry. An empty output requires no work.
- **Result** — for each valid row `i` and column `j`, `C[i,j] = sum_k A[i,k] * B[j,k]`, represented in the destination dtype. The frozen judge determines numerical equivalence.

## 2. Decision DAG + phase order

- **Phase order** — `M0`.
- **M0 dependency order** — `D0.1 → D0.2 → D0.3 → M0-gate`. `D0.1` is the eligible entry. The output and reduction contract determine dispatch, which in turn determines the operand and accumulator topology to verify at the gate.
- **Reference evidence** — `arch_baseline.json` supplies the measured device-time anchor. Its NCU and kernel-footprint records are empty, and `loop.toml` disables NCU on this run. The seeded `kernel.py` and its matching `prior/submission.py` supply architecture and starting values. The prior's B200 records in `prior/baseline-b200.json` include missing timing activity, so use fresh smoke, probe, and full-card results for acceptance.

## 3. Decision details

### M0 — Architecture fixed and first runnable version

#### D0.1 Destination and reduction contract

- **Action** — Establish the caller-owned destination ABI and complete each output element's reduction within its owning kernel, using FP32 accumulation and casting at write-back. [VERIFY: correctness]
- **Purpose** — Provide direct output ownership and a common precision contract for every launch route.
- **Trigger condition** — Entry to M0, before choosing tile ownership or a launch route.
- **Cost** — FP32 live accumulator state until the output conversion. No cross-kernel intermediate, reduction workspace, or output pre-zeroing requirement.
- **Depends on** — Root | ⇒ D0.2

#### D0.2 Shape and layout dispatch

- **Action** — Keep the seed's persistent tensor-core route for descriptor-eligible matrix inputs, its direct vector-reduction route for a descriptor-eligible single output row, and its stride-aware tiled tensor-core route for other layouts or an unsupported descriptor path. [VERIFY: correctness] [GATHER: none]
- **Purpose** — Cover the frozen group and preserve valid output ownership for short rows, partial tiles and views. The seed's short-row matrix regimes interchange MMA operand roles and restore the logical output orientation at the epilogue.
- **Trigger condition** — An output with work to do. Select the route using the active device, row regime, and descriptor layout and alignment requirements. For the persistent route, cap the worker grid at the lesser of output tile count and the queried SM count. Each output tile has one owner for its full reduction.
- **Cost** — Shape-specific compilation, padding on partial tiles and possible idle workers when there are few tiles. The vector route reads the weight rows directly. Every route uses affine input addressing.
- **Depends on** — ⇐ D0.1 | ⇒ D0.3

#### D0.3 Persistent tensor-core resource topology

- **Action** — Keep the seed's separate supply, MMA and output roles with staged shared-memory operands, FP32 tensor-memory accumulators and descriptor-based write-back. [VERIFY: correctness] [SYNC: mbarrier-pipeline] [PHASE: none]
- **Purpose** — Overlap operand delivery with MMA and let the epilogue drain completed accumulators while other work is in flight. A single MMA role consumes the operand stages.
- **Trigger condition** — The persistent matrix route selected by D0.2. Derive each supply stage from the operand panel consumed by one MMA step. Select a tile and starting stage counts that fit queried launch limits.
- **Cost** — Shared-memory footprint includes both operand rings, the output face and barrier storage. Tensor-memory capacity depends on the number of resident accumulator tiles. Keep the supply role's descriptor and control state live, the MMA role's operand references and accumulator handle live, and the epilogue's current output fragment live only through conversion and staging. Leave register allocation to the compiler and inspect the compiled resource report for spills and launch feasibility.
- **Depends on** — ⇐ D0.2

**Intermediate consumption-path ledger** — MMA-to-MMA intermediates: none. The accumulator remains resident within the same reduction chain, then feeds the epilogue. Cross-kernel intermediates: none.

| Shared buffer | Producer access → consumer access | Ownership and reuse predicate |
|---|---|---|
| A and B operand rings | Descriptor bulk input → tensor-core shared descriptor read | The consumer waits for the current reduction panel. Each ring slot becomes reusable after MMA retires its read of the previous panel in that slot. The producer can fill a later slot while MMA owns an earlier one. |
| C output face | Epilogue thread stores → descriptor bulk output | Load the completed tensor-memory tile before returning its slot, including when the physical MMA orientation is exchanged. The output face becomes reusable after the previous bulk write has consumed it. Drain pending output writes before kernel completion. |
| Operand and accumulator barrier storage | Supply, MMA and epilogue completion signals → owning role waits | MMA waits for the prior tile's accumulator slot to be released before reuse. The epilogue waits for completion of the current output tile. A slot's phase changes on reuse. |

The buffer inventory and wait targets are [ESTIMATE, source-derived contracts from the seeded `kernel.py`]. The prologue admits supply into initially free slots with lead bounded by ring depth. Starting depths and descriptor-compatible layout settings stay tunable within this topology. Validate the topology on the delivered tree with the gate probe.

### M0 Gate

- [ ] **Whole-machine smoke prerequisite** — require a GPU smoke `PROBE PASS max_diff=n/a` on the delivered tree. Each delivered kernel must lower and complete a synchronized launch at a real shape for its route, including the largest resource case and a case with tile reuse. See Worked Example for coverage. The smoke certifies launch completion. Submit `M0-gate` as a separate acceptance row.
- [ ] **Correctness** — [VERIFY: correctness] full frozen-card PASS for `C` across the workload group, with the precision and destination contract in §1. Record the gate evaluation job.
- [ ] **Mechanism-verification line** — [VERIFY: correctness] require a GPU `PROBE PASS` for the persistent route on a real case that reuses both operand and accumulator slots. Inspect the delivered kernel's compiled artifact to identify the bulk operand supply, tensor-core consumption and per-slot handoffs. Run the same specialization on known inputs with distinguishable successive reduction panels and output tiles. Require all expected tiles, including tiles reached after slot reuse, to match a known FP16 destination result. Use the compiled launch metadata and GPU trace to confirm a single student compute launch for the call and that its worker grid matches D0.2. The expected launch count and grid are [ESTIMATE, full-reduction tile ownership]. This probe supplies observable evidence for the sync mechanism because `stall_barrier` and `tensor_pct` have no collection path or reference readings for this run. A PASS requires a GPU job with the observed launch and a numerical verdict.

**Gate rulings**

| Ruling | Evidence and disposition |
|---|---|
| PASS | Record one line with the condition, the observed result and `[MEASURED, job N]`. Close M0 after the smoke, correctness and mechanism lines pass. |
| DEFERRED | Requires a measured same-envelope reference pass, measured local non-response with a mechanism explanation, and a named later gate whose planned lever tests that explanation. M0 is the only phase here and has no receiver. Any future final gate must resolve all lines it inherits as PASS or INFEASIBLE. |
| INFEASIBLE | Apply §6 and record the metric-by-metric comparison for meta diagnosis. |
| N/A | Record and remove a line whose structural inapplicability first surfaces at runtime. A failed reading on an applicable line still requires resolution. |

## 4. Known dead ends

- No student dead ends are recorded. The iteration-zero diagnosis and `student/governor_ledger.jsonl` record zero evaluated student iterations.

## 5. Global correctness / performance gate

- **Correctness** — use the frozen SOL judge, tolerance settings, finite-output and nonzero-reference sanity checks in `eval/leaderboard.py`. Require PASS on every frozen workload. The judge and timing settings come from the card.
- **Performance** — use the complete group's device-time geometric mean with a single call per timed sample and the card's cold-cache protocol. Report the actual timing basis and any missing workload measurements. Compare official B200 readings to the board reference and target in §0. A partial group cannot establish the score. Use local SM103 readings for like-for-like development comparisons.
- **Health and attribution** — a compile failure calls for checking the route and pinned toolchain. A synchronized launch failure or hang calls for isolating the last mounted mechanism and checking the barrier ownership predicates. A completed launch with missing timing activity calls for checking the timing records. A mismatched reused tile calls for checking ring phase, accumulator release and epilogue orientation. Use `stall_barrier` or `tensor_pct` for attribution if later collected with a matching reference.

## 6. Rules

- **Delivery** — follow the DAG. During the build phase record sub-step commits as NEUTRAL, with successful compilation and a GPU probe for the local contract. When introducing high-risk runtime mechanisms such as TMA or a barrier protocol, mount and smoke each separately. The closing gate is an independent row. After correctness is green, re-use the same-tree KEEP reading for a notes-only gate or for a delivery with `[CLOSES: M<k>-gate]` that the driver files separately.
- **Failure response** — if the same bundle fails whole-machine twice, unbundle it and isolate each failing mechanism. A temporary substitution after that trigger must carry `[PLACEHOLDER: D<x>.<y> → <real form>]` and be cleared with `[RESTORED: D<x>.<y>]` before the closing gate.
- **Evidence and bundles** — attach a job or archive source to `[MEASURED]` claims and identify the source or derivation for `[ESTIMATE]` claims. After the build phase, record one whole-machine reading per evaluated commit. For a bundle, join the decision IDs with `+` and record shared resource and synchronization budgets. A revert belongs to the composite ID. Retry a member independently or in a smaller bundle for attribution. Retrying the identical bundle requires a changed precondition.
- **Source boundary** — read the seeded `kernel.py`, `eval/`, the supplied `prior/` files and the sanctioned `hw_kb/triton/`. The supplied source manifest lists the prior code licence as unknown, so use its documented architecture and values and work from the existing seed in place. Exclude oracle and sealed reference source, off-limits branches, and copied online code. Reject a delivery that copies a prohibited implementation or changes the frozen judge or timer.
- **INFEASIBLE** — present a metric-by-metric, same-envelope reference comparison and a reachability counter-proof. Only meta's `cause_class: INFEASIBLE` stops this run. The driver requires `reachability: BLOCKED` and `floor_opt > target × 1.20` [ESTIMATE, template A.6 decision threshold]. Reachability for this patch is OPEN.
- **Performance-line tightness** — when using a relaxed early health line, state the failure it catches and the variation it allows. Tighten the line only at the phase whose lever can close it. An unexpected miss calls for the gate ruling and reference comparison. Correctness and structural predicates stay binary throughout. After green, refine or revert an independent change that clearly regresses beyond the run's measurement noise. Intermediate regressions in a declared companion group are recorded and settled at the closing gate. Use paired A/B evidence to decide changes whose expected effect size cannot be estimated.

## Worked Example

- **Frozen axes** — `N=6144`, `K=4096`, `43` cases [ESTIMATE, exact card constants from `eval/leaderboard/problem.json`]. In workload order, `M` is `256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136, 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16, 8, 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15` [ESTIMATE, exact card workload axes].
- **Seeded starting points** — values in the table are [ESTIMATE, source transcription from seeded `kernel.py`]. `T_M × T_N × T_K` is the logical tile, even when MMA operand roles are exchanged. Depths are starting values.

| Descriptor-eligible row regime | Tile `T_M × T_N × T_K` | Operand roles | Operand / accumulator depths |
|---|---|---|---|
| `M=1` | Direct vector reduction, 4 output columns per program | Direct | — |
| `2 ≤ M ≤ 64` | `max(16, next_pow2(M)) × 64 × 256` | Exchanged | `3 / 1` |
| `64 < M ≤ 128` | `128 × 64 × 128` | Exchanged | `4 / 1` |
| `128 < M ≤ 192` | `64 × 128 × 128` | Natural | `4 / 2` |
| `2048 < M ≤ 2560` or `M ≥ 4096` | `128 × 256 × 64` | Natural | `3 / 2` |
| Other matrix rows | `128 × 128 × 128` | Natural | `3 / 2` |

- **Other launch parameters** — seed uses a `32 × 64 × 64` stride-aware tile with `4` warps and `3` pipeline stages, `8` warps for the direct vector route, and requests `4` default epilogue warps plus `1` supply and `1` MMA warp for the persistent route [ESTIMATE, seeded source configuration]. Read actual allocation from the compiled specialization. The seed's descriptor route checks contiguity and `16`-byte pointer alignment [ESTIMATE, seeded source condition].
- **Probe coverage** — use `wl34` for the single-row route, `wl32`, `wl38`, `wl8`, `wl0`, and `wl40` to exercise the matrix configurations, and a strided view at a real card extent for the stride-aware route [ESTIMATE, selection from the frozen card and source routes]. `wl40` has `1536` output tiles [ESTIMATE, `ceil(M/T_M) × ceil(N/T_N)`], so on either profile there are enough tiles for accumulator-slot reuse. Check a partial row tile and the largest shared-memory footprint during smoke. The `wl0` shared payload is `229376` bytes before barriers and alignment [ESTIMATE, FP16 bytes times `operand_depth × (T_M + T_N) × T_K + T_M × T_N`]. Use actual compiled metadata and the queried device limit for launch feasibility.
