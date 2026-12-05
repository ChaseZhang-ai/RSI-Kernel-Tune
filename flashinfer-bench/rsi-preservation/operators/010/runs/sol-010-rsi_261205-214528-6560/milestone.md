# sol-010-rsi milestone

## 0. Problem statement and target

- Compute the board's FP16 projection GEMM with a variable row count and fixed output width and reduction length. The judged workload set and dimensions are in the Worked Example.
- Architecture reference: SOL-ExecBench board `T_b`, **0.0210299047 ms** [MEASURED] device-time geometric mean (`arch_baseline.json`, `cupti_kernel_span`). The definition's eager `torch.matmul(A, B.T)` is the numerical reference. `eval/bench.py` runs the board protocol through `eval/leaderboard.py`, using `eval/leaderboard/problem.json`.
- Hardware: NVIDIA B200, Blackwell SM100 (`task.toml`, `arch_baseline.json`). The repository B200 profile specifies 8 TB/s HBM bandwidth [ESTIMATE for roofline use]. The board clocks are recorded in the Worked Example. Use `t_mma = 2·M·N·K / P_FP16`, with `P_FP16` the dense FP16 tensor throughput at the board clock. The run supplies no such throughput reading or reference profiler signature. `T_SOL` is the board's workload-level target and supplies no FP16 peak measurement.
- Equivalence judge: all workload verdicts pass and the device-time geometric mean meets the configured stop threshold. The threshold matches the board's geometric mean of `T_SOL` [MEASURED, board archive].

target_ms: 0.0088362181
target_window: device

## 1. Problem contract (Math Spec)

| Argument | Shape | Dtype | Role and logical layout |
|---|---|---|---|
| `A` | `[M, K]` | FP16 | Input, rows indexed by the output row |
| `B` | `[N, K]` | FP16 | Input, rows indexed by the output column |
| `C` | `[M, N]` | FP16 | Preallocated output, indexed by output row and column |

For each valid `i, j`, `C[i,j]` is the FP16 result of `Σₖ A[i,k] · B[j,k]` over the entire logical reduction axis. The positional interface is `run(A, B, C) -> None`. Write the supplied destination in place and preserve both inputs. Honor the tensors' logical indexing with their supplied strides.

## 2. Decision DAG + phase order

| Phase | Goal | Build order | Closing row |
|---|---|---|---|
| M0 | Deliver the first runnable, independently authored Triton GEMM and certify its dataflow and launch | `D0.1 → D0.2` | `M0-gate`, after the smoke and mechanism probes on the delivery tree |

- An empty ledger authorizes `D0.1`. After both build decisions, collect the gate prerequisite and submit the closing row independently.
- Evidence available for M0: board device timings and the board correctness contract. `loop.toml` disables NCU collection and `arch_baseline.json` contains no profiler rows. The gate uses a GPU probe against the tile-ownership model in §3.

## 3. Decision details

### D0.1 Destination-passing GEMM contract [VERIFY: correctness]

- Action: Establish the positional destination-passing entry and deliver a single Triton GEMM path with output-stationary FP32 accumulation and an FP16 write to the supplied destination.
- Purpose: Give each output tile sole ownership of a complete reduction and preserve the board ABI, including tail rows and nontrivial tensor strides.
- Trigger condition: Begin here when the ledger has no accepted build decision.
- Cost: A CTA holds its partial sums through the full reduction. There is no inter-CTA reduction, workspace, intermediate tensor ABI, or redundant reduction dimension.
- Depends on: None (root).

### D0.2 CTA tile and operand supply [VERIFY: correctness]

- Action: Assign one cooperative CTA to each disjoint output tile, using a compiler-managed Triton tensor dot over slices of the reduction and the starting settings in the Worked Example.
- Purpose: Make tile coverage and launch footprint predictable while reusing the operands within each CTA.
- Trigger condition: The destination-passing and precision contract is fixed by `D0.1`.
- Cost: Edge CTAs can have inactive lanes. CTAs can issue overlapping operand reads, and additional pipeline depth raises the live operand budget.
- Depends on: ⇐ D0.1.

| Topology item | M0 contract [ESTIMATE] |
|---|---|
| Ownership and layout | One CTA per `(M, N)` tile, with `ceil(M / BM) · ceil(N / BN)` CTAs. Use logical strides, zero contribution for invalid reduction lanes and suppress out-of-range output writes. Keep the reduction axis contiguous for contiguous inputs. |
| Consumption-path ledger and shared-memory inventory | MMA-produced operands consumed by another MMA: none. The only logical staging is the pair of input tiles per in-flight reduction slice. There is no explicit shared-memory exchange face, output staging buffer, or cross-CTA partial sum. The compiler selects the staging layout, copy atoms and native FP16 MMA layout. |
| Issue sequence and live set | A dot consumes the operand pair for its current reduction slice after that pair is ready. Compiler-managed supply can overlap subsequent operand loads with the current dot. The main loop retains one FP32 accumulator tile, current operands and the compiler's in-flight operand slots. The epilogue retires that operand state, casts the tile once and writes `C`. Budget `4·BM·BN` logical accumulator bytes and `2·BK·(BM+BN)` logical operand bytes per stage. Compiler allocation and physical residency are report evidence. |
| Roles and addressing | Cooperating warps execute the tile with a common role [SYNC: none]. Tensor addresses are affine in tile coordinates and strides [GATHER: none]. There is no separately scheduled consumer phase [PHASE: none]. |

### M0 Gate (`M0-gate`)

Submit the gate as a separate row, after both build decisions, on the tree certified by the probes.

- [ ] **Prerequisite — whole-machine smoke certificate.** Call the actual `run` on the B200 through the driver GPU probe channel for the real shapes in the Worked Example's smoke list. Synchronize after each call so launch faults surface. Every delivered kernel must lower and complete. Record the job, delivery tree, shapes and `PROBE PASS max_diff=n/a`. The smoke checks launch completion and leaves value comparison to the checks below.
- [ ] **Correctness** [VERIFY: correctness]. The unmodified board judge passes every workload, with the destination written in place and the entry returning `None`.
- [ ] **Mechanism-verification line** [VERIFY: correctness]. A GPU probe of the same `run` observes one compute launch with `ceil(M / BM) · ceil(N / BN)` CTAs [ESTIMATE, one CTA per output tile]. On the ragged shape in the Worked Example, use exactly representable row- and column-distinct patterns with contributions from both the first and last reduction slices. Pre-fill the destination with a sentinel. Require the exact expected output and unchanged guard elements outside the destination view. Record probe job, observed launch footprint and numeric PASS. This checks that the launched tile path covers the tail and reduces through the last slice. Record the compiled FP16 tensor MMA lowering as report evidence from the GPU-built artifact. The board timing archive has no mechanism counters, so the launch expectation comes from the ownership formula.
- [ ] **Closure.** The placeholder ledger is empty and every applicable item is ruled. A correctness PASS with a mechanism miss leaves M0 open. Record device timing against §0 for attribution and the driver's overall stop threshold. M0 has no absolute latency acceptance line.

| Gate ruling | Required record |
|---|---|
| PASS | One line with the supporting observation and job. |
| DEFERRED | Reference reachability within the same resource envelope [MEASURED], local non-response [MEASURED] with a mechanism explanation, and a named later decision and falsification test. Correctness and structural completion are rigid. The last structural gate must resolve every deferred item. |
| INFEASIBLE | Provide the metric-by-metric comparison and the reachability counterproof required by §6. |
| N/A | Record why a line discovered at runtime is structurally inapplicable. |

## 4. Known dead ends

None recorded in this run. The student stopped before a GPU evaluation. The historical board failures in the Worked Example motivate launch coverage.

## 5. Global correctness / performance gate

- Apply the board's unmodified per-workload correctness and integrity rules. The default element bound is `abs(error) ≤ max_atol + max_rtol · abs(reference)` and the matched fraction must meet the board's required ratio. The Worked Example gives the configured defaults. A failed workload fails the gate.
- Use the same device-window basis, workload set and aggregation as the board reference. Missing workloads or timing activity leave the aggregate incomplete. Report the geometric mean and compare it to the §0 board baseline and configured stop threshold. The M0 mechanism check diagnoses missing tile coverage or extra launches independently of latency.

## 6. Rules

- Work in phase and dependency order. The entry and resource topology freeze with M0. Launch-stage settings marked as starting values can be tuned only by a later authorized decision.
- Choose delivery granularity within dependencies. Join bundled decision IDs with `+` and record the shared tile, storage or scheduling budgets. Keep the gate row separate. Before first green, build rows are NEUTRAL and use compile and local GPU self-checks. After green each new code tree gets one whole-machine reading. Record the reading and provenance, and reuse the existing reading for gate bookkeeping on an already evaluated tree. Treat noise-sized differences as parity and revert clear independent regressions. Record a failed bundle under its composite ID, and attribute a member failure only from unbundled evidence.
- Mount high-risk launch mechanisms one at a time with a whole-machine smoke after each mount. If the same bundle fails whole-machine twice, unbundle before retrying. If a conservative retry uses a temporary form, record `[PLACEHOLDER: D<x>.<y> → <real form>]` and `[RESTORED: D<x>.<y>]` on restoration. Clear the placeholder ledger before gate submission.
- Use [MEASURED] for readings with their job or board source and [ESTIMATE] for analytic expectations and unpriced starting values.
- Read the card, milestone, and `hw_kb/triton/` for contracts and tactics. Read the manifest-listed `prior/` files for attribution and architecture evidence. The prior's unknown license permits reference-only inspection under this run's rules. Author the delivered body independently and reject copied prior, oracle or online code. Keep oracle and other solution branches outside the student inputs, and preserve the harness and evaluation contract. Follow the single-file positional DPS submission and the board's timing and integrity rules.
- An INFEASIBLE ruling requires a metric-by-metric comparison, with reachability `BLOCKED` and a defensible `floor_opt > target × 1.20` under the template's stop rule. Only a meta diagnosis with `cause_class: INFEASIBLE` stops the loop on this basis.

> **Template §B — Tightness rules for performance metric lines**
>
> Performance metric lines may appear in early milestones in a relaxed form as health checks, but
> **the comment must state what exactly is being caught and what is let through**; the tightened
> version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
> the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
> DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
> INFEASIBLE.
>
> Performance relaxation during the rebuild phase is distinguished by companion group, not applied
> across the board: **intermediate commits inside a companion group** (declared in the ledger) are
> expected to regress (let through, not refined; the performance account is settled at the group's
> end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can
> be estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
> this step before freezing, rather than letting it through and freezing.
> **Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
> implementation" cannot be told apart from "the concept is useless at this shape", so no forced
> judgment — just A/B and accept the result.
>
> Correctness lines and structural completion items are not subject to tightness tiers — rigid /
> binary throughout, with no relaxed version and no deferral.

## Worked Example

| Item | Value and provenance |
|---|---|
| Board dimensions | `N=6144`, `K=4096`. `M` in card order: `256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136, 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16, 8, 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15` [MEASURED, board workload manifest]. |
| Board settings | 43 workloads, SM clock 1500 MHz and memory clock 3996 MHz [MEASURED, board timing archive]. Judge defaults are `max_atol=0.01`, `max_rtol=0.01`, `required_matched_ratio=0.99` as fixed in `eval/leaderboard.py`. |
| Starting topology | `BM=32`, `BN=64`, `BK=64`, four cooperative warps per CTA and `num_stages=3` [ESTIMATE]. These are design values informed by the manifest-listed prior's strided path. Stage depth is a starting lever. A logical accumulator is 8 KiB per CTA, and the two logical FP16 input tiles total 12 KiB per stage [ESTIMATE, formulas in §3]. |
| Launch arithmetic | Aligned `wl0` (`M=256`): `8 × 96 = 768` CTAs. Ragged `wl42` (`M=15`): `1 × 96 = 96` CTAs with 15 live rows [ESTIMATE from tile ownership]. Use `wl42` dimensions with a guarded destination view for the mechanism probe. |
| Whole-machine smoke list | Use `wl0`, `wl7`, `wl18`, `wl34`, `wl40`, and `wl42` [MEASURED, board workload manifest]. The list covers aligned, singleton, ragged and largest cases, and the recorded runtime errors in prior submissions `107852` (`wl7`, `wl18`) and `107431` (`wl40`) [MEASURED, `prior/B200_CAMPAIGN.json`]. |
| Timing anchor | `wl0` board `T_b=0.0206085 ms`, `T_SOL=0.0075 ms` [MEASURED, board archive]. `wl0` has `12,884,901,888` useful FLOPs and `55,574,528` compulsory I/O bytes [ESTIMATE from dimensions and dtype]. The latter gives a `0.006946816 ms` ideal bandwidth floor at the specified peak [ESTIMATE], apart from extra reads and launch cost. The same workload's tensor term is `12,884,901,888 / P_FP16` seconds when `P_FP16` is expressed in FLOP/s. |
