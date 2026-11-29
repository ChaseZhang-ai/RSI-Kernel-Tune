# rsi-fb-005 milestone

## 0. Problem statement and target

- **Operator** — FP16 dense GEMM `C = A @ B.T` with caller-allocated output. The full frozen workload group is in the Worked Example.
- **Reference and judge** — `arch_baseline.json` records the SOL-ExecBench B200 scoring baseline `T_b`. The frozen `eval/leaderboard/problem.json` defines the eager reference for correctness. Run the card through `bash gpu_entry.sh all`, which uses `eval/bench.py` and `eval/leaderboard.py`.
- **Window** — `window.toml` defines the DPS call over `A, B, C`. The board uses a cold-L2 single-call CUPTI device span and combines workload latencies by geometric mean.
- **Hardware** — Official B200 SM100a with 148 SMs and local GB300 SM103a with 152 SMs, per `prior/HARDWARE.md`. The card locks graphics and memory clocks at 1500 and 3996 MHz. [ESTIMATE] The analytical B200 envelope uses 2,500 TFLOP/s rated dense FP16 compute from the diagnosis and 8 TB/s rated HBM bandwidth from `docs/target-hardware.md`.
- **Target basis** — [MEASURED] B200 board `T_b` device geomean is 0.0149490601 ms. [ESTIMATE] The configured threshold requires approximately 10.58× baseline throughput, calculated as the reference time divided by the task target. The threshold comes from `task.toml` and matches the rounded geomean of the card's `T_SOL` values. The stop condition uses the configured threshold.

target_ms: 0.0014135234
target_window: device

## 1. Problem contract (Math Spec)

Board entry point `run(A, B, C)`, with all arguments on the same device. The card supplies row-major tensors and preallocates `C`.

| Tensor | Logical shape | Dtype | Layout |
|---|---|---|---|
| `A` | M × K | FP16 | Rows indexed by `m`, with `K` contiguous |
| `B` | N × K | FP16 | Rows indexed by `n`, with `K` contiguous |
| `C` | M × N | FP16 | Rows indexed by `m`, with `N` contiguous |

For each valid pair `(m, n)`, `C[m,n]` is the FP16 result of `sum_k A[m,k] * B[n,k]`. The caller reads the completed result from `C`. Inputs retain their original contents.

## 2. Decision DAG + phase order

| Phase | Order | Deliverable |
|---|---|---|
| M0 | `D0.1` → `M0-gate` | Runnable Triton architecture, then a separate gate row |

The board baseline in §0 anchors the target. `arch_baseline.json` contains timing only and `loop.toml` disables NCU collection for this run. The M0 mechanism check therefore uses CUDA activity from the smoke probe. The local prior supplies design evidence for a single-launch path and shape-dependent scheduling.

## 3. Decision details

### M0 — Runnable Triton GEMM foundation

### D0.1 Single-launch output ownership across row regimes

- **Action** —— Deliver `run(A, B, C)` using `@triton.jit` kernels with a direct reduction for a single row, tiled GEMM for short and intermediate row counts, and a statically persistent tiled GEMM for long row counts, with unique CTA ownership of each output tile.
- **Purpose** —— Complete the full `K` reduction within the owning CTA, reuse the input row across its output-column group, and write directly to the caller's destination.
- **Trigger condition** —— Select this root when starting M0. Dispatch on `M` using the Worked Example and derive the persistent grid from the device's queried SM count.
- **Cost** —— The direct path rereads the input row across CTAs. The tiled paths keep a full FP32 output tile live across the `K` reduction. Adding output-column tiles increases the demand for reads of `A`. Persistent CTAs pay the operand pipeline prologue and drain for each tile they own.
- **Depends on** —— Root.

**Resource-topology contract**

| Item | Decision and verification |
|---|---|
| Ownership and launch | [VERIFY: ncu-direct] Use the direct CUDA activity observation below. Nonpersistent CTAs each own one output group or tile. Persistent workers advance through output tiles by the launched worker count and finish each tile before reusing the accumulator. All routes use affine input addressing. |
| ABI and precision | [VERIFY: correctness] Accumulate the dot products or reduction in FP32 and convert each finished output to FP16 for its direct write. Mask out-of-range lanes on input and output. CTA partials stay local. Cross-kernel intermediate ledger and MMA-to-MMA intermediate consumption-path ledger both have zero entries. |
| Issue and live set | [ESTIMATE] Use compiler-managed operand loads. In the direct path, limit the live operands to the assigned output-column group and its input row, and reduce the products inside the CTA. Each MMA consumes its corresponding `K` slice after that slice is ready. The FP32 output tile spans the `K` loop. The MMA non-accumulator operand budget is one A/B tile pair per compiler-managed stage plus address and mask state. After the final reduction, conversion ends the FP32 result's lifetime and the CTA writes `C`. The explicit shared exchange inventory is empty. If compile metadata or smoke reveals resource pressure, shorten temporary live ranges and report the failing shape and lowering if the contract still fails. |
| Orchestration | [SYNC: none] No explicit cross-role producer/consumer handoff. [GATHER: none] Operand addresses are affine. [PHASE: none] There are no separate scalar segments assigned to peer consumer warpgroups. |

**M0-gate checklist**

1. Whole-machine smoke prerequisite. Submit a GPU probe that lowers and launches each delivered specialization at the real shapes, synchronizes, and records a passing smoke certificate before submitting the gate row. Use the official group to cover dispatch and tail cases.
2. [VERIFY: correctness] The frozen board judge returns PASS for every workload and the run produces a device timing record for each workload.
3. **Mechanism-verification line** [VERIFY: ncu-direct] Record a same-tree warmed `run` call per workload with a direct CUDA activity probe. Use CUPTI kernel activity records for compute launch count and grid dimensions, with input setup and warmup outside collection. [ESTIMATE] Require exactly one compute launch per call and require its CTA grid volume to match the ownership formula in the Worked Example. The local prior's single-launch source structure gives the launch-count anchor. Grid counts follow from output tiling and the SM cap. The reference archive supplies latency only. Report the observed count and grid as [MEASURED] with the probe job. Extra launches or an inconsistent grid falsify this mechanism even when the timing is within target.

## 4. Known dead ends

| Finding | Evidence |
|---|---|
| No evaluated dead ends | `run.log` records exhaustion before the first decision because this milestone was absent. The student trajectory contains no evaluated delivery. |

## 5. Global correctness / performance gate

| Signal | Ruling |
|---|---|
| Correctness | Require every workload to pass the frozen SOL-ExecBench tolerance and sanity checks in `eval/leaderboard.py`. Use the card's tolerance settings. |
| Timing coverage | Require a valid matched device-span reading for every workload. Missing CUDA activity is a coverage failure. Check the affected dispatch path and collector record first. |
| Launch health | Extra compute launches indicate a separate handoff, materialization or epilogue. An unexpected grid directs diagnosis to the regime selection or CTA ownership calculation. |
| Global device target | [MEASURED] Compare the complete-group device geomean against the frozen B200 `T_b` of 0.0149490601 ms on the same device window. The driver's threshold is in §0. M0 closes on smoke, correctness and mechanism conformance. |

## 6. Rules

- **Delivery.** Substeps get a build self-check consisting of compilation and a local contract probe. Before first whole-machine correctness PASS the driver records substep commits as NEUTRAL. Submit `M0-gate` separately. After green record one whole-machine reading per delivery or reuse the same-tree KEEP reading for a gate-only row. For a bundled delivery record the shared resource budgets and join the decision IDs with `+`. A failed bundle is one dead end. Attribute a member only after an independent measurement.
- **Build failures.** Smoke each high-risk launch mechanism separately on first mount. If the same bundle FAILs twice in a row, unbundle it before retrying. Tag any temporary downgrade with `[PLACEHOLDER: D0.1 → specified form]` and its replacement with `[RESTORED: D0.1]`. Clear the placeholder ledger before closing the gate.
- **Freeze.** Freeze the destination-passing signature and the M0 resource topology when accepted. The graph authorizes construction in phase order.
- **Evidence.** Mark GPU readings [MEASURED] with their source or job. Mark analytical expectations [ESTIMATE] with their derivation. A clean PASS needs one evidence line. DEFERRED requires a same-envelope reference result, measured local nonresponse with a mechanism explanation, and a named later receiving mechanism with a falsification check. Each hand-down repeats those conditions. Close deferred lines at the last structural gate through PASS or INFEASIBLE. Use N/A to remove a line only when structural inapplicability is discovered at runtime.
- **Tightness.** An early relaxed performance line states which failure it catches and the variation it allows. Tighten it in the phase that owns the lever. Apply the gate ruling to misses. Declared companion-group intermediate regressions are settled at the closing gate. Refine an independent above-noise regression before freezing. Use matched A/B when the conceptual gain cannot be sized. Correctness and structural completion are binary throughout.
- **INFEASIBLE.** Supply a metric-by-metric reference comparison and the reachability counter-proof before asking meta to record `cause_class: INFEASIBLE`. A reference PASS in the same resource envelope establishes reachability for that line. Only the driver's ruling stops the loop.
- **Source boundary.** Read the delivered workspace, frozen card and evaluator, and the SM100 Triton KB for interface guidance. Use local prior mechanisms and take source only where the license permits it. The reference and oracle source paths excluded by the harness remain outside the read set. Write original Triton and keep kernel bodies out of the milestone. Reject copied online code and protected reference-source transcriptions. The board evaluator and harness remain frozen.
- **Target portability.** Compile for the queried development device and cross-check the SM100 build. Use the pinned official B200 stack to qualify the full workload group and the score.

## Worked Example

Frozen shape scope from `eval/leaderboard/problem.json`. The group has `N = 256` and `K = 7168` throughout. The time columns are [MEASURED] values from the frozen B200 board card in ms.

| Workload | M | `T_b` | `T_SOL` |
|---|---:|---:|---:|
| wl0 | 1 | 0.0104965 | 0.0009 |
| wl1 | 32 | 0.0107515 | 0.0009 |
| wl2 | 80 | 0.01296 | 0.0009 |
| wl3 | 901 | 0.017856 | 0.0022 |
| wl4 | 16 | 0.01056 | 0.0009 |
| wl5 | 15 | 0.010352 | 0.0009 |
| wl6 | 14 | 0.010305 | 0.0009 |
| wl7 | 4 | 0.01056 | 0.0009 |
| wl8 | 14104 | 0.051536 | 0.029 |
| wl9 | 11948 | 0.0478725 | 0.0246 |
| wl10 | 63 | 0.014688 | 0.0009 |
| wl11 | 58 | 0.0145925 | 0.0009 |
| wl12 | 57 | 0.014561 | 0.0009 |
| wl13 | 56 | 0.013792 | 0.0009 |
| wl14 | 55 | 0.014704 | 0.0009 |
| wl15 | 54 | 0.013008 | 0.0009 |
| wl16 | 53 | 0.014736 | 0.0009 |

| Row-count regime | [ESTIMATE] Initial Triton geometry | [ESTIMATE] Expected grid volume |
|---|---|---|
| `M = 1` | Direct reduction of two output columns per CTA, eight warps, logical `K` padded to 8192 with zero contributions outside `K` | `ceil(N / 2)` = 128 |
| `1 < M ≤ 128` | Output tiles 16 × 16 with `K` slices of 64, four warps per CTA | `ceil(M / 16) × ceil(N / 16)` |
| `128 < M ≤ 1024` | Output tiles 32 × 64 with `K` slices of 128, four warps per CTA | `ceil(M / 32) × ceil(N / 64)` |
| `M > 1024` | Output tiles 128 × 128 with `K` slices of 64, four warps per persistent CTA | `min(queried_sm_count, ceil(M / 128) × ceil(N / 128))` |

[ESTIMATE] The prior motivates the direct two-column grouping, the upper row dispatch boundaries, the intermediate tile size, and SM-capped scheduling. The short and long routes narrow the prior's output-column tiles to expose more independent work. For the long route this gives 222 and 188 tiles on wl8 and wl9, so each shape exercises the persistent loop on both devices. Use the prior's pointer-fed route as the portability model, with three compiler-managed stages as the starting MMA setting. These geometry choices await a smoke reading on the actual target stack.
