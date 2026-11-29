# rsi-fb-005 milestone

## 0. Problem statement and target

- **Operator** — FP16 dense GEMM `C = A @ B.T` with caller-allocated output. The full frozen workload group is in the Worked Example.
- **Reference and judge** — `arch_baseline.json` records the SOL-ExecBench B200 scoring baseline `T_b`. The frozen `eval/leaderboard/problem.json` defines the eager reference for correctness. Run the card through `bash gpu_entry.sh all`, which uses `eval/bench.py` and `eval/leaderboard.py`.
- **Window** — `window.toml` defines the DPS call over `A, B, C`. The board uses a cold-L2 single-call CUPTI device span and combines workload latencies by geometric mean.
- **Hardware** — Official B200 SM100a with 148 SMs and local GB300 SM103a with 152 SMs, per `prior/HARDWARE.md`. The card locks graphics and memory clocks at 1500 and 3996 MHz. [ESTIMATE] The analytical B200 envelope uses 2,500 TFLOP/s rated dense FP16 compute from the diagnosis and 8 TB/s rated HBM bandwidth from `docs/target-hardware.md`.
- **Resource envelope** — Apply the B200 limits in `prior/HARDWARE.md` on both devices. Count static plus dynamic shared memory and padding against 48 KiB by default, 227 KiB per CTA with opt-in, and 228 KiB per SM. Check allocation-granularity-adjusted register use against 255 per thread and 65,536 per SM. Bound residency by 64 warps, 2,048 threads and 32 CTAs per SM, with up to 1,024 threads per CTA. If lowering allocates tensor memory, include every resident allocation in the 512-column SM limit. Keep the full harness and runtime allocation footprint within the 180,000,000,000-byte HBM budget, with headroom.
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
| M0 | `D0.1` → `D0.2` → `M0-gate` | Runnable Triton architecture and measured tiled schedule with live-set budgets, then a separate gate row |

The board baseline in §0 anchors the target. `arch_baseline.json` contains timing only and `loop.toml` disables NCU collection for this run. The M0 mechanism check therefore uses CUDA activity from the smoke probe. The local prior supplies design evidence for a single-launch path and shape-dependent scheduling. [MEASURED] The GB300 preflight (`job 1795757800`) captured the starting tree's kernel launches. M0 requires fresh launch evidence on the delivered Triton tree.

## 3. Decision details

### M0 — Runnable Triton GEMM foundation

### D0.1 Single-launch output ownership across row regimes

- **Action** —— Deliver `kernel.py:run(A, B, C)` using `@triton.jit` kernels with a direct reduction for a single row, tiled GEMM for short and intermediate row counts, and a statically persistent tiled GEMM for long row counts, with unique CTA ownership of each output tile. [VERIFY: ncu-direct] [VERIFY: correctness]
- **Purpose** —— Complete the full `K` reduction within the owning CTA, reuse the input row across its output-column group, and write directly to the caller's destination.
- **Trigger condition** —— Select this root when starting M0. Dispatch on `M` using the Worked Example and derive the persistent grid from the effective SM count. Use the queried count when `FK_TARGET_SMS` is absent and the lower of the override and queried count when it is set.
- **Cost** —— The direct path rereads the input row across CTAs. The tiled paths keep a full FP32 output tile live across the `K` reduction. Adding output-column tiles increases the demand for reads of `A`. Persistent CTAs pay the operand pipeline prologue and drain for each tile they own.
- **Depends on** —— Root.

**Resource-topology contract**

| Item | Decision and verification |
|---|---|
| Ownership and launch | [VERIFY: ncu-direct] Use the direct CUDA activity observation below. Nonpersistent CTAs each own one output group or tile. Persistent workers advance through output tiles by the launched worker count and finish each tile before reusing the accumulator. All routes use affine input addressing. |
| ABI and precision | [VERIFY: correctness] Accumulate the dot products or reduction in FP32 and convert each finished output to FP16 for its direct write. Mask out-of-range lanes on input and output. CTA partials stay local. Cross-kernel intermediate ledger and MMA-to-MMA intermediate consumption-path ledger both have zero entries. |
| Issue and live set | [ESTIMATE] Use compiler-managed operand loads. In the direct path, limit the live operands to the assigned output-column group and its input row, and reduce the products inside the CTA. Each MMA consumes its corresponding `K` slice after that slice is ready. The FP32 output tile spans the `K` loop. The MMA non-accumulator operand budget is one A/B tile pair per compiler-managed stage plus address and mask state. After the final reduction, conversion ends the FP32 result's lifetime and the CTA writes `C`. The explicit shared exchange inventory is empty. If compile metadata or smoke reveals resource pressure, shorten temporary live ranges and report the failing shape and lowering if the contract still fails. |
| Orchestration | [SYNC: none] No explicit cross-role producer/consumer handoff. [GATHER: none] Operand addresses are affine. [PHASE: none] There are no separate scalar segments assigned to peer consumer warpgroups. |

### D0.2 Measure the tiled operand schedule and segment live sets

- **Action** —— Pair each tiled GEMM schedule segment with its allowed concurrent fragments and a measured non-accumulator register cap before the M0 topology freeze. [VERIFY: ncu-direct] Verify the resource bounds from compiled metadata and the schedule from a same-tree GPU probe verdict.
- **Purpose** —— Establish which operand supply can hide under which MMA work, what each wait makes safe, and how many registers that overlap costs. The timing-only B200 board baseline leaves architectural parity unverified.
- **Trigger condition** —— After the tiled paths from D0.1 lower and launch, use the GPU probe channel on the delivered tree. Cover each distinct tiled lowering and map it to the official workloads. [EXPR: A=num_stages; B=tl.inline_asm_elementwise; C=-] In rung A print the relevant Triton op signatures and the stage setting used by the compiled kernel in the job. Check the actual issue order and wait targets in the emitted code from that launch. If A leaves an issue-order or wait axis unresolved, use B only with a certified SM100 KB mechanism or a recorded PROBE PASS for that footprint. Record a [MEASURED] result for each rung tried. A toolchain-limit verdict requires measured absence at both rungs.
- **Cost** —— Younger operand supply can extend address, mask and fragment lifetimes into the current MMA segment. Check the resulting register, shared-memory and tensor-memory use against the concurrent-CTA bounds in §0.
- **Depends on** —— ⇐ D0.1.

| Segment | [ESTIMATE] Candidate issue, wait and overlap relation | [ESTIMATE] Allowed concurrent non-accumulator fragments |
|---|---|---|
| Prologue | Issue the first A/B slice pair before the first MMA consumes it. Record the relative A/B issue order and the readiness dependency for each operand. | Initial A/B supply fragments in the register file, with their address, mask and pipeline state. |
| Steady state | Test whether supply for a younger slice issues while the current slice's MMA work is in flight. Identify which slice or group each readiness or completion wait targets and which younger work remains outstanding. A stage becomes reusable after its last consumer releases it. | Current A/B consumer fragments and any younger A/B supply fragments actually held in registers, plus address, mask and pipeline state. |
| Drain | Let the last MMA contribution complete before reading its output for conversion. Record the final wait or implicit dependency and the remaining supply or MMA work it covers. | Remaining consumer fragments through their last use, plus wait state and any live output addresses and masks. |
| Convert and store | FP32-to-FP16 conversion ends the corresponding upstream FP32 fragment's lifetime. On the persistent path, identify the boundary at which the CTA can reuse the accumulator for its next tile. | Converted output fragment, store address and mask state, and persistent tile bookkeeping where applicable. |

**Schedule and live-set evidence** —— For each segment, report the actual issued operands, wait target and scope (including implicit dependencies), younger work permitted to remain in flight, and concurrent register-resident fragment set as [MEASURED] with the job. Use the launched specialization's final machine code and register-liveness report for static evidence. Use a GPU probe reading to support any claim of runtime latency hiding. If the probe shows a serialized schedule, record that outcome and rule the overlap candidate falsified. Report each segment's cap in 32-bit register words per thread from its measured peak simultaneous non-accumulator live set, including address, predicate-dependent temporary and pipeline state held in registers. Account for accumulator registers separately and place shared-memory and tensor-memory fragments in their respective budgets. Check the live-set caps against actual allocation and the B200 residency limits, including allocation granularity.

**Probe ruling** —— A resource overrun or spill falsifies the live-set budget. First shorten address and mask lifetimes, then end transient operand and converted-output lifetimes at their last use while preserving the observed dependencies. If the budget still fails, record the failing specialization, segment and probe job for meta. The candidate schedule and caps require evidence from the delivered tree.

**M0-gate checklist**

1. Whole-machine smoke prerequisite. Use the GPU probe channel to lower and launch every delivered specialization at the official workload shapes and synchronize each call. Record the passing smoke certificate on the delivery tree before submitting the separate `M0-gate` row. The smoke checks launch completion and reports `max_diff=n/a`.
2. [VERIFY: correctness] Run `bash gpu_entry.sh all` through the frozen judge. Require correctness PASS and a valid device timing record for every workload in the full group.
3. **Mechanism-verification line** [VERIFY: ncu-direct] Record a warmed `run` call per workload on the smoke-tested tree, with input setup and warmup outside collection. Read the compute launch count and grid and block dimensions directly from CUPTI kernel activity or a same-window unfiltered launch probe. [ESTIMATE] Expect one compute launch because each owning CTA completes its output tiles within that call. Match the measured grid volume and block volume to the ownership and warp-count formulas in the Worked Example. The reference archive supplies latency only. Report actual counts and dimensions as [MEASURED] with the probe job. A launch-count or geometry mismatch keeps the gate open even when timing meets the global target.
4. **Tiled schedule and live-set conformance** [VERIFY: ncu-direct] Require the same-tree D0.2 probe verdict and its per-segment schedule and register report before freezing M0. Check compiled resource totals against §0. [ESTIMATE] Expect zero spills because the segment cap includes all simultaneously live non-accumulator register fragments and reserves space for live accumulator registers. Missing segment evidence, a spill or a resource-limit violation keeps the gate open.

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
| Global device target | Compare the complete-group device geomean against the frozen B200 `T_b` of [MEASURED] 0.0149490601 ms on the same device window. The driver's threshold is in §0. M0 closes on smoke, correctness and mechanism conformance. |
| Official comparison | [MEASURED] The archived B200 public leader in `prior/baseline-b200.json` scored 0.915728 SOL at submission 104632. The archived starting submission lacks full timing and a verified SOL. Compare this M0 result with the archived leader after official full-group B200 evaluation. |

## 6. Rules

- **Delivery.** Substeps get a build self-check consisting of compilation and a local contract probe. Before first whole-machine correctness PASS the driver records substep commits as NEUTRAL. Submit `M0-gate` separately. After green record one whole-machine reading per delivery or reuse the same-tree KEEP reading for a gate-only row. For a bundled delivery record the shared resource budgets and join the decision IDs with `+`. A failed bundle is one dead end. Attribute a member only after an independent measurement.
- **Build failures.** Smoke each high-risk launch mechanism separately on first mount. If the same bundle FAILs twice in a row, unbundle it before retrying. Tag any temporary downgrade with `[PLACEHOLDER: D0.1 → specified form]` and its replacement with `[RESTORED: D0.1]`. Clear the placeholder ledger before closing the gate.
- **Freeze.** Freeze the destination-passing signature and the M0 resource topology when accepted. The graph authorizes construction in phase order.
- **Evidence.** Mark GPU readings [MEASURED] with their source or job. Mark analytical expectations [ESTIMATE] with their derivation. A clean PASS needs one evidence line with its job. DEFERRED requires a measured same-envelope reference result, measured local nonresponse with a mechanism explanation, and a named later receiving gate with a falsification check. Each hand-down repeats those conditions. Close deferred lines at the last structural gate through PASS or INFEASIBLE. Use N/A to remove a line only when structural inapplicability is discovered at runtime.
- **Tightness.** Apply the following rule from the milestone template, section B.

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
> end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can be
> estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
> this step before freezing, rather than letting it through and freezing.
> **Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
> implementation" cannot be told apart from "the concept is useless at this shape", so no forced
> judgment — just A/B and accept the result.
>
> Correctness lines and structural completion items are not subject to tightness tiers — rigid /
> binary throughout, with no relaxed version and no deferral.

- **INFEASIBLE.** Supply a metric-by-metric reference comparison and the reachability counter-proof before asking meta to record `cause_class: INFEASIBLE`. A reference PASS in the same resource envelope establishes reachability for that line. Only the driver's ruling stops the loop.
- **Source boundary.** Read workspace `kernel.py`, the frozen `eval/` and card, the supplied `prior/`, and the SM100 Triton KB for interface guidance. Use prior mechanisms and take source only where the license permits it. The protected reference paths listed in `loop.toml` and any oracle sources are excluded. Write original Triton. Reject copied online code, protected source transcriptions, and implementation bodies in the milestone. Keep the board evaluator and harness frozen.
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
| `M > 1024` | Output tiles 128 × 128 with `K` slices of 64, four warps per persistent CTA | `min(effective_sm_count, ceil(M / 128) × ceil(N / 128))` |

[ESTIMATE] The prior motivates the direct two-column grouping, the upper row dispatch boundaries, the intermediate tile size, and SM-capped scheduling. The short route uses one small tile geometry across its row range. The long route narrows the prior's output-column tile to expose more independent work, giving 222 and 188 tiles on wl8 and wl9. With 148 effective SMs, each workload launches 148 CTAs and exercises the persistent loop on both devices. Block volume is the chosen warp count times 32 lanes, giving 256 threads for the direct route and 128 for each tiled route.

[ESTIMATE] Use the prior's pointer-fed route as the portability model. The starting MMA setting is three compiler-managed stages. If each stage holds one FP16 A/B tile pair, the nominal operand staging per CTA is `3 × 2 × tile_K × (tile_M + tile_N)` bytes, giving 12, 72 and 96 KiB for the short, intermediate and long routes. The intermediate and long estimates require opt-in if realized in shared memory. Before benchmarking, check actual compiled shared memory with padding, registers, and any tensor-memory allocation against the §0 limits, including concurrently resident CTAs. A resource-limit violation or failed specialization smoke falsifies the starting configuration. The launch geometry and resource estimates await measurements on the delivered tree.
