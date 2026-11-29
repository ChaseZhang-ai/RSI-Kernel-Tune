# rsi-fb-002 milestone

## 0. Problem statement and target

target_ms: 0.0024644960
target_window: device

- **Operator** — Fused residual add and RMS normalization with a learned weight and a single destination-passing output. The frozen workload group is in Worked Example.
- **Correctness reference** — The eager definition in `eval/leaderboard/problem.json`. The card runs through `eval/bench.py`, with `eval/ncu_run.py` as its profiling entry point.
- **Timing reference** — [MEASURED] `arch_baseline.json` records the official B200 SOL-ExecBench scoring baseline, the workload-group geometric mean of 0.030277095360309616 ms. Use the card's device window (`cupti_kernel_span`) and the stop threshold configured in `task.toml` above. This run has no reference NCU reading.
- **Official objective** — [MEASURED] Match or exceed the public B200 leader of 0.975342 SOL (104625 in `prior/baseline-b200.json`). Retain submission 106240 as the coverage control and strongest confirmed candidate (0.840895 SOL in `prior/B200_CAMPAIGN.json`).
- **Target and development hardware** — NVIDIA B200, CC 10.0 (SM100/SM100a), 148 SMs. GB300, CC 10.3 (SM103), supplies local build, correctness and diagnostics. Rank and promote by official B200 results with full coverage. Budget the BF16 storage and FP32 arithmetic path at or below B200 capacity (normalized ceiling 1.0). This path uses SIMT arithmetic and reduction.
- **Hardware ceilings** — Per CTA, 48 KiB default/static shared memory, 227 KiB with opt-in, and 1,024 threads. Per SM, 228 KiB shared memory, 65,536 32-bit registers, 64 resident warps, 2,048 resident threads and 32 resident CTAs, with 255 registers per thread. Use the strictest residency limit after accounting for rounding, padding, dynamic allocations and all resident CTAs. The portable cluster limit is 8 CTAs, with 16 allowed only with explicit SM100 support and opt-in. SM100 tensor memory is limited to 512 columns (256 KiB) per SM across resident CTAs, subject to allocation granularity. Budget 180,000,000,000 bytes of HBM including harness, reference, allocator and native allocations, and leave runtime headroom. For SM-sized scheduling, splits or workspaces, clamp `FK_TARGET_SMS` to the queried count when set and use the queried count otherwise. These are the supplied B200 hardware-policy limits.

## 1. Problem contract (Math Spec)

- **Interface** — `run(hidden_states, residual, weight, output)`. The first two tensors and the destination have shape `[batch, hidden_size]`. The weight has shape `[hidden_size]`. All four have BF16 storage. The entry writes the supplied destination and reads the inputs without mutating them.
- **Math** — For each row, let `x` be the FP32 sum of the hidden-state and residual values. Compute `inv_rms = rsqrt(mean(x²) + epsilon)` over the entire hidden axis in FP32. Multiply `x` by `inv_rms` and then by the FP32 weight for each column. Round the final results to BF16. The fixed width and epsilon are in Worked Example.
- **Layout** — The dense path requires the contiguity and pointer alignment assumed by its loads and stores. Address all tensors by their actual strides on the general path. Validate layout independently for the destination.

## 2. Decision DAG + phase order

| Phase | Decision | Gate |
| --- | --- | --- |
| M0 — First runnable SM100 dispatch | D0.1 | M0-gate |

## 3. Decision details

### M0 — First runnable SM100 dispatch

#### D0.1 Qualify the launch path against the full-coverage control [VERIFY: correctness]

- **Action**: Replay the two recorded runtime errors against the full-coverage control, then deliver a fused dispatch qualified for every workload in the frozen group.
- **Purpose**: Find the first failing runtime prerequisite and establish a launchable SM100-compatible foundation before making performance decisions.
- **Trigger condition**: The run stopped before its first measurement because M0 was absent, and the latest completed and strongest incomplete official submissions each missed a workload with `RUNTIME_ERROR`. Run the cases in the order and at the source revisions in Worked Example.
- **Cost**: Exact-source replay and SM100 cross-builds add diagnostic build time. Output slicing can repeat the full-row reduction and its activation reads. The general layout path trades vectorization for addressing valid for the supplied strides. Check compiled launch resources against the B200 envelope before execution or submission.
- **Depends on**: None.

| Contract | Decision and evidence |
| --- | --- |
| Algorithm and precision | Fuse the residual add, full-row FP32 statistic and BF16 output write into one launch per nonempty call. Each output element has a single writer. Where CTAs own disjoint slices of a row, each writer uses the full-row statistic. [ESTIMATE] This preserves the control's source-level decomposition in `prior/submission.py`. An extra device launch, uncovered output or incorrect result falsifies the contract. |
| Hardware and dispatch | Assign whole rows or disjoint output slices within a row to CTAs. Use only CTA-local row reduction and scratch, with no cross-CTA workspace or MMA/TMEM. Keep row data CTA-local through normalization. Bind the launch to the output device and current stream. Select each route from input and destination layout, alignment and launch preconditions. A case without a valid route, a launch fault, or resources outside the B200 envelope falsifies the dispatch. |
| Intermediate consumption-path ledger | None. Each input feed is affine and synchronization is confined to CTA-local reductions. [SYNC: none] [GATHER: none] [PHASE: none] |

- **Replay procedure** — Use a GB300 `PROBE_REQUEST` to verify the exact archived source hashes and replay the failing UUIDs through each archived entry and through submission 106240 on identical card-generated inputs and DPS outputs. Capture dtype, shape, element strides, storage offsets, pointer alignment, target/device, stream, selected specialization and grid/block/stages. Trace cold import, JIT or module load, first launch, synchronization and warmed launch with the card's shifted buffers and timing. Use isolated workers for fault attribution. Preserve the card's normal execution conditions and report which stage first fails, with the exception or runtime status.
- **Disposition** — If a replay isolates a violated prerequisite, correct the launch or select the stride-aware SM100 route by that general prerequisite. If both archived sources pass locally, record the tested conditions and stages and leave the B200 failure cause unresolved. Cross-build the delivered dispatch's exercised specializations for SM100 and record their resource metadata. Keep the seed as the official coverage control while confirmation is pending.

### M0-gate

1. **Entry — whole-machine smoke certificate** [VERIFY: correctness]. On the delivered tree, every dispatched kernel lowers and completes a synchronized launch at the card's real workload shape. Include both priority replays and record the source, device, selected route and outcome per workload. Check the layout route with strided and offset allocations where its predicates differ from the card's dense allocations.
2. **Architecture conformance** [VERIFY: correctness]. The delivered export cross-builds for SM100 on every selected route and specialization, and its launch resources satisfy §0. Use a runtime trace or launch probe to confirm a single kernel per nonempty call. Match the trace to the selected route to catch a test that silently skipped a path.
3. **Numerics** [VERIFY: correctness]. Run the unchanged whole-card correctness judge and require PASS for the entire group.
4. **Mechanism-verification line — dispatch coverage** [VERIFY: correctness]. Require a synchronized dispatch completion for every frozen UUID, including both official runtime-error cases, with zero runtime errors. [MEASURED] The coverage baseline is 14/14 timed for control 106240. Each failed trial is short by one workload. Record the route and verdict for each UUID so an aggregate time cannot mask a missing or wrong dispatch. Use local smoke and SM100 cross-build evidence for M0 and the coordinator's full official B200 result for B200 qualification and promotion.

| Gate ruling | Required record |
| --- | --- |
| PASS | One line with the measured job or official submission that establishes the predicate. |
| DEFERRED | A measured reference pass within the same envelope, measured local nonresponse with a mechanism explanation, and a named later gate and lever. The receiving gate must falsify or close the hypothesis. Correctness and structural completion are rigid, and M0 has no receiving gate for these lines. |
| INFEASIBLE | Metric-by-metric reference comparison and a reachability counter-proof per §6. The final structural gate resolves all deferred lines as PASS or INFEASIBLE. |
| N/A | Remove a line only when runtime evidence establishes structural inapplicability. |

## 4. Known dead ends

- The current trajectory is empty. The official runtime errors in Worked Example motivate replay and have no reported root cause.

## 5. Global correctness / performance gate

- Keep the frozen SOL-ExecBench inputs, workload group, output checks, integrity checks and timing protocol. The card requires the specified output shape and dtype, and applies its sanity checks and per-workload tolerances on every correctness round. The card defaults require a matched fraction of at least 0.99 under `|output − ref| ≤ 0.01 + 0.01 × |ref|` (`eval/leaderboard.py`).
- Report the device-time geometric mean for the complete workload group in the configured window. M0's closing gate judges smoke, structure, correctness and dispatch coverage. The §0 latency threshold is the run's overall stopping threshold. Official B200 ranking requires a full timed result. GB300 measurements diagnose compilation, launch and correctness.

## 6. Rules

- Deliver M0 in build substeps or as one decision commit. Build substeps get compile and local probe self-checks and NEUTRAL records. Submit the closing gate as its own row. After green, each code commit is measured once, and a same-tree gate may reuse its KEEP reading. Record shared budgets and composite decision IDs for any bundle and attribute a bundled verdict to the whole bundle.
- Mount each new high-risk runtime mechanism separately and smoke it before mounting another. If the same multi-decision bundle fails twice in a row, unbundle, use a conservative form temporarily, and restore members individually after green. Record temporary forms with `[PLACEHOLDER: decision → real form]` and restorations with `[RESTORED: decision]`. Clear the placeholder ledger before closing the gate.
- Freeze the interface and resource topology at M0. Cite measured evidence with its source or job, and mark derived expectations as [ESTIMATE]. After green, use the runner's regression ratchet and keep B200 promotion tied to the official score.
- Authorized evidence paths are the current card, `prior/`, the two hash-matched archived revisions below, and the Triton hardware KB for interfaces. Replay the archives as controls. Reuse code from prior implementations only where the license permits it. Exclude oracle and hidden grader sources. Public material may inform mechanisms in your own words. Reject copied online code and any kernel implementation body in this milestone.
- For INFEASIBLE, compare each unresolved metric with the reference and provide a reachability counter-proof. The driver stops only on meta's `cause_class: INFEASIBLE` with a BLOCKED finding and `floor_opt > target × 1.20` (template A.6).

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

- **Card constants** — `eval/leaderboard/problem.json` defines `002_fused_add_rmsnorm_h4096` with `hidden_size = 4096` and `epsilon = 1e-5`. Each activation and the output is BF16 `[batch, 4096]`, and weight is BF16 `[4096]`.

| Workloads in card order | Batch sizes in the same order (frozen card) |
| --- | --- |
| wl0, wl1, wl2, wl3, wl4, wl5, wl6 | 7, 1, 34, 170, 14418, 11832, 64 |
| wl7, wl8, wl9, wl10, wl11, wl12, wl13 | 16, 10827, 8804, 63, 79, 14509, 15 |

| Replay order | Official evidence from `prior/B200_CAMPAIGN.json` | Archived source (`kernel.py` at commit) |
| --- | --- | --- |
| First | [MEASURED] 107844, 0.732161 SOL, 13/14 timed. `RUNTIME_ERROR` on wl3, UUID `788c4d95-4e75-49c4-bf79-a00594161842`. | `../../../rsi-fb-002_261128-003937-9a64/ws` at `ca456042d068a3451146a9501a3215cdfdd0e98a`, SHA-256 `7513e8bf7b8ec5d5e42bd9da5c1214b60faac1523297a96ac6d8710d9cfa0e07` |
| Second | [MEASURED] 107464, 0.739104 SOL, 13/14 timed. `RUNTIME_ERROR` on wl0, UUID `9f5150a0-744c-4699-a970-f15b0ea14a38`. | `../../../rsi-fb-002_261127-163052-eda5/ws` at `c8da9427466a837c6b34a8fa3ab1a892111c087c`, SHA-256 `d6336e412af374b2b1eb371622673f3f852432bfae92ffd05677d828b8cb79bc` |
| Control for both | [MEASURED] 106240, 0.840895 SOL, 14/14 timed. | `prior/submission.py`, SHA-256 `c6ed164c7847f4451b420d5ea346b31ca954dc5f3231b833f1d020126d45d837` |

- **Replay layout and launch** — [ESTIMATE] For dense card allocation, the expected matrix stride is `(4096, 1)` and the weight stride is `(1,)`. Verify both at runtime. Check the original arguments and the card's fresh-address timing buffers, which use shifts in multiples of 256 bytes, and log their observed offsets and alignment. The official grading records omit exception details and actual launch metadata.

| Case | Expected dense dispatch, derived from hash-verified source [ESTIMATE] |
| --- | --- |
| 107844, wl3 | Grid `(170,)`. One row per CTA, 4 warps, 1 stage. The dense source requires all four tensors to be contiguous BF16 on the destination CUDA device, with pointers aligned to 16 bytes. |
| 107464, wl0 | Grid `(28,)`. Four output slices per row, 8 warps, 1 stage. The dense source requires contiguous tensors with pointers aligned to 32 bytes. |
| 106240 control | wl3 has a 340-CTA grid and two slices per row. wl0 has a 28-CTA grid and four slices per row. Both use 256 threads per CTA and require contiguous tensors with pointers aligned to 32 bytes. |
