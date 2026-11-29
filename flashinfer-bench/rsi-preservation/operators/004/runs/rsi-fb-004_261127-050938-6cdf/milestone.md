# 004_gemm_n128_k2048 milestone

## 0. Problem statement and target

Compute destination-passing FP16 GEMM over the frozen workload group in `eval/leaderboard/problem.json`. The row count varies. The Worked Example lists the card dimensions and workloads.

The architecture timing reference is the SOL-ExecBench board's `T_b` group geometric mean [MEASURED, `arch_baseline.json`]. The board's PyTorch definition is the correctness judge. `eval/bench.py`, `eval/leaderboard.py` and `window.toml` define the evaluation. The device window is the single-call CUPTI kernel span with the board's L2 flush before each timed call. The device-time goal is the measured board reference divided by the governor's equivalence ratio, as calculated in the Worked Example.

target_ms: 0.0087312944169877
target_window: device

Develop on clock-locked GB300 and target B200 for official grading. Query the active device's capability, SM count and opt-in shared memory limit. Compile from portable source for the active target. The Worked Example gives the run's architecture and clock settings. The supplied board baseline carries timing but no architecture counters or measured compute and bandwidth peaks.

## 1. Problem contract (Math Spec)

The frozen entry is `run(A, B, C)`. `A[M,K]`, `B[N,K]` and the caller-owned `C[M,N]` are row-major FP16 tensors on the same device. For each valid row `m` and column `n`, `C[m,n] = sum_k A[m,k] * B[n,k]`, rounded to the output dtype. Each call writes the full destination on the caller's stream, with both inputs preserved. Accumulation precision and residency are decided in §3. For a wrong output, check B's orientation, reduction coverage, the partial-sum merge and the final row mask.

## 2. Decision DAG + phase order

`M0` → `M0-gate`. `D0.1` freezes the entry and establishes the small-row build. `D0.2 ⇐ D0.1` covers the register-fed middle regime and `D0.3 ⇐ D0.1` covers the staged large regime. The latter branches share the entry contract and can build independently. All decisions must be delivered before the gate row.

**Evidence**. `arch_baseline.json` supplies the board timing anchor in §0. The local starting `kernel.py` is the implementation described by `prior/submission.py`. Its small-row NCU footprint in job `1795756214` [MEASURED] and the scoped large-row seed profiles in the Worked Example [MEASURED] supply same-device architecture checks. Those profiles describe the seed on GB300. Compare official latency only against the frozen board reference. `prior/baseline-b200.json` records a missing timing activity for the largest workload [MEASURED]. Its partial run provides neither a complete group time nor a cause for the missing activity.

## 3. Decision details

### M0 — build and verify the warm-start architecture

Each row regime owns the complete K reduction inside one kernel launch per nonempty call. Freeze the dispatch partition, output ownership and FP32 reduction, with each implementation branch writing the DPS destination directly. The cross-kernel intermediate ledger has no entries.

#### D0.1 Freeze DPS dispatch and certify the small-row build

- **Action**: Start from the in-tree `kernel.py`, preserve `run(A, B, C)` and validate the existing small-row vector reduction specialization on the caller's stream.
- **Purpose**: Supply an executable first build and keep enough independent output-column CTAs in flight when the row count is too small to fill matrix tiles.
- **Trigger condition**: Start here on the empty trajectory. The small-row regime uses the row-count cutoff in the Worked Example. The empty row count returns without dispatch.
- **Cost**: Each CTA owns one output column and a short row group, reuses that B row across the group and splits K across lanes. FP32 warp reductions use a compact shared partial-sum exchange before the final FP16 store. The narrow ownership replicates A reads across CTAs.
- **Depends on**: None.

**Build self-check**. Compile `kernel.py` with `python -m py_compile kernel.py`. Submit a `PROBE_REQUEST` from `notes/` that calls `run` with the frozen small-row shapes covering both group sizes, including the representative. Allocate `C` with the card's shape and dtype, call on the active CUDA stream, and synchronize before emitting `PROBE PASS max_diff=n/a`. Report the branch and capability with the probe. [VERIFY: correctness] for the DPS and precision contract. [VERIFY: ncu-direct] for CTA ownership. [SYNC: none] [GATHER: none] [PHASE: none]. The block-local reduction has no separate streaming producer role.

#### D0.2 Certify the middle-row warp MMA path

- **Action**: Retain the middle-row CTA output tiles with K split only across warps within each CTA and finalize each tile from its FP32 warp partials.
- **Purpose**: Reuse operands across a matrix tile while keeping the reduction local to the CTA and the output tile uniquely owned.
- **Trigger condition**: The actual M falls between the vector and staged regimes in the Worked Example. Exercise each configured middle-row tile and a partial M tile in the probe.
- **Cost**: FP16 warp MMA consumes A and B fragments held in registers. Keep the FP32 accumulators and the current unrolled group of operand slices live together. The shared exchange holds one FP32 fragment per warp and output fragment for final reduction. Wider tiles increase fragment pressure and shared storage. A spill or incorrect tail falsifies the starting configuration on that target.
- **Depends on**: ⇐ D0.1.

**Build self-check**. Launch and synchronize each middle-row specialization through `run` with the fixed examples and record `PROBE PASS max_diff=n/a`. Check the expected CTA ownership with a scoped profile if the launch geometry differs from the seed's grid formula. [VERIFY: correctness] for the partial sums and tail. [SYNC: none] [GATHER: none] [PHASE: none]. Peer warps do input load and MMA, followed by a block-local epilogue exchange.

#### D0.3 Certify the staged large-row path and target portability

- **Action**: Keep the staged Gluon large-row path with distinct supply, matrix and store roles, descriptor-fed shared operand stages, FP32 tensor-memory accumulators and a direct FP16 epilogue. Bound the persistent grid by the queried SM count and the number of row tiles.
- **Purpose**: Keep the complete output-column span per row tile and overlap input supply, MMA and writeback with bounded on-chip storage.
- **Trigger condition**: M reaches the staged regime. Check both starting tile regimes at their real card shapes. The largest workload needs explicit launch and timing coverage because its archived B200 timing activity is missing.
- **Cost**: Each input stage reserves one A tile and one B tile plus ready and release state. Output slots reserve FP32 tensor memory with their own completion and release state. Derive input payload from both descriptor tiles and the starting stage count, then compare the compiled total with the device's shared memory budget. Leave allocation to the compiler and end the FP32 epilogue live range after conversion and store. Inspect local-memory traffic if register pressure rises.
- **Depends on**: ⇐ D0.1.

**Topology contract** [SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none]. One consumer handles matrix work. The CTA owns a row tile and the full output width, with the accumulator stationary in tensor memory in column-by-row tile order until the tile is complete. The epilogue writes the row-major destination. Each supply stage feeds one K-step's MMA. The consumer waits for the current operand stage and releases it on retirement so the producer can refill the slot from the previous ring turn. The producer can fill free operand slots ahead at startup. The epilogue waits for the completed current output tile and releases its slot after the tensor-memory read. The matrix role waits for that slot's previous owner before reuse. Stage count is a starting value within this topology. The seed launches this schedule on SM103 and lowers it for SM100 at both card tile regimes [MEASURED, profile and compile evidence in the Worked Example].

**Intermediate consumption-path ledger**. No MMA result is consumed as an MMA operand. The small and middle shared exchanges only feed FP32 reduction, with lane stores and peer loads. The large shared operand buffers are endorsed by the A and B feed paths. Both use bulk descriptor copies into shared memory and descriptor reads into MMA. The final tensor-memory read feeds the FP16 output store. These access families come from the seeded source. The staged launch footprint and tensor activity can falsify the expected resource family, and the full output judge checks the reuse, masking and precision contract.

**Build self-check**. Request a whole-path launch probe on both staged tile regimes with synchronization and a branch report. Verify lowering for SM103 locally and cross-check SM100 production lowering using the same descriptor and layout signatures. Record the actual compiled capability, launch and resource use. Where the SM103 route cannot lower on SM100, certify a working SM100-compatible Triton route under the same DPS contract. A B200 timing-activity miss with a completed launch is a timing-coverage issue until the frozen card reports a numerical failure or further evidence identifies the cause. [VERIFY: correctness] for tile completion and tails. [VERIFY: ncu-direct] for the staged footprint.

### M0 Gate

- [ ] **Entry prerequisite**. The same tree already holds a passing whole-machine smoke certificate. Call and synchronize every delivered dispatch specialization at its real card shapes, including the largest. Record the probe job and `PROBE PASS max_diff=n/a` before submitting `M0-gate` alone.
- [ ] **Correctness** [VERIFY: correctness]. The unscoped frozen card passes every workload under §5. Verify that both GPU target routes have build evidence and that all workload rows have a finite, positive device-window reading, including the largest. Record timer provenance and coverage with the aggregate.
- [ ] **Architecture conformance** [VERIFY: ncu-direct]. The representative small-row workload launches the expected column-by-row-group grid. Both staged witnesses show one staged kernel per call, the SM-capped row-tile grid and the compiled shared allocation consistent with the staged operand budget in the Worked Example. A missing or extra launch, broken coverage or a different ownership grid falsifies the corresponding contract.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct]. On the locked GB300, the two staged witnesses reach the `tensor_pct` lower bounds in the Worked Example and exhibit no local-memory spill sectors [ESTIMATE, bounds derived from the local seed signatures]. This checks that the staged route engages the tensor pipe and keeps its working set on chip. Use scoped NCU with `gpu_entry.sh ncu` when the automatic profile only samples the small-row workload. A miss calls for inspecting the role schedule and live ranges before closure.
- **Sync mechanism diagnosis** [VERIFY: ncu-direct]. Compare `stall_barrier` on each staged witness with its same-shape seed median [MEASURED, scoped seed profiles]. A value above `1.25 ×` the median [ESTIMATE, policy reference band] triggers a check of operand and output slot wait targets. Use this comparison for attribution under §5.

Use the four-state ruling for each gate line. **PASS** records the measured value and job in one line. **N/A** removes a line only when runtime evidence establishes structural inapplicability. **DEFERRED** requires measured reference reachability in the same resource envelope, measured local lever non-response with an explanation and a named later gate with a falsification test. M0 has no scheduled receiver. **INFEASIBLE** requires the proof in §6. Correctness and architecture completion are binary. The local M0 closure assesses correctness and the architecture checks above. The run target in §0 governs the whole-group latency objective.

## 4. Known dead ends

The student stopped at iteration zero before any evaluation. No failed optimization decisions have been established. See §2 for the archived B200 timing-activity gap.

## 5. Global correctness / performance gate

- **Correctness**. Use `correctness.pass` and each workload verdict from the frozen SOL-ExecBench judge. It checks FP16 output shape and dtype, finite values, nonzero response for nonzero reference output and the card's element-wise tolerance and matched ratio. The checker constants are in the Worked Example.
- **Performance**. Use the unscoped `performance.device_median_ms` geometric mean over the complete card, with `device_window_basis = cupti_kernel_span`; report the per-workload results and timer basis. Compare the whole-group value to §0 on the matching window. A launch, timer or missing-activity failure leaves coverage unresolved. Official B200 results establish score and full workload coverage.
- **Signal health**. Unexpected grid or launch count points to dispatch and tile ownership. If the staged tensor metric falls, check that supply overlaps an in-flight matrix operation, that waits refer to the correct ring turn and that output reuse is safe. Inspect `stall_barrier` only on matching workload and hardware. Local-memory traffic points to excess live operand or epilogue fragments. Check computed shared payload and compiler overhead against the resource envelope before interpreting a launch failure.

## 6. Rules

- Follow the dependency order and keep the frozen card, signature, DPS semantics and M0 resource topology. Shape parameters come from the card and the Worked Example. Report each build self-check separately from the full gate. Build-phase deliveries are `NEUTRAL` until whole-machine correctness passes. After green, record one evaluation per changed tree and keep the best within measurement noise. A notes-only gate may reuse that tree's last KEEP reading after green.
- Choose delivery granularity within the DAG. A multi-decision delivery joins IDs with `+` and records the shared register, shared-memory and synchronization costs. A reverted bundle is evidence about that bundle. Land the gate in its own row. Mount newly introduced launch-risk mechanisms individually and smoke after each mount.
- If the same multi-decision bundle fails a whole-machine run twice in a row, unbundle it for the retry. Temporarily simplify the failing mechanism only in response to that trigger. Track any such delivery with `[PLACEHOLDER: D<x>.<y> → <real form>]`, then restore independent mechanisms individually with `[RESTORED: D<x>.<y>]`. Clear the placeholder ledger before M0 closes.
- Label readings `[MEASURED]` with their source and bounds or starting hypotheses `[ESTIMATE]` with their basis. Keep the timing reference, local architecture readings and official score distinct.
- Read the workspace, the supplied `prior/`, permitted local knowledge trees, `hw_kb/triton/` and local toolchain documentation under the harness permissions. The active seed is already in `kernel.py`. `prior/SOURCES.json` records an unknown licence for the archived source, so rely on the in-tree seed and the documented architecture observations. Copy code from other priors only when the licence permits it. Reference and oracle source trees, other submissions covered by the deny list and copying online code into the milestone, KB or probes are forbidden. The harness rejects forbidden reads and delivery changes to the frozen evaluator. Keep kernel bodies out of this milestone.
- **INFEASIBLE** requires a metric-by-metric reference comparison and a reachability counter-proof. Request the stop through meta diagnosis `cause_class: INFEASIBLE` only for BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, policy threshold]. The driver owns the run stop.

**Tightness rules for performance metric lines** (template §B)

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

## Worked Example

- **Frozen card** [MEASURED, `eval/leaderboard/problem.json` workload manifest]. `N=128`, `K=2048`. M in `wl0` through `wl24` order is `6, 1, 34, 17, 952, 16, 172, 16294, 12251, 64, 63, 2, 93, 4, 289, 5, 25, 8, 492, 14915, 32, 12853, 11006, 8828, 128`.
- **Timing and target** [MEASURED, `arch_baseline.json`]. The B200 device reference is `0.01047755330038524 ms` over all 25 workloads. `0.01047755330038524 / 1.20 = 0.0087312944169877 ms` [ESTIMATE, governor target derived from the measured reference], matching `student/governor_ledger.jsonl`. The incomplete prior's `wl7` timing has outcome `timing activity missing` [MEASURED, `prior/baseline-b200.json`].
- **Hardware** [MEASURED, run target specification and locked local NCU profile]. GB300 uses `SM103` / `sm_103a` and 152 SMs. Official B200 uses `SM100` / `sm_100a` and 148 SMs. Local clock readback is 1500 MHz graphics and 3996 MHz memory. Compare compiled shared bytes with the queried per-CTA opt-in limit on both targets.
- **Card judge** [MEASURED, frozen settings in `eval/leaderboard.py`]. `max_atol = 1e-2`, `max_rtol = 1e-2`, `required_matched_ratio = 0.99`. An element matches if `abs(C - C_ref) ≤ 1e-2 + 1e-2 * abs(C_ref)`. The card draws 10 correctness rounds per workload.
- **Seed dispatch starting values** [ESTIMATE, transcribed from in-tree `kernel.py`, with launch witnesses in the next table]. These rows describe the seed geometry. The stage values are starting levers.

| M range | Path and CTA geometry | Example smoke workloads |
| --- | --- | --- |
| `1–8` | Vector reduction, 8 warps, one column by 2 rows, except `M=2` uses one row per CTA | `wl0`, `wl1`, `wl11` |
| `9–64` | `B_M=8`, `B_N=8`, 16 warps | `wl2`, `wl10` |
| `65–128` | `B_M=16`, `B_N=8`, 16 warps | `wl12`, `wl24` |
| `129–512` | `B_M=16`, `B_N=16`, 16 warps | `wl6`, `wl18` |
| `513–2047` | `B_M=16`, `B_N=32`, 8 warps | `wl4` |
| `2048–9216` | Gluon `B_M=64`, `B_N=N`, `B_K=128`, 4 input stages | `wl23` |
| `≥9217` | Gluon `B_M=128`, `B_N=N`, `B_K=64`, 6 input stages | `wl7` |

- **Derived footprint** [ESTIMATE, seed shapes and dtype sizes]. Small-row grid `(N, ceil(M/R), 1)` with `R` the CTA row group. Middle-row grid `(ceil(N/B_N), ceil(M/B_M), 1)`. Staged grid `(min(SM_count, ceil(M/B_M)), 1, 1)`. Each staged variant starts with 4 store warps, 1 supply warp and 1 matrix warp, and 2 FP32 output slots. FP16 input payload is `stages × (B_M + N) × B_K × 2 bytes`, or `196608 B` per CTA in both variants. Compiled allocation also includes barrier state and compiler overhead.
- **Locked GB300 seed profiles** [MEASURED]. Small-row job `1795756214` and scoped runs on the unchanged seed with `FK_LB_WORKLOAD_SCOPE=wl7 bash gpu_entry.sh ncu` and `FK_LB_WORKLOAD_SCOPE=wl23 bash gpu_entry.sh ncu` on 2026-11-27. Each row reflects 8 captured launches. Pipe and stall values are medians. These NCU readings are architecture evidence for the seed on GB300.

| Workload | Kernel grid | Threads/CTA | Static / dynamic shared bytes | `tensor_pct` | `stall_barrier` (warps per issue-active cycle) | Local load / store sectors |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `wl0` | `(128, 3, 1)` | 256 | `64 / 0` | `0%` | `1.09` | `0 / 0` |
| `wl7` | `(128, 1, 1)` | 256 | `0 / 196884` | `20.795%` | `7.475` | `0 / 0` |
| `wl23` | `(138, 1, 1)` | 256 | `0 / 196852` | `14.93%` | `7.255` | `0 / 0` |

- **M0 staged lower bounds** [ESTIMATE, 80% of the same-device seed `tensor_pct` medians, rounded down]. Use `wl7 ≥ 16.63%` and `wl23 ≥ 11.94%`. The margin allows compiler and launch variation while screening for a collapsed pipeline. The staged gate expects `0 / 0` local load/store sectors, as measured on both seed witnesses. Compare compiled shared bytes against the payload plus observed overhead at the starting stage count and the queried device limit.
- **SM100 seed compile check** [MEASURED, local cross-compilation on 2026-11-27]. The native dispatch built with `nvcc -arch=sm_100`. Triton 3.6.0 produced `sm_100a` cubins from the seed's Gluon entry with the `wl7` and `wl23` descriptor layouts, with `196884 B` and `196852 B` of shared allocation respectively. The check establishes compiler support. Official B200 launch, numerical and timing coverage require the frozen-card run on B200.
