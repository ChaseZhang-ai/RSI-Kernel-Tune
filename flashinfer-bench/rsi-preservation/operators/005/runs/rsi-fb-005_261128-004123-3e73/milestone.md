# 005_gemm_n256_k7168 milestone

## 0. Problem statement and target

- Compute the DeepSeek-V3 MoE gate GEMM from the frozen SOL-ExecBench FlashInfer card. The full workload group and fixed dimensions are in Worked Example. The definition's PyTorch matmul is the correctness reference. Use `gpu_entry.sh correctness` and `gpu_entry.sh all` with the card's unchanged evaluator.
- The timing reference for this run is the frozen B200 board baseline `T_b`, aggregated across the full card. [MEASURED, frozen B200 board] Its device-window geometric mean is 0.014949060133160351 ms, archived in `arch_baseline.json`. The configured stop threshold is the geometric mean of the same board's frozen `T_SOL` values, rounded as in the task configuration. The archive has no reference NCU signature.
- [MEASURED, official B200 submission 104632] The campaign aims to reach or exceed the public leader's 0.915728 SOL with full coverage. [MEASURED, official B200 submission 106581] The starting source scores 0.669531 with full coverage. Official SOL and the local device-time stop threshold are separate readings reported by the campaign and the RSI driver, respectively. [Board snapshot](prior/baseline-b200.json) · [Campaign results](prior/B200_CAMPAIGN.json)

target_ms: 0.0014135234
target_window: device

### Hardware envelope

- Target NVIDIA B200 SM100/SM100a. Use GB300 SM103 for local correctness, compatibility and diagnostics. Model each instruction and precision path at a maximum of B200 capacity [ESTIMATE] 1.0, with any stricter physical limit applied locally. The compact cluster path uses FP16 operands and FP32 accumulation via warp MMA.
- B200 specification limits from `prior/HARDWARE.md` are 48 KiB default or 227 KiB opt-in shared memory per CTA, and 228 KiB per SM, including padding and live pipeline buffers. The limits are 65,536 32-bit registers per SM, 255 registers per thread, 64 warps, 2,048 threads and 32 CTAs per SM, and 1,024 threads per CTA. Use at most 8 CTAs per cluster. Respect SM100 TMEM allocation granularity and the 512-column (256 KiB) per-SM total across concurrent CTAs. Account for input, output, harness, workspace and native allocations under the 180,000,000,000-byte HBM budget with runtime headroom.
- Size persistent grids, split counts and per-SM workspace using the queried device count clamped by a positive `FK_TARGET_SMS` when supplied. The framework supplies the B200 limit of 148 locally. Derive the target architecture from the device in production and apply the tightest residency bound to the compiled launch metadata. [Hardware policy](prior/HARDWARE.md)

## 1. Problem contract (Math Spec)

- `run(A, B, C)` writes the destination `C` in the card's timed call. `A[M,K]`, `B[N,K]`, and `C[M,N]` are FP16 tensors. Each row of `B` is the weight vector for one output column. The destination uses the layout supplied by the caller.
- For every valid row `i` and column `j`, the mathematical result is `C[i,j] = sum_k A[i,k] * B[j,k]`, interpreted at the card's output dtype and checked against the definition's eager matmul. The call preserves its inputs.

## 2. Decision DAG + phase order

| Phase | Order | Goal |
| --- | --- | --- |
| M0 | `D0.1 → D0.2 → M0-gate` | Verify the full-coverage SM100 dispatch through the normal entry point and measure the TMA schedule and live sets before freezing the contract. |

## 3. Decision details

### D0.1 Full-coverage SM100 dispatch

- **Action** — Qualify the shipped full-coverage seed dispatch as the M0 foundation using an SM100 build check and a synchronized launch and dispatch probe, starting with the official failure and its neighboring controls in Worked Example.
- **Purpose** — Establish whether the affected specialization builds, is selected by the expected layout and row predicates, launches with legal resources, and completes synchronization. Preserve the best official full-coverage result as the control for any repair.
- **Trigger condition** — Run on entry to M0. [MEASURED, official B200 submission 107674] The latest completed trial scored 0.62966 and returned `RUNTIME_ERROR` for the workload named in Worked Example. Its campaign record gives the persistent-worker change and has an empty exception detail. The affected aligned, contiguous inputs select the seed's compact clustered MMA path. Establish the first failing stage before attributing the error to the worker change. [Campaign results](prior/B200_CAMPAIGN.json)
- **Cost** — One targeted build and launch diagnostic followed by full-card smoke and correctness. Clustered launches consume per-warp shared reduction space and cross-CTA exchange storage. Descriptor loads and FP32 accumulators consume pipeline and accumulator resources on the TMA paths. Check compiled resource use and residency against §0 on both architecture builds wherever metadata is exposed.
- **Depends on** — none.

**Resource-topology contract**

| Contract item | Seed contract and verification |
| --- | --- |
| Dispatch and ABI | One selected compute launch per nonempty call. Preserve direct row reduction, compact clustered MMA, regular and persistent Triton TMA, and the stride-aware path selected by layout or alignment. All paths write the caller's FP16 destination, with FP32 accumulators and partial reductions. Cross-kernel intermediate ABI and global partial workspace are both empty. Verify the executed branch and launch metadata with the probe and the destination with card correctness. |
| Intermediate consumption-path ledger | None. MMA results proceed to output reduction or the epilogue. No accumulator becomes an operand of a later MMA. |
| Native exchange buffers | The direct row reduction has a CTA-local FP32 warp-sum buffer with scalar write and read. Clustered MMA keeps its operand fragments and accumulators in registers, then lands FP32 warp partials in a padded CTA-local shared buffer with scalar writes and vector reads. Cluster owners receive peer partials through a separate shared mailbox using asynchronous vector writes and vector reads. The per-owner transaction barrier covers the peer exchange before epilogue reads. These are final reductions outside the MMA operand ledger. |
| Triton supply and live ranges | The descriptor path streams A and B tiles through compiler-managed TMA staging into a resident output-tile accumulator. Operand stages can overlap consumption and retire before reuse. The regular path uses a descriptor output store and the persistent path uses a masked pointer store. The stride-aware path uses masked pointer inputs where rows are partial and an output store that honors destination strides. Stage counts in Worked Example are starting values. Account for padding and simultaneously live buffers and accumulators through compiled metadata. |

**Verification and diagnostic**

- [SYNC: none] The decision fixes no explicit cross-role streaming handoff. The clustered route has a one-off output exchange and the TMA supply pipeline is compiler managed. [GATHER: none] Operand addressing is affine. [PHASE: none] Concurrent warp partials participate in the same reduction phase.
- [VERIFY: correctness] Request a probe through the existing GPU job channel. Build the exported native and Triton specializations for SM100/SM100a as appropriate to each toolchain. Run launches on the available SM103 GPU with its matching build. Use the card's dtype, layouts, allocator and stream behavior. For the failure and each control, record the shape, strides and alignment of A, B and C, the chosen specialization, grid, block, cluster dimensions and shared memory. Distinguish lowering or module-load errors from launch errors and from errors surfaced by separately synchronizing the launch stream. Exercise cold initialization and repeated launches. Keep diagnostic synchronization outside the timed entry point.
- Compare against the exact trial artifact if an approved, hash-matching copy is available. Otherwise preserve the missing exception detail as an open evidence gap and report what the seed reproduces. A successful SM103 launch or SM100 build leaves SM100 runtime pending for a changed artifact until an official B200 result arrives. If a defect is reproduced, isolate and repair the measured stage using general input properties for any dispatch change. A matching build, dispatch and synchronized launch on the exact tested source falsifies a deterministic failure at those stages under the tested conditions.

### D0.2 Measure the TMA schedule and live sets

- **Action** — Use the GPU probe channel to characterize the regular and persistent TMA specializations compiled from the hash-matched full-coverage seed for SM100 and record their paired schedule and live-set evidence before freezing the M0 topology.
- **Purpose** — Establish which operand deliveries and consumer work can overlap MMA and how much non-accumulator state that overlap keeps live. Keep the frozen, unprofiled board `T_b` in §0 as the timing baseline.
- **Trigger condition** — After dispatch qualification and before M0 closure. [MEASURED, official B200 submission 106581] The seed scored 0.669531 SOL with 17/17 workloads. The board archive has no NCU signature. [MEASURED, official B200 submission 107831] The latest completed trial scored 0.630355 with 16/17 timed and a runtime error on the case listed in Worked Example. Use the full-coverage seed for the TMA capture and the dispatch diagnostic to attribute that failure. [Seed record](prior/B200_CAMPAIGN.json)
- **Cost** — [ESTIMATE] One targeted evidence probe with separate captures for each TMA route and a matching SM103 launch check. Record compiled shared memory, registers, tensor memory where applicable, and spills. Check concurrent residency and the persistent grid against §0.
- **Depends on** — ⇐ D0.1.

**Paired evidence required for the TMA topology contract**

| Record for each executed route and segment | Required evidence from the hash-matched SM100 build |
| --- | --- |
| Issue order and wait targets | Record the actual MMA family and precision, TMA and MMA issue order, commits or arrivals, waits, and drain. Align consecutive iterations to identify each wait's tile, stage or barrier object, and the iteration that issued the awaited work. Record the prologue pre-warm depth and which addressing, supply, handshake, or epilogue work executes with which MMA chain in flight. Report an empty overlap window explicitly if observed. Account for the persistent output-tile boundary and mark a compiled boundary that the selected workload never takes. |
| Live sets for the same segments | With the same segment IDs, record the coexisting operand fragments, live accumulators and their storage, and non-accumulator temporaries. Report the peak simultaneously live non-accumulator working set in 32-bit register words per thread for each relevant role and segment. Include the peak's composition and any conversion that ends an upstream fragment's lifetime. Use these measured segment peaks as contract caps and account for spills separately. |

- [SYNC: none] The probe observes the compiler-managed pipeline under the existing handoff ruling. [GATHER: none] The TMA inputs use affine addressing. [PHASE: none] The decision measures the seed's existing consumer schedule.
- [VERIFY: correctness] Record [MEASURED, job] evidence with the seed hash, compiler version, target, specialization, workload, and launch metadata. Keep the SM100 disassembly and paired analysis in the probe report. Use the matching SM103 build on local hardware to confirm the route and synchronized completion and to collect repeated branch-specific NCU readings where available. Label runtime evidence with the actual device. Record wait depths as observations and freeze the tile wait and overlap relations with their paired live-set caps. Use barrier stalls for attribution.

### M0 Gate

- [ ] **Entry prerequisite** — A passing whole-machine smoke certificate on the delivery tree. The normal entry point must lower and complete synchronized launches for every workload in the frozen group. Include a stride-aware smoke case if the official inputs all select contiguous paths. [ESTIMATE] Require all 17/17 official cases in the smoke, matching the card's coverage and the seed's measured official coverage.
- [ ] **Correctness** [VERIFY: correctness] — The standalone `M0-gate` row must pass the card's complete correctness and integrity checks for all 17/17 workloads under §5. The smoke certificate covers launch completion. The gate covers numerical results.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — A recorded probe PASS must show the SM100 builds succeed and the failing workload and both controls each execute the expected native clustered specialization through `run` and synchronize successfully on local hardware. [ESTIMATE] Require 3/3 expected dispatch and launch matches and zero mismatches, based on the seed route and launch parameters in Worked Example. Capture the actual launch footprint in the probe. A numerically passing output from an unexpected branch leaves this line open pending attribution.
- [ ] **Architecture conformance** [VERIFY: correctness] — Check the probe's launch and available compiler resource metadata against the B200 limits in §0 and the seed topology above. Keep runtime architecture selection and the destination-passing signature valid through export. Any unexplained resource or dispatch mismatch requires investigation before closure.
- [ ] **Mechanism-verification line for D0.2** [VERIFY: correctness] — Require a recorded probe PASS for both TMA routes. The evidence must pair each SM100 schedule segment with its live fragments and cap, resolve each wait's tile and issuing iteration, and confirm dispatch and synchronized launch with the matching local build. An unresolved wait or an unpaired segment leaves the contract open.
- [ ] **TMA overlap backstop for D0.2** [VERIFY: ncu-direct] — Where local NCU yields a usable `tensor_pct`, require each delivered route to reach the low end of the corresponding repeated seed readings [MEASURED, job] on matched SM103 workloads and profiler settings. [ESTIMATE] Allow the observed seed run-to-run range as noise tolerance. If the counter is unavailable, record the collection gap and use the D0.2 probe verdict to verify the overlap relation.

| Ruling | Required evidence |
| --- | --- |
| PASS | Record one line with the mechanism and its [MEASURED, job] reading. |
| DEFERRED | Requires measured reference reachability in the same envelope, measured insensitivity to local levers with a mechanism explanation, and a named later gate whose mechanism can falsify the explanation. Every handoff renews all three conditions. Resolve each deferral at the last gate as PASS or INFEASIBLE. Correctness, structural completion, and levers already owned by this phase require a ruling here. |
| INFEASIBLE | Give a metric-by-metric reference comparison and use the stop procedure in §6. |
| N/A | Remove a line only when structural inapplicability surfaces at runtime. |

## 4. Known dead ends

- The current trajectory has no student readings. [MEASURED, official B200 submissions 107674 and 107447] Both worker-cap variants produced incomplete official coverage and failed the workload under investigation. The campaign logs provide no runtime exception detail. Keep the two source hashes distinct and use the targeted diagnostic before retrying the change. [Campaign results](prior/B200_CAMPAIGN.json)

## 5. Global correctness / performance gate

- The card requires the correct shape and FP16 destination, fresh inputs, output sanity and the unchanged integrity checks on every workload. Its evaluator uses absolute and relative tolerances of 0.01 each and requires a matched ratio of at least 0.99 per output check, with an element matching when `abs(C - ref) <= 0.01 + 0.01 * abs(ref)`. These are frozen card settings from `eval/leaderboard.py`.
- M0 closes on smoke, correctness, architecture conformance and mechanism evidence. The §0 device target applies to the whole RSI run. Use the unchanged full-group device-window geometric mean for the RSI reading and official B200 SOL with full coverage for ranking and promotion. Local results qualify correctness and compatibility and diagnose failures. A new official submission requires all workloads to time successfully before it can replace the confirmed seed.

## 6. Rules

- Follow the DAG and freeze the destination-passing API and resource topology at M0 closure. Keep delivery granularity free within the dependency constraints. Submit the gate as a separate row. Record one sourced measurement per delivery after green and record build-phase checkpoints as NEUTRAL with the relevant local probe evidence.
- For each newly mounted high-risk launch mechanism, run whole-machine smoke before mounting another. If the same bundle fails whole-machine twice in a row, isolate its changes for the next attempt and smoke each mount. A temporary downgrade after that trigger uses the policy placeholder and restoration ledger, which must be cleared for closure.
- Keep the measured best-tree watermark after green, within the harness noise allowance. A declared companion group's intermediate performance is settled at the phase gate. Bundle records name all decision IDs joined by `+` and list shared knobs and budgets. A reverted bundle is one failed combination. Retry individual members for attribution or document a changed precondition before repeating the combination.
- Mark observed evidence [MEASURED] with its job or official record. Mark predictions and analytically derived expectations [ESTIMATE] with their basis. Keep compiler or disassembly transcriptions as report evidence.
- Read the workspace `kernel.py`, the approved `prior/` seed and records, the card and read-only harness, and the hardware KB. Restricted reference source locations and other branches are off limits. Preserve source license and attribution for permitted reuse. Use public material for mechanisms in your own words and certify new hardware-interface examples on GPU under KB rules. Copied public code, kernel bodies in the milestone, and use of restricted source void a delivery. Preserve the harness and its integrity checks.
- An INFEASIBLE ruling requires a metric-by-metric comparison and a blocked reachability counter-proof. A reference that meets the metric in the same envelope establishes reachability. Stop through the meta diagnosis channel with `cause_class: INFEASIBLE` only when the policy's `floor_opt > 1.20 × target` test is satisfied.

**Template B — Tightness rules for performance metric lines**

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

- Frozen card axes `N=256` and `K=7168`. The workload group is indexed in card order.

| Workloads | M in card order |
| --- | --- |
| wl0–wl7 | 1, 32, 80, 901, 16, 15, 14, 4 |
| wl8–wl16 | 14104, 11948, 63, 58, 57, 56, 55, 54, 53 |

**Seed parameters from the shipped source**

| Dispatch predicate | Path | Tile and starting launch values |
| --- | --- | --- |
| Empty M | Return | No launch |
| A, B or C noncontiguous or below 32-byte alignment | Stride-aware Triton | M/N/K tile 32/32/64, 4 warps, 3 stages |
| M = 1 | Direct row reduction | 2 outputs per CTA, 448 threads |
| 2 ≤ M ≤ 8 | Clustered MMA, swapped operands | M/N tile 8/16, 7 CTAs per cluster, 8 warps |
| 9 ≤ M ≤ 16 | Clustered MMA | M/N tile 16/8, 7 CTAs per cluster, 8 warps |
| 17 ≤ M ≤ 32 | Clustered MMA | M/N tile 16/16, 7 CTAs per cluster, 8 warps |
| 33 ≤ M ≤ 64 | Clustered MMA, peer-only exchange | M/N tile 32/16, 7 CTAs per cluster, 8 warps |
| 65 ≤ M ≤ 128 | Clustered MMA | M/N tile 32/32, 8 CTAs per cluster, 7 warps |
| 129 ≤ M ≤ 1024 | Regular TMA, swapped operands | M/N/K tile 32/64/128, 4 warps, 4 stages, descriptor store |
| M > 1024 | Persistent TMA | M/N/K tile 128/256/64, 4 warps, 4 stages, masked pointer store |

**First diagnostic cases**

| Role | Workload | Official evidence |
| --- | --- | --- |
| Failure | wl6, M=14, `3c3312fb-b5c2-41f0-b455-9d03ef097fdc` | [MEASURED, submission 107674] `RUNTIME_ERROR`, 16/17 timed. Also failed in submission 107447. |
| Neighbor control | wl5, M=15, `8c643a08-3789-4433-b00c-89485a14e9fa` | [MEASURED, submissions 107674 and 107447] The case timed in 107674 and failed in 107447. |
| Full-tile control | wl4, M=16, `0aacc5e7-fb31-4557-bec0-ca650771c1ec` | [MEASURED, submissions 106581 and 107674] The case timed in both. |

- [ESTIMATE] For aligned contiguous inputs, all three cases select the 16/8 clustered specialization with a grid of 224 × 1 × 1 CTAs, 256 threads per CTA, 7 CTAs per cluster and 8,192 bytes of dynamic shared memory per CTA plus the compiled static allocation. These values come from the seed's tile, spatial grid and padded FP32 warp reduction footprint. The controls vary row predication while holding the launch shape fixed.
- [ESTIMATE] The persistent tile grids on the two large official cases contain 111 and 94 output tiles from the seed parameters, both under the local B200 scheduling limit of 148. Compare the actual failing branch and build and launch stages before diagnosing a persistent-grid issue.

**D0.2 evidence cases**

| Seed route | Card cases |
| --- | --- |
| Regular TMA | [ESTIMATE, seed dispatch and card] wl3, M=901 |
| Persistent TMA | [ESTIMATE, seed dispatch and card] wl8, M=14104 and wl9, M=11948 |

- [MEASURED, official B200 submission 107831] The failure UUID `00dcf020-d394-49fe-bec8-6071a4043eec` maps to wl14, M=55 on the frozen card. [ESTIMATE, seed dispatch] Aligned contiguous inputs select compact clustered MMA for this case. [Frozen card](eval/leaderboard/problem.json)
