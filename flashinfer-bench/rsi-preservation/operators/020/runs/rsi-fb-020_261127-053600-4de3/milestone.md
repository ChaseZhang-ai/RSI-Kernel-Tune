# rsi-fb-020 milestone

## 0. Problem statement and target

- **Operator** — DeepSeek grouped block-scaled FP8 MoE. One call takes routing logits and bias, quantized token activations and local expert weights with scales, a local expert offset, and a routing multiplier. It writes this shard's BF16 contribution into the caller's destination.
- **Scope and judge** — The full workload group and its layouts come from `eval/leaderboard/problem.json`. The eager definition supplies the numerical reference. `eval/bench.py` runs the card judge and device timing, and `eval/ncu_run.py` is the standalone launch profiler. The two call boundaries and destination-passing convention are fixed by `window.toml`.
- **Reference time** — [MEASURED] `arch_baseline.json` records the B200 SOL-ExecBench scoring reference at **4.842529581887931 ms** device-time geomean for the full group, with basis `cupti_kernel_span`. [ESTIMATE] The configured threshold corresponds to approximately **43.9116×** the reference throughput, from reference time divided by threshold.
- **Hardware** — Grade on B200 SM100/SM100a. Develop on GB300 SM103 under the locked runner. Enforce the B200 resource and scheduling limits in `prior/HARDWARE.md`. Worked Example records the concrete ceilings.
- **Target provenance** — [ESTIMATE] The configured acceptance threshold comes from the run's policy event in `student/governor_ledger.jsonl`. The driver applies it to the full-group device-time geomean. M0 closes on correctness and architecture evidence.

target_ms: 0.1102790173
target_window: device

## 1. Problem contract (Math Spec)

Let `T` be the token count, `E` the global expert count, `L` the local expert count, `H` the hidden width, `I` the intermediate width, and `Q` the block-scale width. Let `b(j) = floor(j/Q)`.

| Card inputs and destination | Layout and dtype |
|---|---|
| Routing logits, routing bias | `[T,E]` FP32 and `[E]` BF16 |
| Hidden states, hidden scales | `[T,H]` E4M3FN and block-major `[H/Q,T]` FP32 |
| Gate/up weights and scales | Expert-major `[L,2I,H]` E4M3FN and `[L,2I/Q,H/Q]` FP32 |
| Down weights and scales | Expert-major `[L,H,I]` E4M3FN and `[L,H/Q,I/Q]` FP32 |
| Local offset, routing multiplier | Scalars, INT32 and FP32 respectively |
| Output | `[T,H]` BF16 destination |

- **Routing** — For each token, let `s = sigmoid(logits)` and rank by `s + bias`. Score the fixed contiguous expert groups by the sum of their highest biased scores, retain the configured number of groups, and take the configured number of experts from those groups. Each selected expert receives `routing_multiplier × s[e] / (sum(s[selected]) + epsilon)`. The normalization covers all selected experts before the local slice is applied.
- **Dequantization** — An activation element at `[t,h]` is its FP8 value times the scale at `[b(h),t]`. A weight element at `[e,j,k]` is its FP8 value times that weight tensor's scale at `[e,b(j),b(k)]`.
- **Expert and output** — With the dequantized operands, project a token against each selected local expert's gate/up weights. Split that result into its first half `u` and second half `v`. The intermediate is `u × SiLU(v)`. Project the intermediate against the expert's down weights and sum the local results per token with their routing weights. Cast the sum to BF16. An empty local selection contributes zero.

## 2. Decision DAG + phase order

| Phase | Order | Delivery |
|---|---|---|
| M0 | `D0.1 → D0.2 → M0-gate` | Establish the staged seed, certify its grouped GEMM schedule and liveness, and close M0 with a separate gate row. |

- **Performance anchor** — Use the full-group board reference in §0. The card has no same-job timed reference.
- **Mechanism anchor** — The board reference has no NCU signature in `arch_baseline.json`. [MEASURED, job 1795757948] The standalone GB300 setup capture profiles the staged seed on the representative sparse workload. Use its launch and stall observations for seed conformance only. The capture supplies profiler evidence for that workload and the M0 smoke and correctness certificates must come from the delivered tree.
- **Seed and comparison** — `kernel.py` is byte-identical to the packaged init seed identified by `prior/SOURCES.json` and the standalone evaluation hash in `prior/baseline-b200.json`. [MEASURED] The supplied B200 snapshot records verified standalone SOL **0.932109** with complete coverage and public leader SOL **1.0**. Use a fresh official B200 evaluation to establish the delivered tree's score and coverage.

## 3. Decision details

### M0 — Seed architecture and first runnable version

### D0.1 Adopt the staged seed

- **Action** — Bring the preloaded Triton seed through the card entry point with its routed-expert data flow and B200-safe persistent scheduling.
- **Purpose** — Establish a measured foundation with local routing, block-scaled FP8 tensor projections, and full-workload correctness.
- **Trigger condition** — Start here when the lineage has no recorded M0 delivery. Establish the complete producer-to-consumer chain through `run` and certify its launches before submitting the gate.
- **Cost** — [ESTIMATE] Global storage scales with the route-capacity bound, expert metadata and token output size. FP32 block promotion and output accumulation extend accumulator lifetimes, the residual activation representation increases down-projection operand work, and routing and scatter use atomics. B200 launch bounds apply to every compiled variant.
- **Depends on** — None. Root decision.
- **Verification** — [VERIFY: ncu-direct] Launch footprint and tensor activity, with the applicable probe checks in the gate.
- **Orchestration** — [SYNC: none] The inter-kernel handoffs follow the stream and the grouped projections use compiler-managed staging within each CTA. [GATHER: serial] Expert-tile and routed-row metadata determine the addresses before the dependent operand stream. The metadata is loaded per tile or row batch before the reduction, so its startup cost is amortized across the tile's reduction blocks. [PHASE: none] The seed has no separately scheduled peer consumer warpgroups.

#### M0 topology contract

- **Stage order** — Initialize counts and token accumulator, route, plan expert tiles, project gate/up, form and quantize SwiGLU, project down with weighted scatter, and cast into the destination. Use stream order to publish each intermediate. The initialized accumulator is the sole output reduction destination before BF16 writeback.
- **Tile and precision policy** — An expert row tile and an output-column tile own each grouped projection CTA. Plan tile ownership from the actual per-expert counts and guard unused capacity. Keep FP8 operands for each block dot, promote the block partial by the input and weight scales into an FP32 running tile, and apply FP32 route weights in down-projection scatter. Keep the seed's sparse orientation and its standard orientation for the remaining workloads. Use the seed's direct and persistent SwiGLU regimes and starting parameters in Worked Example.
- **Persistent scheduling** — Use the device's queried SM count, capped by `FK_TARGET_SMS` when the runner supplies it. Apply the cap to the persistent activation grid and retain the queried count on the official grader when the override is absent. Keep the architecture selected at runtime.
- **Issue and liveness** — The per-tile metadata and token gather indices precede dependent operand loads. Each reduction consumes its current `Q`-wide block and promotes its partial before reuse. The dot stage and its consumer both advance by one scale block. Keep one running FP32 tile and the current FP32 partial live, bounded by [ESTIMATE] `2MN` logical FP32 elements for row tile `M` and column tile `N`. Each staged operand set holds [ESTIMATE] `Q(N+rM)` FP8 values before compiler padding, with `r` equal to the input's FP8 term count. Route maps and the two projection handoffs use global workspace. Within each CTA, account for lowering-generated shared memory, tensor memory, compiler register allocation and spills from compiled metadata. The setup capture supplies short-workload shared-memory sizes, with access atoms and wait targets unavailable. There is no explicit cross-role wait or pre-warm contract in this seed.
- **Intermediate consumption-path ledger** — None for a direct MMA-result-to-MMA-operand exchange. The first projection passes through a separate SwiGLU transformation and requantization before the down projection. A measured extra inter-stage exchange or extra reduction launch falsifies the specified handoff.

| Global intermediate [ESTIMATE, staged seed source] | Producer and initialization | Layout, consumer and ordering |
|---|---|---|
| Counts, token slots and mixture weights | Host allocates. Initialization clears counts. Routing appends into expert slots with atomic count updates and writes token IDs and FP32 route weights. | Expert-major token slots. Planning reads counts, grouped projections read valid slots. The routing launch completes before either reader. |
| Row and tile plan | Host allocates. Planning writes expert row and tile offsets, total counts and live tile owners. | INT32 expert-offset vectors and tile-owner list. Projection CTAs and SwiGLU read after planning. |
| Gate/up projection | Host allocates. The first projection writes all live rows. | Packed expert-row-major FP32 gate/up pairs. SwiGLU reads only live rows after the first projection. |
| Activation and scales | Host allocates. SwiGLU writes block-interleaved E4M3FN residual terms and one shared FP32 scale per routed row and activation block. | Packed expert rows and block-major scales. The down projection reads the written rows and combines the terms under the shared scale. |
| Token accumulator | Host allocates. Initialization clears it and the down projection accumulates weighted values with FP32 atomics. | Token-major FP32. The final cast reads after the scatter launch completes. |

### D0.2 Complete the staged GEMM schedule and liveness contract

- **Action** — Certify the issue order, wait targets and coexisting fragments of both grouped projections on the delivered staged seed. Use the paired segments below and record the pre-warm, steady-state overlap or drain, and epilogue for each lowering. Treat the per-segment caps in Worked Example as reference live-set bounds for the measured seed specializations.
- **Purpose** — Freeze the GEMM producer-to-consumer schedule and its resource cost together before closing M0.
- **Trigger condition** — After D0.1 delivers the staged path, capture both projection lowerings and the matched GPU counters before submitting M0-gate. Cover the sparse and standard GEMM regimes. For the persistent activation dispatch, confirm the grouped GEMMs use the standard schedule.
- **Cost** — [ESTIMATE, based on the staged seed] Reporting and measurement only. Count live operand, scale, descriptor and address words by segment, and budget shared staging and tensor-memory capacity separately at the strictest B200 residency limit. The measured standard path keeps younger copies outstanding during current work, while sparse down projection pays for same-block partial transfers between residual terms.
- **Depends on** — D0.1.
- **Verification** — [VERIFY: ncu-direct] Use matched tensor activity and local load/store sectors at M0-gate. Attach the actual compiled issue/wait and liveness report as evidence alongside the counters.
- **Orchestration** — [SYNC: none] The waits below are compiler-lowered, intra-CTA dependencies. [GATHER: serial] Resolve expert ownership and dependent token or packed-row addresses before operand supply. [PHASE: none] The projections use no separately scheduled peer consumers.

| Segment | Issue order, wait target and overlap | Fragments allowed to coexist |
|---|---|---|
| Sparse entry | Resolve owner, row validity and activation/output addresses. Enter the reduction without issuing a future block in the prologue. | Tile/row metadata, masks, address state and the initial running sum. |
| Sparse staging and MMA | Stage the current block's weight and activation fragments. Issue and commit the tensor-memory chain for the current block. In down projection, wait for the preceding residual term of this same block before reading and reseeding the partial for the next term. Complete the tensor-memory read before using its register fragment and retire the transfer store before the next term consumes it. | Current shared weight and activation terms, descriptors, row/address state, the running FP32 sum, and the current partial plus its transient transfer fragment on down projection. Retire the transfer fragment after reseeding. |
| Sparse final wait and promotion | Wait for the final chain of the current block before reading its partial. Only local bookkeeping can fit between commit and that wait. Complete the readback, apply current-block row and weight scales in FP32, and merge into the running sum before advancing. | Running sum, readback fragment, scales, masks and addresses. Retire the readback and scale fragments after promotion. |
| Standard entry and pre-warm | Resolve metadata, then pre-warm consecutive blocks starting at the first reduction block. Commit weight, weight scale, activation terms in order, then activation row scale for each block. | Row/loop state, the initialized running sum and the prefetched FP8/scale slots in shared memory. |
| Standard wait and operand materialization | Before consuming block `i`, wait for its copy groups, which the prologue or an earlier iteration issued. Allow the younger block's copy groups to remain outstanding. Read the current slot and unpack FP8 fragments into the compiler's FP16 warp-MMA operands. | Current and younger shared staging, running FP32 sum, scales, packed input fragments, unpacked operand fragments and address state. End each packed register fragment's live range after its final unpack use. |
| Standard MMA, promotion and refill | Issue synchronous warp MMAs for block `i`. Refill the consumed slot for the next unstaged block after its final shared reads. In the compiled instruction order the refill starts during current MMA work, with promotion interleaved as partials become ready. Keep the younger copy groups eligible to overlap this work. Commit refills before advancing and mask copies beyond the reduction extent. | Current unpacked operands and partials, running sum, scale and address state, plus shared slots for the younger block and refill. Drop current operand fragments after their final dot use and partials after scale promotion. |
| Drain and write | The sparse path reaches output with the last block's MMA and readback retired. The standard path drains outstanding copy groups at loop exit before epilogue reuse. Store gate/up rows or scatter the weighted down result. | Final sum, output packing, destination addressing and masks, plus route weights for down projection. Release dead staging, readbacks and residual temporaries by writeback. |

- **Over-budget handling** — Check that conversion and promotion end upstream register lifetimes, then rematerialize cheap address or mask state at its consumer if needed. If a delivered variant still spills or exceeds the measured bounds under the matched compiler and configuration, report the offending segment and its coexisting fragments before freeze. Preserve the wait-target relation while diagnosing the excess.

### M0-gate — Gate

- [ ] **Prerequisite — whole-machine smoke certificate.** Obtain a passing smoke probe on the delivered lineage. Launch the full `run` on real card inputs covering every seed dispatch regime and synchronize so every delivery kernel lowers and finishes. Record `PROBE PASS max_diff=n/a` for the launch-only contract.
- [ ] **Correctness** [VERIFY: correctness] — The unmodified card judge passes the full group and its integrity checks. Verify output continuity across its input rounds, including correct zero contribution when there is no local route. Repeated failed outputs with identical `max_diff` call for checking producer writes, valid extents, ordering and accumulator initialization.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — On the same representative workload as the seed capture, observe the full ordered seed launch chain, including both grouped projections with their recorded block and grid dimensions and positive tensor activity. The expected change is zero missing, reordered or extra launches [ESTIMATE, seed launch contract]. Match the recorded per-call footprint in Worked Example. For a job with no direct NCU collection, use a GPU launch trace with actual dispatch dimensions or a GPU probe that checks the dispatched stages, dimensions and routed tile ownership.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — On the matched sparse workload and runner, compare per-projection `stall_long_sb` with the seed preflight. Pass at or below the upper ends of the seed bands in Worked Example [ESTIMATE, seed maxima times the policy band factor]. Log a larger reading as a feed-chain miss and inspect dependent metadata loads before changing numeric stages. If counters are unavailable in the probe job, certify the feed contract with a GPU probe of the delivered grouped path. Use distinct source rows and nonmonotonic token IDs to verify that live routed rows use the selected token and its own block scale, with inactive slots excluded.
- [ ] **Architecture and resource conformance** [VERIFY: ncu-direct] — Check the delivered variants against the §0 B200 ceilings using compiled resource metadata and the live workspace budget. Verify the persistent launch cap on a real persistent workload and the runtime query path used when the override is absent. A resource-limit violation or launch mismatch fails the gate.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — For both projections on the matched sparse and standard inputs, meet the tensor activity floors in Worked Example and observe [MEASURED, locked GB300 seed capture] zero local-memory load and store sectors. The floor catches collapsed tensor feed and allows replay and scheduling variation within the stated band. The D0.2 report must identify the matching wait targets and live-set segments before M0 closes.

**Per-line ruling**

- **PASS** — Record one line with the observed value and its `[MEASURED, job …]` evidence. A correctness pass with a mechanism miss leaves M0 open pending attribution and ruling.
- **DEFERRED** — Requires a reference measurement within the same resource envelope, measured local attempts that do not move the line plus a mechanism explanation, and a named later milestone with a falsifiable receiving lever. Correctness and structural completion are rigid. The last structural gate resolves every deferral as PASS or INFEASIBLE.
- **INFEASIBLE** — Use the Rules clause and the metric-by-metric reference comparison.
- **N/A** — Remove a line only when runtime evidence establishes structural inapplicability. Use the stated probe where the same contract remains observable.

## 4. Known dead ends

No implementation attempts have been evaluated in this lineage. `run.log` records exhaustion before the first evaluation because the milestone was absent.

## 5. Global correctness / performance gate

| Signal | Acceptance or diagnosis |
|---|---|
| Correctness and integrity | Apply the active SOL-ExecBench card defaults in `eval/leaderboard.py`. [ESTIMATE, fixed judge contract] `atol = rtol = 1e-2`, matched ratio at least `0.99` with `abs(error) ≤ atol + rtol × abs(reference)`. Preserve the judge's random seed and rounds, input generation, finite-output and nonzero-reference sanity checks, shape and dtype, destination semantics, and workload coverage. |
| Global time | The full-group device-time geomean must meet §0 for the driver to reach the target. Record the timing basis and complete coverage. M0's gate has launch, correctness and mechanism lines. |
| Feed, tensor and resources | Attribute a mismatched launch footprint to dispatch or stage delivery. Check index dependencies when `stall_long_sb` rises. Inspect lowering when tensor activity is absent or when registers, shared memory, tensor memory, spills or occupancy threaten the B200 budget. Judge B200 throughput on official results and use paired GB300 measurements for local attribution. |

## 6. Rules

- **Delivery** — Substeps are free-granularity. Before first whole-machine PASS, use compile and local GPU checks and record build commits as NEUTRAL. Submit `M0-gate` as its own row with the smoke certificate on the same lineage. After green, record one evaluation per changed tree and reuse the recorded reading for an unchanged gate tree as allowed by the driver. Keep the signature and topology fixed after M0. A lever may be tuned only by a later declared decision.
- **Build failures** — Mount launch-risk mechanisms individually with a smoke probe per mount. If the same multi-decision bundle fails whole-machine twice, unbundle it and use the policy's conservative recovery form with `[PLACEHOLDER: D<x>.<y> → <real form>]`. Restore independently measured members one by one and log `[RESTORED: D<x>.<y>]`. Use a declared step package for coupled restoration as required by policy. Clear the placeholder ledger before submitting a closing gate.
- **Ledger and ratchet** — Every measured commit cites its source. Keep regressions beyond measurement noise out of the foundation. For bundled changes, join decision IDs with `+` and record shared budgets and knobs. Record a bundle revert under the composite ID and use a smaller retry for member attribution. Any declared companion group's interim regression is accounted for at the closing gate.
- **Evidence labels** — Use `[MEASURED]` with the source or job for observations and `[ESTIMATE]` with the derivation, configuration or source contract for expectations. Keep board, local setup and student gate results tied to their own workload, hardware and timing scope.
- **Source boundary** — Allowed inputs are the staged `kernel.py`, licensed `prior/` material, the read-only card and harness, this milestone, `hw_kb/`, and the installed DSL sources. Public material may inform mechanisms under the run's runtime rules. Forbidden inputs are other branches, original optimized sources and equivalents, the locations enumerated by `ref_source_paths` in `loop.toml`, and sealed reference artifacts. The staged source is used in place. Any additional code reuse requires a permitting license. Online code must never be copied into a milestone, KB entry or probe. A kernel implementation body or forbidden source use voids the delivery under the L0 checks.
- **INFEASIBLE** — Give a metric-by-metric comparison within the same envelope. Only the driver's meta diagnosis `cause_class: INFEASIBLE` stops the loop, with reachability BLOCKED and [ESTIMATE, policy cutoff] `floor_opt > target × 1.20`. A metric met by the reference within the same envelope is insufficient for this ruling. The current diagnosis is OPEN.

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

- **Fixed geometry** [ESTIMATE, card definition] — `E=256`, `L=32`, `H=7168`, `I=2048`, `Q=128`, gate/up width `4096`. There are `8` contiguous groups, with the top `2` scores per group used to retain `4` groups and select `8` experts. The routing denominator adds `1e-20`.
- **Full group** [ESTIMATE, card workload declarations] — `wl0` through `wl18` use token counts `7, 1, 32, 80, 901, 16, 15, 14, 14107, 11948, 62, 59, 58, 57, 56, 55, 54, 53, 52`, respectively. `wl0`, `wl4` and `wl8` exercise the sparse/direct, standard/direct and standard/persistent regimes in a smoke probe.
- **Starting parameters** [ESTIMATE, staged seed source] — Grouped projections use output and reduction tiles of `128` and `4` warps. For `T ≤ 80`, use row tile `16`, transposed operand order and starting stage count `1`. Otherwise use row tile `32`, standard operand order and starting stage count `3`. SwiGLU uses `4` rows per direct tile and switches at `T ≥ 2048` to `8` rows per persistent tile with `8 × effective_sms` CTAs. The activation is stored as `3` E4M3FN terms per block. Capacity is `8T` packed rows and `ceil(8T/M) + L` projection tiles. Planning uses `1` warp. Routing and SwiGLU use `4` warps.
- **Representative launch footprint** [MEASURED, job 1795757948] — For `wl0`, the ordered launches are `_clear`, `_route`, `_plan`, `_gemm`, `_swiglu`, `_gemm`, `_finish`. The first and second projection grids are `1152` and `2016` CTAs with `128` threads each. Their observed tensor activity ranges are `1.57–1.60%` and `4.61–4.70%`, with dynamic shared memory `18440` and `22536` bytes per CTA, respectively. The first projection's `stall_long_sb` maximum is `9.89`, and the second's is `8.21` (NCU long-scoreboard stall ratios per issue-active cycle). [ESTIMATE] With the policy's `1.25×` band, the upper bounds are `12.3625` and `10.2625`, respectively.
- **GEMM issue and wait readings** [MEASURED, staged seed, locked GB300 runner, NCU processes 962213 and 962821] — Compiler IR and disassembly from the kernels profiled on `wl0` and `wl4`. Sparse pre-warm is `0` future blocks. Gate/up issues one `tcgen05` chain per block and down issues `3` chains per block, with same-block parity waits and read/store completion waits at intermediate transfers. Standard pre-warm is `2` blocks, with `2` shared slots per operand/scale stream and refill at `i+2`. The steady copy waits compile to `DEPBAR.LE` depths `4` and `6` for gate/up and down, respectively, matching one younger block's groups. Both exit at depth `0`. Dynamic shared allocation in sparse gate/up, sparse down, standard gate/up and standard down order is `18440 / 22536 / 41224 / 57608` bytes per CTA. The corresponding tensor-memory allocation is `32 / 64 / 0 / 0` columns per CTA. [ESTIMATE, staged seed dispatch] The persistent activation regime uses the standard GEMM configuration.
- **GEMM live-set caps** [MEASURED, instruction liveness of the same GB300 cubins] — Cells give conservative non-accumulator bounds as live 32-bit GPR words per thread / uniform register words per warp. Deduct only the identifiable running-sum words in the steady segments (`16` sparse, `32` standard). Charge transient partials, entry and epilogue fragments in full, with the shared and tensor-memory allocations accounted for above. The standard down liveness reader required a disassembly-only metadata adjustment for the compiler's maximum register-count encoding. Its executable instructions matched the GPU-run binary. These bounds describe the measured specializations and serve as local conformance evidence for matching builds.

| GEMM path | Entry/pre-warm | Sparse staging and issue or standard wait and materialization | Sparse final wait and promotion or standard MMA, promotion and refill | Drain and write |
|---|---:|---:|---:|---:|
| Sparse gate/up [MEASURED] | 89 / 32 | 110 / 30 | 107 / 22 | 63 / 32 |
| Sparse down [MEASURED] | 81 / 48 | 99 / 57 | 110 / 48 | 63 / 32 |
| Standard gate/up [MEASURED] | 82 / 10 | 95 / 13 | 131 / 12 | 50 / 3 |
| Standard down [MEASURED] | 115 / 21 | 118 / 19 | 220 / 18 | 64 / 8 |

- **GEMM mechanism band** [MEASURED, same NCU captures] — Tensor activity over both sampled calls was `1.54–1.55% / 4.54–4.65%` on `wl0` and `65.13–65.22% / 75.60–76.03%` on `wl4`, gate/up then down. Both projections on each input had `0` local-memory load and store sectors. [ESTIMATE, floor at 80% of each seed minimum, rounded down] The respective floors are `1.23% / 3.63%` on `wl0` and `52.10% / 60.48%` on `wl4`.
- **B200 ceilings** [ESTIMATE, specification from `prior/HARDWARE.md`] — Use at most `148` effective SMs on GB300, so the persistent activation grid has at most `1184` CTAs. Shared memory is `48 KiB` static/default per CTA, `227 KiB` per opted-in CTA and `228 KiB` per SM. The residency limits are `65536` 32-bit registers per SM, `255` per thread, `64` warps, `2048` threads and `32` CTAs per SM, and `1024` threads per CTA. Use at most `8` CTAs per cluster under the portable limit. TMEM is `512` columns (`256 KiB`) per SM with allocation granularity respected. Take the strictest effective limit for concurrent CTAs. Cap total HBM use at `180000000000` bytes including inputs, outputs, harness/reference allocations, allocator headroom and native scratch.
- **Largest seed workspace** [ESTIMATE, sum of the global intermediates and metadata above] — At `T=14107`, packed capacity is `112856` rows and the seed's explicit workspace is `2957744676` bytes. Include the other allocations and resource metadata before accepting the persistent variant.
