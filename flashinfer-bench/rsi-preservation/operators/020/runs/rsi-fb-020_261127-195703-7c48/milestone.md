# FP8 block-scaled MoE milestone

## 0. Problem statement and target

target_ms: 0.1102790173
target_window: device

- Operator and scope — DeepSeek-style grouped routing, local-expert block-scaled FP8 projections, SwiGLU and weighted token reduction. Use every workload in `eval/leaderboard/problem.json`. The destination-passing entry is `run` from `kernel.py`, with the card's input order and caller-provided BF16 output.
- [MEASURED, board `T_b` in `arch_baseline.json`] SOL-ExecBench scoring reference on B200 is 4.842529581887931 ms geometric mean in the CUPTI device window. The run's target is the geometric mean of the same card's frozen `t_sol_ms` values, rounded as in §0. [ESTIMATE] This threshold corresponds to a 43.9116× speedup versus `T_b`, using the ratio of those two geometric means.
- [MEASURED, official B200 campaign] Submission 106686 scored 0.932883 mean SOL with all workloads timed and no failures. The recorded leader scored 1.000000. Compare candidate and seed using the official B200 mean SOL and measure the RSI device-time geometric mean against §0.
- [SPEC, `prior/HARDWARE.md`] Target NVIDIA B200 SM100/SM100a with 148 SMs. Develop on GB300 SM103 using the runner's locked clocks and B200 resource ceilings. Obtain the real SM count from the device, clamp `FK_TARGET_SMS` to that count when set, and use the queried count on the grader when the override is absent. Local scheduling, split counts and per-SM workspace use the B200 cap.
- [SPEC, B200 ceilings] Shared memory is 48 KiB default per CTA, 227 KiB per CTA with opt-in and 228 KiB per SM. Registers are limited to 255 per thread and 65,536 per SM. Residency is at most 1,024 threads per CTA and 2,048 threads, 64 warps and 32 CTAs per SM. Use the strictest effective occupancy limit. The portable cluster limit is 8 CTAs. Require explicit SM100 support and opt-in before using a larger cluster, up to 16. TMEM is limited to 512 columns (256 KiB) per SM with allocation granularity and concurrent CTAs accounted for. Budget 180,000,000,000 HBM bytes including inputs, outputs, reference, harness, allocator and native workspace with runtime headroom.

## 1. Problem contract (Math Spec)

- Compute `s = sigmoid(logits)`. Rank expert groups by the sum of their two highest bias-adjusted scores and select the card's number of groups. Within the selected groups, take the card's top experts by bias-adjusted score. Normalize their unbiased sigmoid scores across all selected experts with the reference epsilon and apply the routing scale. Compute only the local expert slice designated by the input offset.
- Take the FP8 activation and weight values with the FP32 scales at their specified block coordinates. For each selected local expert, compute the first projection, split it into equal halves `x1, x2`, form `x1 × SiLU(x2)`, and apply the down projection. Sum the local contributions multiplied by their routing weights for the token. A token with no local contribution has zero output. Write BF16 to the supplied output. The card's reference and correctness judge establish equivalence.

## 2. Decision DAG + phase order

| Phase | Decisions in order | Closing gate |
| --- | --- | --- |
| M0 | D0.1 adopts the confirmed seed and establishes its correctness and architecture on the current lineage. D0.2 records the seed's GEMM schedule and live ranges before phase closure. | M0-gate |
| M1 | D1.1 derives its dispatch from D0.1's route plan and tests one independent B200 scheduling hypothesis. | M1-gate |

- Architecture reference for timing — `arch_baseline.json` and the frozen board values in the card. Architecture evidence for the seed topology — the checked-in `kernel.py` and its exact-source B200 campaign record.
- `loop.toml` disables NCU for this run and the reference record has no per-kernel NCU signature. Use GPU launch and correctness probes against the seed's source-derived work counts for the mechanism lines.

## 3. Decision details

### D0.1 Confirmed seed and route-plan contract

- Action — Adopt the existing Triton `kernel.py` as M0 after matching its SHA-256 against the campaign's confirmed seed.
- Purpose — Open an executable M0 checkpoint and establish the paired control for the dispatch trial.
- Trigger condition — The decision ledger is empty and the starting tree contains the exact campaign seed.
- Cost — Separate phases for initialization, routing, planning, up projection, SwiGLU, down projection and output conversion. The projection intermediate and quantized activation are materialized in device memory. The projections launch over the route-row capacity with a plan-count exit for unused tiles.
- Depends on: none.

- [VERIFY: correctness] Record seed identity and adoption under D0.1, using a ledger-only delivery when the source already matches. A local whole-machine smoke and gate establish the seed for this lineage.
- Freeze the destination-passing ABI and the following dataflow. Route records hold per-expert token indices and FP32 mixture weights. The device plan holds counts, row and tile offsets, tile-to-expert IDs and total active rows and tiles. Routed rows are compact in expert order, with bounded row and tile scratch capacities. Mask the partial expert tile. Keep the seed's FP32 accumulation of block-scaled partials, FP32 weighted output accumulation and final BF16 conversion.
- Preserve the seed projection tile and operand orientation choices, including the sparse operand swap, and its cooperative warp roles. Start with the seed stage values in the Worked Example. Keep a tile's FP32 accumulator live through its reduction and writeback. Triton owns intra-CTA operand staging and compiler resource allocation. Use separate global intermediates for projection-to-SwiGLU and SwiGLU-to-projection, with no operator-managed shared exchange buffer. Check compiled resource metadata and the aggregate HBM budget against §0.
- [SYNC: none] Stream-ordered kernel boundaries publish the route and activation data between kernels. [PHASE: none] The seed has no independently scheduled consumer warpgroups. [GATHER: serial] The expert and token lookup resolves before the corresponding tile's gather. Each tile reuses the resolved token vector across its K blocks, with independent CTAs available to cover lookup latency.

**Intermediate consumption-path ledger**

| MMA producer and consumer | Producer orientation and consumer requirement | Ruling and basis |
| --- | --- | --- |
| Up projection to down projection via SwiGLU | Up writes row-major FP32 gate/up rows in expert order. Down reads routed-row by activation-block FP8 operands, with block-major FP32 row scales. | Device-memory handoff across the separate SwiGLU kernel and its quantization and relayout. The activation carries three FP8 components per block as specified in the Worked Example. Falsify with a route-to-activation probe that detects mismatched row IDs or scale coordinates at the down projection. |

### D0.2 Confirmed seed GEMM schedule and live-range contract

- Action — Record the confirmed seed's issue order, wait targets and segment live ranges for both projections as a ledger-only delivery.
- Purpose — [ESTIMATE] Use the measured schedule and register budget as the control for attributing the M1 dispatch trial.
- Trigger condition — D0.1 is recorded and M0-gate is pending. Deliver this contract before entering M1.
- Cost — Capture both projections in each dispatch regime and read the executed binary's static instruction order and register liveness. Account for staged operands, scale values, addressing temporaries and the simultaneous FP32 partial and running sum.
- Depends on: ⇐ D0.1.

- [MEASURED] **Sparse branch.** Stage the current K tile; there is no cross-iteration prewarm. Up issues its FP8 MMA chain and waits for that same iteration's tile before reading the TMEM partial. Its issue-to-wait window contains descriptor setup and the completion handshake. Down issues the activation components in stored order against the same staged weights. Each wait targets the component just issued for the current K tile. The first chain admits bridge-address preparation, the middle chain admits the completion handshake, and the last chain admits valid-row predicate preparation. Bridge each of the earlier partials through registers into the next TMEM accumulator after its wait, and end the register bridge at the store. Apply the block scales and update the running sum after the final wait and TMEM read.
- [MEASURED] **Middle and long branches.** Prewarm the copy ring. On consumer beat `j`, wait for the copies of K tile `j` issued in the prologue or on the earlier refill beat. Let the newer copy groups remain pending and refill the freed slot for tile `j + ring depth`. Drain the remaining copies at loop exit. The MMA instructions are synchronous. Up issues one FP16 operand chain. Scale products and later operand conversions are interleaved with that chain, and next-tile copy issue and promotion of completed subfragments start before the last MMA. Down issues the components in stored order with one shared weight fragment. Scale products are interleaved with the first chain, next-tile copies with the middle chain, and promotion of completed subfragments with the last chain. Release each FP8 register source after its final conversion use and retire each FP32 partial through its scaled update of the running sum in the same K beat.
- [VERIFY: correctness] For M0 closure, record a `PROBE PASS` for the exact seed on the dispatch regimes in the Worked Example. Check successful launches and the producer-to-consumer schedule in the compiled projections, including that each wait covers the tile or component consumed and that the spill report is clean. Attach the instruction and liveness readings as evidence. If a live set grows, check the lifetime of address and predicate temporaries, then check that staging, conversion and TMEM handoffs end their source lifetimes at last use. Report any remaining spill or cap overrun to meta.

#### M0-gate

- [ ] Whole-machine smoke certificate first. On the current tree, compile and launch every seed stage at real workload shapes covering each dispatch regime. Record the probe job and launch completion.
- [ ] [VERIFY: correctness] Run the unmodified full-card judge and require every workload to pass. Check continuity on the card's changing inputs and the absence of stale writes on tokens without a local route.
- [ ] Mechanism-verification line [VERIFY: correctness] [ESTIMATE] A GPU probe of the actual seed route plan and its projection consumers must show zero mismatches against a host recount of the same route records. Check expert row and tile prefix ranges, tile-to-expert ownership, valid gathered token IDs and the projection grid derived from capacity, including the empty and partial-tile cases. The seed counts and grids for the long workloads are in the Worked Example. This is the gather and dispatch check in place of an unavailable `stall_long_sb` reading.
- [ ] Report compiled CTA resource metadata and workspace accounting against the §0 hardware ceilings. Record the full-card CUPTI device geometric mean and its ratio to `T_b` as the control for M1.

### D1.1 Persistent dispatch over active route-plan tiles

- Action — On the seed's long-sequence branch, launch a bounded persistent worker grid for each grouped GEMM and take its live tile-column work from the existing GPU route plan.
- Purpose — Remove whole CTA launches for empty capacity slots on B200 while preserving the useful FP8 projection tiles.
- Trigger condition — M0 has passed and the seed's long-sequence regime has a large capacity-to-live-tile gap on the frozen inputs. The Worked Example identifies the targeted workloads and quantifies the gap.
- Cost — Workers take multiple live jobs, so tile ordering, load imbalance, and compiler register or shared-memory changes can offset the launch savings. [ESTIMATE] Start with four worker CTAs per effective SM per projection. Use the same tile shapes, stages, precision, activation, route-plan ABI and scratch capacity as M0. The worker grid uses the device plan's runtime active tile count with no host readback or new device workspace.
- Depends on: ⇐ D0.1.

#### M1-gate

- [ ] [VERIFY: correctness] In a separate native decision commit, reproduce the full-card correctness PASS and time the same full workload group. Record compiled resources and check B200 residency for the chosen grid before timing. Cross-check the exported source for SM100, including the SM-count override and the seed branch for shorter workloads.
- [ ] Mechanism-verification line [VERIFY: correctness] [ESTIMATE] In a paired seed/candidate GPU probe on each targeted workload, record both projection launch grids and count actual visits to live tile-column pairs. Require exactly one visit per live pair, zero visits outside the live range and a launch grid bounded by four workers per effective SM, versus the M0 capacity grids in the Worked Example. Also exercise zero live tiles and a ragged expert tail in the probe. A coverage or launch-bound miss blocks closure even if timing improves.
- [ ] Record the candidate's full-card CUPTI device geometric mean, its speedup versus the same [MEASURED, board `T_b`] reference in §0, and its paired change from M0. Apply the RSI watermark and noise rule to the local lineage. The dispatch hypothesis is falsified for B200 performance if official timings show the two-workload savings fail to improve the full-card B200 mean SOL.

Give the exact correctness-tested candidate commit to the coordinator for official B200 evaluation, including when the RSI watermark rolls back a local trial. Promotion of the campaign best requires full official workload coverage and a higher official mean SOL than the seed. Keep the confirmed seed available until that reading arrives.

## 4. Known dead ends

No evaluated decision dead ends are recorded. The iteration-zero exit in `run.log` occurred with an empty ledger and a missing milestone.

## 5. Global correctness / performance gate

- [CARD, `eval/leaderboard.py`] SOL-ExecBench uses 10 seeded rounds per workload and BF16 output of the card's exact shape and dtype. Default `atol` and `rtol` are both 0.01 and the required matched fraction is 0.99 per round, with element tolerance `abs(out - ref) ≤ atol + rtol × abs(ref)`. Use the card's workload tolerance and nonfinite, all-zero and integrity checks.
- Timing health — Require the full workload group and the card's CUPTI device span, with its frozen inputs, clock lock, shifted allocations and cold-cache protocol. Report per-workload medians and their geometric mean. Investigate a different timing basis or missing workload through the existing runner before comparing results. Track official mean SOL and RSI device time against their respective §0 targets.
- Mechanism health — If the M0 probe misses, inspect expert prefixes, route ownership and producer-to-consumer row addressing. If M1 coverage misses, inspect the worker stride, active bound and column expansion. If M1 coverage passes while B200 timing worsens, compare the two official workload medians with the seed and check worker imbalance or changed compiled resource usage.

## 6. Rules

- Maintain phase order and a separate gate row. During build, record compilation and probe checks in NEUTRAL build rows. After green, use one whole-machine reading per changed tree and cite `[MEASURED, job …]` for observed results or `[ESTIMATE]` for derived expectations. A notes-only gate can reuse a qualifying reading of the same tree under the driver rules.
- Choose delivery granularity within a phase. For a bundled commit, join the decision IDs with `+`, record shared resources and knobs, and attribute a revert to the bundle. Preserve the local watermark outside declared companion steps, allowing only the driver's measurement noise. Mount launch-risk mechanisms one at a time with smoke coverage. If the same bundle fails the whole-machine run twice in a row, unbundle before retrying. Any triggered conservative form and later restoration use the policy placeholder ledger.
- Gate rulings — PASS records the measured criterion in one line. DEFERRED requires measured ref reachability inside the same resource envelope, measured nonresponse of local levers with a mechanism explanation, and a named later gate that owns the lever. N/A removes a line with confirmed structural inapplicability. INFEASIBLE requires a metric-by-metric reference comparison and the policy reachability counter-proof. The last structural gate closes or rules INFEASIBLE on each outstanding deferred line. Only the meta diagnosis can stop the loop for INFEASIBLE.
- Read the current workspace source, card and harness, supplied `prior/` records and seed, `hw_kb/`, installed DSL sources and public technical references as permitted by the run. The original optimized oracle, other branches and sealed implementation paths are out of scope. Keep the card and integrity checks intact. Reuse implementation code only under a permitting license. Public research contributes mechanisms in your own words with GPU certification under the KB rules. The driver rejects harness edits and integrity failures, and the milestone carries decisions and contracts only.

> **Template B — Tightness rules for performance metric lines**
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

- [CARD, `eval/leaderboard/problem.json`] The 19 workloads use 256 experts in 8 groups, 4 retained groups, top-8 expert routing, 32 local experts, hidden width 7168, intermediate width 2048 and block-scale width 128. The first projection writes width 4096. The normalization epsilon is `1e-20`.
- [SOURCE, confirmed seed] Projection tiles have 128 output columns and K granularity 128. The sparse branch (`seq_len ≤ 80`) uses 16 rows per projection tile, 1 initial stage and 4 rows per SwiGLU tile, with swapped MMA operands. The middle branch uses 32 projection rows, 3 initial stages and 4 SwiGLU rows. The long branch (`seq_len ≥ 2048`) uses 32 projection rows, 3 initial stages and 8 SwiGLU rows with an 8×effective-SM SwiGLU grid. Both projections use 4 warps. The route planner uses 1 warp. The activation layout stores 3 E4M3 values per lane with a shared FP32 scale for each 128-lane row block.
- [ESTIMATE, frozen routing and seed grid arithmetic] Each expert contributes the ceiling of its live row count divided by the row tile to the live tile total. The seed grid uses capacity `ceil(8 × seq_len / 32) + 32` before multiplying by the number of column tiles. M1's candidate grid is 592 CTAs per projection at 148 effective SMs. The counts below predict work and launch footprints. They do not measure the latency effect.

| Workload | Sequence length | Live / capacity row tiles | Up seed CTAs / useful pairs | Down seed CTAs / useful pairs | M1 CTAs per projection |
| --- | ---: | ---: | ---: | ---: | ---: |
| wl8 | 14107 | 521 / 3559 | 113888 / 16672 | 199304 / 29176 | 592 |
| wl9 | 11948 | 341 / 3019 | 96608 / 10912 | 169064 / 19096 | 592 |

- [ESTIMATE, B200 residency and seed buffers] At 4 warps per worker, a four-resident-CTA design uses 512 threads and 16 warps per SM. Four-way residency additionally needs no more than 16,384 allocated registers and 57 KiB of allocated shared memory per CTA after allocation rounding, subject to per-partition limits and the default shared-memory ceiling unless opt-in applies. Use observed allocation to report the actual residency, since grid size alone does not guarantee this occupancy. Seed-owned scratch totals about 2.96 GB for wl8 and 2.51 GB for wl9 before allocator overhead and the other §0 HBM charges.
- [MEASURED, `prior/B200_CAMPAIGN.json`] The checked-in source SHA-256 is `74989d7b871da2f56140eefa81153d42f9c1f3ee01f9316dfca995ebcc244231`, matching official submission 106686. The latest two official trials timed 19/19 workloads and the campaign had no pending trial at authoring time.

**D0.2 seed schedule and live ranges**

- [MEASURED, exact-seed GB300 launch probe and compiled binaries, Triton 3.6.0, SM103] Both projections launched on wl3, wl4 and wl8 with zero reported spills, and the operator output was finite. The wl4 and wl8 binaries matched for each projection. Sparse uses four FP8 MMA issues per chain, with one chain for up and three for down. Middle and long prewarm two K tiles. For steady beat `j ≥ 2`, the copy wait covers tile `j` issued at beat `j − 2`. The observed `DEPBAR.LE` depths are 4 copy groups for up and 6 for down, followed at loop exit by a drain to 0. Each synchronous FP16 chain has 64 MMA issues. These are static issue positions for the launched GB300 binaries. SM100 lowering and cycle overlap require their own evidence.
- [MEASURED, seed SASS live ranges] The following non-accumulator caps are upper bounds in live 32-bit GPR words per thread. Subtract the verified resident running-sum fragment where it stays identifiable (16 words for sparse, 32 for middle/long). Count register-staged partials, handoff temporaries and all remaining live GPRs against the cap. Use the inclusive peak where the running sum changes register assignments. For middle/long down, the liveness disassembler required a display-only register-count adjustment in a copy with byte-identical instruction sections. Launch and spill readings used the original binary.

| Regime and segment | Coexisting fragments and temporaries | Non-accumulator cap, up / down |
| --- | --- | ---: |
| Sparse, operand supply | Current weight and activation fragments in transit to shared memory, weight scale, route indices, masks and addresses. Running sum stays in registers. | 126 / 115 |
| Sparse, MMA issue and same-tile wait | Shared operands, current TMEM partial, resident running sum, scale and route state, completion temporaries. Down adds bridge addressing during the first chain and row predicates during the final chain. | 73 / 65, 65, 77 by component |
| Sparse down, component handoffs | Resident running sum, register bridge of the finished partial, next TMEM destination and staged operands for the remaining components. | N/A / 81 per handoff |
| Sparse, final read and promotion | Current TMEM readback and FP32 partial, row and weight scales, routing state and old and updated slices of the running sum until consumed. | 107 / 110 before running-sum updates, 121 / 122 during updates |
| Middle/long, prewarm | Copy-ring slots in shared memory, route and copy addressing, predicates and loop state. | 82 / 115 |
| Middle/long, current-tile copy wait and first operand preparation | Current and lookahead shared tiles, running sum, current FP8 words and converted FP16 operands, scales and addresses. | 95 / 118 |
| Middle/long, MMA before promotion begins | Running sum, current FP32 partial, packed FP8 operands and their FP16 fragments awaiting final use, row and weight scales, refill addressing. Down reuses the converted weight fragment across the activation components. | 131 / 220, 219, 190 by component |
| Middle/long, promotion and loop backedge | Completed partial slices, running-sum slices, scales, residual operands for the last MMA issues and refill state. | 113 / 110 |
| Up/down output epilogue | Final running sum and output addresses, with mixture weights and weighted values in down. | Sparse 63 / 63; middle/long 50 / 64 |
