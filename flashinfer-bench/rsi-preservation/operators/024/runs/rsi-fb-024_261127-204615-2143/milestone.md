# RMSNorm milestone

## 0. Problem statement and target

- Compute weighted RMS normalization independently for each row and write the BF16 result to the supplied destination. Worked Example defines the fixed workload group.
- Use the eager definition in `eval/leaderboard/problem.json` as the correctness reference, `eval/bench.py` as the evaluation entry point, and `eval/ncu_run.py` for direct launch profiling when available. The current run reports `ncu_available = false` in `loop.toml`.
- [MEASURED] The official B200 scoring baseline has a full-card device geomean of `T_b = 0.009170267872262413 ms` (`arch_baseline.json`). Keep the card's single-call, cold-L2 CUPTI kernel-span window and destination-passing timing boundary (`window.toml`). [ESTIMATE] The configured RSI target is approximately `T_b / 7.55737`, corresponding to the card's geometric mean of `T_SOL`.
- [MEASURED] The current official B200 leader has `0.834024 SOL`. Seed submission `106629` has `0.677491 SOL` with full coverage (`prior/B200_CAMPAIGN.json`). Judge official gains on the complete card.
- [ESTIMATE, B200 profile] Target SM100a with 148 SMs and advertised peak HBM bandwidth of 8 TB/s. Dense tensor ceilings are 5 PFLOP/s FP8 and 10 PFLOP/s FP4. This operator uses FP32 arithmetic with zero tensor MMA work. Use the locked B300 runner and SM103a for local execution and SM100a for export compilation checks.

target_ms: 0.0012134203
target_window: device

## 1. Problem contract (Math Spec)

| Argument | Shape | Dtype and layout |
|---|---|---|
| `hidden_states` | `[B, H]` | BF16 matrix with row and column strides |
| `weight` | `[H]` | BF16 vector broadcast over rows, with its own stride |
| `output` | `[B, H]` | Preallocated BF16 matrix with row and column strides |

- `run(hidden_states, weight, output)` writes the result into `output`.
- For row \(b\), compute \(m_b=\frac{1}{H}\sum_j x_{bj}^2\) and \(y_{bj}=\operatorname{BF16}((x_{bj}/\sqrt{m_b+\varepsilon})w_j)\). Convert inputs to FP32 for the statistic, normalization, and weighting. Convert to BF16 at output. Worked Example specifies \(H\) and \(\varepsilon\).

## 2. Decision DAG + phase order

| Phase | Decisions | Closing gate |
|---|---|---|
| M0 — verified seed dispatch | `D0.1` (root), `D0.2` ⇐ `D0.1` | `M0-gate` |
| M1 — independent tuning within the seed topology | `D1.1` ⇐ `D0.1`, `D1.2` ⇐ `D0.1` | `M1-gate` |

- Start M1 after M0 passes. Prioritize the smaller-batch reduction lever, then test the streaming lever independently from the same M0 source. Deliver each as a separate native RSI commit with its own full-card correctness reading. Continue with the other decision while an official trial is queued or running.
- Use [MEASURED] B200 `T_b` from §0 and the per-workload board baseline in Worked Example for time ratios. For launch conformance, the [MEASURED] same-source B300 trace in Worked Example anchors the dispatch probe. The B200 baseline contains timing only. Use an actual CUDA launch trace for grid and block and SM100a compiled metadata for resource accounting.

## 3. Decision details

### D0.1 Seed dispatch and specialization coverage

- Action: Adopt the confirmed workspace seed in `kernel.py` and certify its sharded-row, aligned row-streaming, and stride-aware dispatch through the public entry point using the parameters in Worked Example. [VERIFY: ncu-direct]
- Purpose: Establish a runnable foundation with full-card coverage and identify which exact specialization the public dispatch selects on the officially failed single-row workload.
- Trigger condition: The current lineage has no accepted M0 gate. Select the seed's sharded-row regimes for eligible contiguous batches. Select streaming above those regimes when all seed alignment and device capability predicates hold. Use the seed's stride-aware dispatch for remaining nonempty inputs and return without launching on empty input.
- Cost: A sharded CTA computes the full FP32 row statistic and owns a disjoint output shard, trading repeated work for more CTAs. A streaming CTA owns complete rows, with a guarded partial tile, aligned vector I/O, and weight reuse within the tile. The shipped warp counts and number of whole rows per streaming CTA are starting values for M1. Both paths keep their reductions CTA-local and write directly to the destination.
- Depends on: None.

- Resource topology [SYNC: none] [GATHER: none] [PHASE: none]. Loads address rows and columns affinely. CTAs have no handoff between producers and consumers. The intermediate consumption-path ledger is empty because the operator has no MMA-produced operands. The only shared allocation is compiler-managed CTA-private reduction scratch when the reduction crosses warps. Its lifetime spans the CTA reduction. There is no global intermediate, TMEM allocation, or cluster.
- [MEASURED, job 1795804377] Seed issue order and segmented live set. The sharded path retains the owned activation through the reduction and retires other-shard fragments after their contribution. Independent reduction work separates weight issue from its first output use. The streaming path retains activation through reduction, then scales and consumes the late weight load. The scratch waits in both paths serve the current tile. The feed segment carries retained activation, load/unpack temporaries, addresses, and square partials. Reduction carries the retained activation, addresses, and row-statistic partials, plus any weight already issued. Scaling carries activation or scaled fragments with weight, addresses, and FP32 output. Packing retires each FP32 pair while packed pairs and store addresses remain live. Worked Example records the seed working-set bounds. If a changed lowering spills, shorten unpack/address lifetimes, then verify pack retirement. A persistent spill falsifies the live-set budget.
- Build self-check. Verify the seed hash and record the public-entry smoke and target compile results as the D0.1 delivery. The supplied seed already has the dispatch.

### D0.2 Seed reduction scratch access families

- Action: Complete the D0.1 CTA-private reduction scratch contract by recording separate shared-memory write and read instruction families for each card-selected SM100a seed specialization. [VERIFY: correctness]
- Purpose: Establish how warp partials and the final statistic cross the CTA-local scratch buffer before M1 tuning.
- Trigger condition: D0.1 has delivered the seed and the scratch access evidence is due before M0 closes. Inspect the scratch exchange wherever the selected reduction crosses warps.
- Cost: Bind the probe report to the exact seed source hash and record the disassembly as evidence for both access directions. Use the Worked Example readings as the anchor. [ESTIMATE] The recorded scalar access families are the candidate baseline for any future priced reopen of this scratch contract.
- Depends on: ⇐ D0.1.

### M0-gate

1. Whole-machine smoke certificate. On the locked local B300 runner invoke `run` at every actual card shape and synchronize each call. Record a passing launch-only probe for the exact gate source, with `PROBE PASS max_diff=n/a` and a workload-by-workload launch record.
2. Mechanism-verification line [VERIFY: ncu-direct] [ESTIMATE, seed dispatch and archived trace]. Require one kernel launch per nonempty invocation. Log the kernel family, grid, and block from the CUDA launch trace and compare to Worked Example. In particular, the single-row workload must take the seed's sharded path. A misroute, missing launch, or extra launch falsifies the dispatch contract.
3. Exact-source SM100 specialization check. Record the SHA-256 of the exported `kernel.py`, the actual single-row specialization selected by `run`, and its tensor signature, layout and alignment assumptions, constexprs, grid, and launch options. Cross-compile that same source and specialization for SM100a. Report the target, compile result, and resource metadata checks against §5 beside its synchronized B300 launch. Resolve compile and launch failures before closing M0.
4. Correctness and timing [VERIFY: correctness]. Submit `M0-gate` as a separate row. Require the unchanged card judge and integrity checks to pass and obtain a valid device reading for every official workload. Record the device geomean and its ratio to [MEASURED] `T_b` in §0. M0 closes on correctness, coverage, and mechanism evidence.
5. Scratch mechanism verification [VERIFY: correctness]. Require an exact-seed probe PASS backed by SM100a disassembly matching both access-family columns in Worked Example. Verify that the final scratch reload follows the second CTA rendezvous and feeds the row-scale computation, as recorded in job 1795804377. A missing or different write or read family fails the scratch contract.

### D1.1 Smaller-batch reduction latency

- Action: Reduce the sharded CTA's warp count within the existing sharded regimes for the smaller multi-row workloads in Worked Example, keeping the confirmed single-row specialization and seed stream dispatch.
- Purpose: Test whether fewer participating warps and cross-warp partials shorten the FP32 row-statistic critical path on B200 at low grid occupancy.
- Trigger condition: M0 passed, and the seed dispatch uses sharded CTAs on the smaller multi-row workload. Check recent campaign variants before spending a run.
- Cost: Each thread handles more columns, raising the live data per lane and potentially extending its local reduction or spilling. Keep the shard count and grid, CTA-local reduction topology, and FP32 statistic. Check the compiled B200 resource bounds before benchmarking. [ESTIMATE] If the compile leaves the same number of cross-warp partials or spills, the proposed reduction mechanism is falsified. If the partial count falls and official B200 case latency against `T_b` fails to improve, the payoff hypothesis is falsified.
- Depends on: ⇐ D0.1.

### D1.2 Large-batch streaming tile residency

- Action: Increase the number of independently normalized whole rows grouped in a streaming CTA while keeping the seed's launch width, vector access, row ownership, and guarded tail contract.
- Purpose: Test whether reusing weights across more rows and keeping more rows resident per SM improves large-batch streaming on B200.
- Trigger condition: M0 passed, and the seed selects the aligned streaming path. Apply the candidate in Worked Example to both the large even-tile and partial-tile workloads. Check recent campaign variants before spending a run.
- Cost: More rows per CTA extend the activation and output live sets. Fewer blocks reduce grid waves, while increased register or scratch use can reduce active CTAs. [ESTIMATE] Reject the residency hypothesis if compiled B200 occupancy yields no increase in resident rows or if the candidate spills. If the mechanism lands and the official B200 large-case times against `T_b` fail to improve, the payoff hypothesis is falsified.
- Depends on: ⇐ D0.1.

### M1-gate

1. Correctness and coverage [VERIFY: correctness]. For each independent delivery, require the unchanged card's full-workload correctness and integrity PASS and a valid device-time reading for every workload. On each exact export, repeat the M0 single-row specialization check and cross-compile each changed specialization selected by the card for SM100a.
2. Mechanism-verification line [ESTIMATE, seed launch and resource model]. For D1.1 check the CUDA launch trace for unchanged sharded grids and the lower CTA widths in Worked Example. Record the participating warp partials from a compiled reduction inspection and require a decrease versus the seed on the same workloads and toolchain. For D1.2 check the streaming grids in Worked Example and verify from SM100a compiled registers and scratch that resident rows per SM increase versus the seed under §5. Record the compiled artifact or probe verdict alongside the trace and check that the changed paths are spill-free.
3. Performance. Record each full-card device geomean relative to [MEASURED] `T_b` and the changed workload ratios against their board anchors. Preserve each distinct correct candidate commit for the coordinator while official trials are pending. Use full-coverage official B200 evidence on the exact export to judge gain over [MEASURED] `0.677491 SOL` for the seed. Check the changed cases for the predicted direction and report coverage, source hash, and comparison to the leader. Local B300 timing is directional evidence. Choose the official candidate and winner using the B200 resource model and confirmed B200 readings.

**Rulings for every gate**

| Ruling | Required evidence |
|---|---|
| PASS | Record one line per passed criterion with its `[MEASURED]` reading and job or submission. |
| DEFERRED | Supply measured reference reachability in the same resource envelope, measured local nonresponse with an explanation, and a named later gate with a falsifiable receiving lever. Correctness and structural completion are binary. |
| INFEASIBLE | Apply the metric-by-metric comparison and the reachability counter-proof in §6. The last structural gate settles any deferred line with PASS or INFEASIBLE. |
| N/A | Remove a line only upon runtime evidence that it is structurally inapplicable. Card coverage and correctness apply throughout. |

## 4. Known dead ends

- The current run stopped before evaluation because the milestone was missing (`../../run.log`). The current trajectory has no measured dead-end entries.
- [MEASURED] Campaign submission `106672` used one four-warp CTA per row and timed `6/7` B200 workloads. The single-row case returned `RUNTIME_ERROR` with empty detail. The hash-matched archive passed all card workloads locally at iteration 0 and recorded a successful SM100 cross-compile at its M0 gate. The failure cause remains unresolved. Treat the exact source hash as the retry boundary. Use the confirmed seed single-row path and require a full official verdict for changed submissions (`prior/B200_CAMPAIGN.json`, archived run `261127-053600-f73e`).

## 5. Global correctness / performance gate

- The card judge is authoritative. [ESTIMATE, configured SOL judge] The default elementwise bound is `0.01 + 0.01 × abs(reference)` with a required matched fraction of `0.99`. Preserve the judge's finite-value, output, integrity, and workload coverage checks.
- Use the unchanged device timing and workload set. Compare official SOL only with complete coverage. Keep the strongest confirmed official artifact, and check `pending_or_in_flight_trials` and `recent_rsi_variants` in the campaign before selecting a distinct candidate.
- [ESTIMATE, `prior/HARDWARE.md`] Budget at most 48 KiB default shared memory per CTA and 228 KiB shared memory per SM, including padding and dynamic scratch. A CTA may have at most 1,024 threads and 255 registers per thread. An SM has 65,536 registers, 64 warps, 2,048 threads, and 32 CTA slots. Use the tightest occupancy ceiling after register and shared-memory allocation rounding. The decisions use zero TMEM, no clusters, and no workspace. Include input, output, harness, and runtime headroom within 180,000,000,000 HBM bytes. If grid or workspace sizing depends on SM count, clamp `FK_TARGET_SMS` to the queried device count and use that count when the override is absent.

## 6. Rules

- Each delivery follows the decision DAG. Build substeps get a compile and probe self-check. Submit gates separately or use the driver's post-green `[CLOSES: M<k>-gate]` path, which records a separate gate row. Measure each delivery commit once after green. Reuse the reading for records of the same tree.
- Refine or revert a measured regression beyond the relevant timing noise before freezing it as foundation. State the shared knobs and budgets when bundling. Attribute a failed bundle to its composite ID and unbundle to obtain member-level attribution.
- Smoke-test newly mounted high-risk launch mechanisms individually. If the same multi-decision bundle fails whole-machine twice, unbundle it and follow the placeholder and restoration ledger in POLICY §3 before gate closure.
- Label observations `[MEASURED]` with their source and estimates `[ESTIMATE]` with their basis. Freeze the destination-passing signature and resource topology at M0. Tune the declared launch levers within that topology.
- Use the workspace seed, licensed local prior material, read-only card harness, this milestone, and applicable hardware KB. Keep hidden operator and other-branch source outside the delivery. Reject copied public code, kernel bodies in the milestone, and harness modifications.
- For INFEASIBLE, provide a metric-by-metric reference comparison and the meta diagnosis only when reachability is BLOCKED. [ESTIMATE, policy threshold] The counter-proof requires `floor_opt > 1.20 × target`.

**Tightness rules for performance metric lines**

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

- [ESTIMATE, fixed card contract] Hidden width `H = 2048` and `epsilon = 1e-6`. The isolated single-row workload `wl1` has UUID `b8b3dda7-8959-4a11-bd6a-59863bc6fffc`.
- [MEASURED] The workspace `kernel.py` and `prior/submission.py` have SHA-256 `f21be2479b207d02f46262624afc51df8db7e4398949a189fb655c0ca0b31b53`, matching official seed `106629` with `7/7` timed. The official `106672` source has SHA-256 `e929de324e43a1f83deaf5e01ad6e85f78294ca98b46f85678daad9325f114c2`.

| D0.1 seed regime | [ESTIMATE, constants and launch options read from the seed] |
|---|---|
| Contiguous, first matching batch upper bound | `6 → 4 shards, 8 warps`, `34 → 4 shards, 4 warps`, `79 → 2 shards, 4 warps`. Grid is batch × shards. |
| Contiguous above batch 79, device major at least 10, all three base pointers 32-byte aligned | Start at 2 rows/CTA and 8 warps, with 32-byte vector I/O and a ceiling-divided grid. Distinguish full tiles from the partial tile. |
| Remaining nonempty calls | Stride-aware row path with 1 shard and 4 warps. |
| Both kernel families | Start with 1 pipeline stage and FP fusion disabled. |

| Workload | [ESTIMATE] Card batch | [ESTIMATE] Seed kernel | [ESTIMATE] Grid | [ESTIMATE] Threads/CTA | [MEASURED] B200 T_b (ms) | [MEASURED] B200 T_SOL (ms) |
|---|---:|---|---|---:|---:|---:|
| wl0 | 6 | Sharded row | (6, 4, 1) | 256 | 0.005184 | 0.0004 |
| wl1 | 1 | Sharded row, exact SM100a check | (1, 4, 1) | 256 | 0.006272 | 0.0004 |
| wl2 | 34 | Sharded row | (34, 4, 1) | 128 | 0.0051045 | 0.0004 |
| wl3 | 79 | Sharded row | (79, 2, 1) | 128 | 0.005088 | 0.0005 |
| wl4 | 16254 | Aligned streaming, full tiles | (8127, 1, 1) | 256 | 0.0401125 | 0.0178 |
| wl5 | 12383 | Aligned streaming, partial tile | (6192, 1, 1) | 256 | 0.03184 | 0.0136 |
| wl6 | 64 | Sharded row | (64, 2, 1) | 128 | 0.0050565 | 0.0005 |

- [MEASURED, job 1795804377] The archived same-seed B300 launch trace matched every grid and block in the table. The same job's offline SM100a builds give seed non-accumulator live working-set bounds across each path, in 32-bit words per lane, in feed, reduction, scale, and pack order. The maxima across the sharded specializations were `17 / 18 / 19 / 12`. The streaming maxima were `24 / 26 / 30 / 25`. These are live-range observations for the seed, with observed compiler allocations used for occupancy accounting. Board times and workload IDs come from `eval/leaderboard/problem.json`.

**D0.2 CTA-private reduction scratch**

| Seed specialization | [MEASURED] SM100a scratch write family | [MEASURED] SM100a scratch read family | [MEASURED, job 1795804377] Final reload PC |
|---|---|---|---|
| Sharded row (`wl0`, `wl1`) | Scalar 32-bit `STS` | Scalar 32-bit `LDS` | `0x0550` |
| Sharded row (`wl2`) | Scalar 32-bit `STS` | Scalar 32-bit `LDS` | `0x0680` |
| Sharded row (`wl3`, `wl6`) | Scalar 32-bit `STS` | Scalar 32-bit `LDS` | `0x0640` |
| Streaming, full tiles (`wl4`) | Scalar 32-bit `STS` | Scalar 32-bit `LDS` | `0x04a0` |
| Streaming, partial tile (`wl5`) | Scalar 32-bit `STS` | Scalar 32-bit `LDS` | `0x04f0` |

- [MEASURED] Offline SM100a disassembly of the SHA-256-matched seed above with Triton `3.6.0` and CUDA `13.2.78` shows scalar `STS` and `LDS` for both the warp-partial exchange and the final statistic. The final `LDS` follows the second CTA rendezvous and feeds the scale computation. Its instruction offset matches job 1795804377 for each specialization.

- [ESTIMATE] D1.1 uses 4 warps on `wl0` and 2 warps on `wl2`, `wl3`, and `wl6`. The batch and shard grids stay as in M0. The targeted CTA widths are 128 and 64 threads, respectively. Leave `wl1` at its 8-warp specialization and preserve the streaming options. Differing numbers of warps contributing to the reduction must be established from the compiled variants.
- [ESTIMATE] D1.2 uses 4 rows/CTA with 8 warps. The resulting streaming grid is `(4064, 1, 1)` on `wl4` and `(3096, 1, 1)` on `wl5`. Both candidates use a guarded final partial tile. The warp limit permits at most 8 resident CTAs at this width, so the warp-only bound rises from 16 to 32 resident rows per SM. Compute effective resident rows by multiplying the rows/CTA by the strictest compiled CTA residency limit in §5. Compare to the compiled seed limit rather than the warp-only ceiling. At the B200 peak HBM rate, one read and one write of the BF16 activation cost at least approximately `0.01665 ms` and `0.01268 ms` on `wl4` and `wl5` if served by HBM, excluding weights. This makes the gain hypothesis higher effective utilization and weight reuse.
