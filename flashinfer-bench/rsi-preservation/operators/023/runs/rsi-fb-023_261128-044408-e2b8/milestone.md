# RMSNorm milestone

## 0. Problem statement and target

- Operator — destination-passing RMSNorm with a shared weight vector. The frozen card and workload group are in `eval/leaderboard/problem.json`. The workload table is in Worked Example.
- Architecture reference — SOL-ExecBench B200 scoring baseline `T_b`, geometric mean **0.01593172598755206 ms** [MEASURED, `arch_baseline.json`]. `eval/leaderboard.py` uses the frozen board timing protocol, a single call after an L2 flush with its CUPTI kernel span. The card's FP32 PyTorch definition is the correctness judge.
- Official objective — match or exceed **0.929768** SOL at full coverage [MEASURED, B200 leader 104773]. The verified starting point is **0.829062**, full coverage [MEASURED, B200 106230]. The separate RSI device target is the geometric mean of the board's `T_SOL` values [MEASURED, board values in Worked Example, diagnosis threshold].
- Hardware — NVIDIA B200 SM100/SM100a with 148 SMs [MEASURED, hardware profile in `prior/HARDWARE.md`]. GB300 SM103 is the development device for correctness, compatibility and diagnostics. Use B200-normalized capacity at most 1.0 [ESTIMATE, mandated model ceiling] for the actual operation and instruction path. This is BF16 storage and FP32 arithmetic, including packed FP32 pairs in the native seed. MMA work is zero [ESTIMATE, seed arithmetic]. Clamp `FK_TARGET_SMS` to the queried SM count when the override is set. Use the queried count otherwise.
- Resource envelope [MEASURED, B200 specification values recorded in `prior/HARDWARE.md`] — 48 KiB default shared memory per CTA, 227 KiB with opt-in and 228 KiB per SM. At most 65,536 registers per SM, 255 per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs and 1,024 threads per CTA. Cluster width at most 8, with explicit SM100 support and opt-in required up to 16. TMEM at most 512 columns per SM. HBM at most 180,000,000,000 bytes including the harness and native allocations. Determine effective residency from the strictest compiled-resource and scheduling limit.

target_ms: 0.0010260893
target_window: device

## 1. Problem contract (Math Spec)

- `run(hidden_states, weight, output)` writes a destination of the same logical shape as `hidden_states`. The input and output are BF16 matrices with axes `(B, H)`. The BF16 weight has axis `H` and is shared by all rows. Honor the supplied strides and offsets.
- For each row `r`, compute `s[r] = rsqrt(sum_j(FP32(x[r,j])²) / H + epsilon)` and write `y[r,j] = BF16((FP32(x[r,j]) × s[r]) × FP32(w[j]))`. The card fixes `epsilon = 1e-6` [MEASURED, frozen definition]. The denominator counts valid columns.
- Use the frozen card comparison, including its configured numerical tolerance and integrity checks. For a mismatch, check the row extent, stride and alignment guards, FP32 accumulation and epsilon, and final BF16 conversion.

## 2. Decision DAG + phase order

| Phase | Goal | Decisions | Closing gate |
|---|---|---|---|
| M0 | Establish the real, full-coverage seed and its dispatch and resource contract | D0.1 | M0-gate |
| M1 | Evaluate the planned small-grid row-reduction mode independently of the other seed branches | D1.1 ⇐ D0.1 | M1-gate |

- The board reference has latency data and no NCU signature in `arch_baseline.json`. Use the seed's local launch footprint [MEASURED, GB300 job 1795841058, `wl0`] as a mechanism reference. The frozen board baseline remains the timing anchor. Automatic per-iteration NCU is disabled in `loop.toml`. Collect launch evidence with an explicit GPU probe or the card profiler.
- M0 fixes dispatch outside the eligible small-batch regime and defines both reduction modes inside that regime. The runnable M0 selects the verified seed mode. M1 evaluates the other mode through the same dispatch contract, with the same destination ABI, precision, affine row dataflow and single-kernel-per-call boundary.

## 3. Decision details

### D0.1 Establish the verified seed [VERIFY: ncu-direct]

- Action — Adopt the supplied, hash-matched `kernel.py` for B200 submission 106230 as the runnable seed and freeze the dataflow and dispatch contract below.
- Purpose — Restore an executable entry point and a full-coverage control for an independently judged B200 trial.
- Trigger condition — The campaign hash matches the checked-in seed and there is no whole-machine gate result for this lineage [MEASURED, campaign manifest and iteration-zero diagnosis].
- Cost — The native multi-warp modes use shared memory and a rendezvous for row statistics. The replicated mode increases input reads to let each CTA finish its own output segment. Dynamic shared memory in some seed launch modes limits residency. Use the actual launch and opt-in configuration for the B200 budget.
- Depends on — none.

| Resource-topology contract | Seed configuration |
|---|---|
| Algorithm and ABI | One fused launch per nonempty call. Row-local FP32 statistics and BF16 output. Inputs and statistics have no cross-kernel intermediate ABI or workspace. Replicated CTAs own disjoint output segments and each obtains the complete row statistic locally. Empty batches return without a launch. |
| Dispatch and tile | Alignment- and stride-guarded vector native path for the seed's covered batch regimes, a strided fallback and an exact-width large-row Triton path. Seed starting values and launch regimes are in Worked Example. |
| Shared-memory inventory | Native seed modes hold scalar FP32 row partials using per-row scratch. Participant warps publish scalar partials and consume a vector of combined partials after one row rendezvous [MEASURED, seed source and launch footprint in job 1795841058]. Dynamic reservation belongs to placement. The planned warp-local mode's scratch and dynamic reservation are zero [ESTIMATE, one warp owns the row]. |
| Value residency and order | Keep the active input/output fragment and FP32 partial accumulators in registers through row reduction and normalization. Weight fragments are consumed at output. The pinned reduction modes are the seed's intra-CTA exchange and the planned single-warp row reduction. MMA intermediate consumption-path ledger — none. |
| Supply and phase | [SYNC: none] [GATHER: none] [PHASE: none]. Loads have affine addresses. The seed rendezvous is a one-time exchange among symmetric reduction warps, with no streaming supply handoff. |

If the source hash already matches, record the seed hash and the smoke job under D0.1 without changing kernel code.

### M0-gate

- [ ] **Whole-machine smoke prerequisite** — the seed lowers and completes a synchronized launch for all card workloads, covering the native and exact-width Triton branches. Smoke the stride/alignment fallback with a valid view as well. Preserve the case metadata and probe verdict.
- [ ] **Correctness [VERIFY: correctness]** — the unchanged evaluator passes the full workload group on this lineage.
- [ ] **Mechanism-verification line [VERIFY: ncu-direct]** — on the seed's profiled workload, require one fused launch and match `block_size`, `grid_size`, `smem_static` and `smem_dynamic` to the seed footprint in Worked Example [MEASURED, GB300 job 1795841058]. An explicit launch probe supplies the capture when automatic NCU is off.
- **NCU Analysis (advisory)** — compare barrier and long-scoreboard stalls and check local sectors against the GB300 seed capture. The B200 seed score is the campaign control. M0 closes on architecture and correctness.

### D1.1 Evaluate warp-local reduction on an underfilled grid

- Action — Select the planned single-warp row-reduction mode in a separate Triton trial for eligible contiguous, aligned small batches and dispatch the other inputs through the seed.
- Purpose — Remove the shared-memory partial exchange and CTA rendezvous from the small-grid reduction. The test asks whether that saves more on B200 than running fewer warps and doing more work per lane [ESTIMATE].
- Trigger condition — After M0-gate passes, test when the batch fits the small-grid bound in Worked Example and full-row per-warp ownership is legal. Campaign feedback below identifies the launch paths to check first.
- Cost — The trial uses a single CTA per row with one warp, one initial stage, no cluster, PDL disabled and zero shared memory, TMEM and added workspace [ESTIMATE, proposed parameters]. Cap compiled registers at 96 per thread and require zero spill for the candidate comparison [ESTIMATE, a register budget of 3,072 per CTA before allocation rounding]. Fold rounded register use, warp and CTA limits into residency. Per-lane work and the row's dependency chain grow, and the single-row seed comparison also changes PDL. Check the eligible non-PDL seed cases for evidence of the reduction mechanism and use official B200 for the net payoff.
- Depends on — ⇐ D0.1.

- [MEASURED, official B200] **107848** scored **0.822578** at full coverage. Its gap to seed **106230** makes the separately testable small-batch mechanism the priority. **107412** scored **0.737735**, with one `RUNTIME_ERROR` in Worked Example. **107827** followed the recorded standard Triton multi-warp split-row variant and returned `RUNTIME_ERROR` on two other workloads. The grader gave no cause. Before promotion, run these three UUIDs through the actual SM100-compatible dispatcher. Capture each case's shape, strides, dtype, alignment, compiled target and synchronized launch outcome. Exercise the candidate on an eligible failure case and the seed route on out-of-domain failure cases.
- [ESTIMATE] Test the complete workload group on the candidate commit with the original judge and export path. Check compilation for SM100 as well as the local SM103 launch. If dispatch differs from the contract, the full workload group fails, or the compiled candidate uses shared scratch or spills, fix the specific issue or reject the trial. A valid mechanism with no official B200 score gain falsifies its expected net benefit.

### M1-gate

- [ ] **Smoke and correctness [VERIFY: correctness]** — qualify the distinct candidate commit on all card workloads, including the historical error UUIDs, before official evaluation.
- [ ] **Mechanism-verification line [VERIFY: ncu-direct]** — on `wl0`, use a targeted GPU launch probe to show the single-warp block and `smem_static = smem_dynamic = 0` [ESTIMATE, removal of the cross-warp exchange and placement reservation], down from the measured seed launch footprint in Worked Example. Verify the one-CTA-per-row grid and the reported spill budget on the same launch.
- [ ] **Device performance record** — record the full-group CUPTI device geometric mean against `T_b` [MEASURED, `arch_baseline.json`] and the same-tree correctness result. Local readings support diagnosis.
- [ ] **Official B200 payoff** — hand the qualified commit to the coordinator for full official evaluation. Evaluate gains using the board's frozen per-workload `T_b` and `T_SOL`. Promote only a full-coverage score above **0.829062** [MEASURED, B200 106230], and report its gap to **0.929768** [MEASURED, B200 104773]. Until the result arrives, keep the candidate pending and retain the seed.
- **NCU Analysis (advisory)** — compare barrier and scoreboard stalls, local-memory sectors and lane utilization on the eligible seed and trial workloads to diagnose longer per-lane work.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| — | No student experiment recorded in this lineage | — | — |

## 5. Global correctness / performance gate

- Correctness is binary for the entire frozen workload group. Use the stock dtype, layout, FP32 reference, per-tensor comparison and tolerance in the card evaluator. Preserve the DPS inputs and output and the official timing protocol.
- Compare full-coverage official B200 SOL for campaign ranking. Record the separate RSI device geometric mean in its declared window. If the small-grid launch footprint misses, inspect dispatch, compiled warp count and shared allocation. If it matches while official B200 SOL falls short of the seed, inspect per-lane work, register spills and the loss of CTA-level concurrency before revisiting the hypothesis.

## 6. Rules

- Choose delivery granularity within each phase. Submit gate rows separately. Build-phase decisions use NEUTRAL records and a compile-and-probe self-check. Once green, record a measurement for every code commit and apply the watermark within measurement noise. Bundled decisions use a joined decision ID and state the shared budgets. Attribute bundle results to the bundle.
- Mount any newly introduced high-risk launch mechanism individually and smoke each mount. If the same bundle fails twice in a row, unbundle it before retrying. If that failure triggers a temporary conservative form, use the required `[PLACEHOLDER: <decision> → <real form>]` and `[RESTORED: <decision>]` ledger and clear it before closing the gate.
- Apply the four-state gate ruling. **PASS** records one line with a [MEASURED, job] source. **N/A** removes a structurally inapplicable line. **DEFERRED** requires measured same-envelope reference reachability, measured local nonresponse with a mechanism explanation, and a named receiving gate with a falsification test. Correctness and structural completion are rigid. **INFEASIBLE** requires a metric-by-metric comparison and a reachability counter-proof. Report it through meta diagnosis only when the optimistic floor exceeds the target by the policy's factor of 1.20 [ESTIMATE, policy threshold]. Close or rule every deferred line by the final gate.
- Mark numbers [MEASURED] with their source or [ESTIMATE] with their derivation. Use the supplied card, `kernel.py`, licensed `prior/` material, policy and certified `hw_kb/triton/` as authorized. The seed carries an Apache-2.0 SPDX header. Treat sealed reference trees, configured reference-source paths and hidden evaluator materials as forbidden sources. Reject copied optimized bodies, online code in milestones/KB/probes and changes to the evaluator or integrity checks. Describe externally learned mechanisms in original words and certify them on GPU per KB rules.

**Tightness rules (template §B, quoted)**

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

- [MEASURED, `eval/leaderboard/problem.json`] Hidden size `H = 1536`, BF16 input/weight/output, `epsilon = 1e-6`. The board values below are in ms. Their geometric means supply the scoring baseline and the separate device target.

| Case | Batch | Workload UUID | Board `T_b` | Board `T_SOL` |
|---|---:|---|---:|---:|
| wl0 | 7 | `a31ba22f-b640-4013-a369-daff2137fbe5` | 0.0099045 | 0.0004 |
| wl1 | 1 | `88f9970d-0b80-4ccf-9b9a-7790fd916b48` | 0.00992 | 0.0004 |
| wl2 | 32 | `40f74bf7-a557-494c-b93d-8d863e6319f2` | 0.009968 | 0.0004 |
| wl3 | 18 | `6661b4a5-3293-462c-9690-b1314d5adae6` | 0.009984 | 0.0004 |
| wl4 | 539 | `487a514f-e33b-4247-a42a-4abe569fec45` | 0.014192 | 0.0008 |
| wl5 | 14521 | `1a428793-51ec-4eba-9d7c-9b7032d059eb` | 0.059472 | 0.012 |
| wl6 | 11949 | `a4b033fd-c564-4bef-b4bd-b6c78174270a` | 0.050369 | 0.01 |
| wl7 | 64 | `c2c0808b-f368-434a-bbd7-09c79cec998b` | 0.0099845 | 0.0005 |

- [MEASURED, official B200] 107412 failed `wl1` and timed 7/8. 107827 failed `wl2` and `wl5` and timed 6/8. Both reported `RUNTIME_ERROR` on the failed cases.
- [MEASURED, source inspection of the 106230 seed] The native path checks contiguity and 16-byte alignment and uses eight BF16 elements per vector. Replicated CTAs use 96 threads for batches through 128, with the batch-32 exception using one 192-thread CTA per row. The paired-row mode uses 384 threads through batch 1024. The larger-batch mode has two rows per CTA and three 512-element spans with two warps. The strided fallback uses a masked 2048-element tile with four warps. Check the seed's actual cluster sizing and reservation against the hardware envelope. Any width above the eight-CTA portable limit requires confirmed SM100 support and opt-in.
- [MEASURED, GB300 job 1795841058, `wl0`] `rmsnorm_split` launched with 96 threads, 14 CTAs, 192 B static and 49,152 B dynamic shared memory per CTA.
- [ESTIMATE, D1.1] Start at `B ≤ floor(effective SMs / 8)` to cap this one-CTA-per-row trial at roughly one eighth of the SM count. At the 148-SM B200 budget this is `B ≤ 18`, covering `wl0`, `wl1` and `wl3` when the alignment and layout checks pass. At `H = 1536`, a 32-lane warp owns 48 valid elements per lane on average. On `wl0` expect 7 CTAs of 32 threads and zero shared bytes. The official workflow exercises all eight workloads on the same candidate commit.
