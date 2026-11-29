# rsi-fb-020 milestone

## 0. Problem statement and target

- Compute the local contribution of grouped, block-scaled FP8 MoE with DeepSeek routing. The destination-passing `run` interface, tensor contract and workload group come from `eval/leaderboard/problem.json`. Concrete workload axes are in the Worked Example.
- `eval/leaderboard.py` runs the frozen PyTorch definition for correctness. The timed reference is the official B200 scoring baseline `T_b` from `arch_baseline.json`. Measure a single call with cold L2 using the card's `cupti_kernel_span` device window and aggregate workload latencies by geometric mean. Use the full official B200 SOL result for candidate ranking.
- The architecture seed is the checked-in `kernel.py` matching `prior/B200_CAMPAIGN.json` submission 106686 [MEASURED, official B200 SOL 0.932883 with full coverage]. The latest completed submission 107613 [MEASURED, official B200 SOL 0.931619 with full coverage] tested long-sequence projection scheduling and leaves 106686 as the seed for the sparse pipeline comparison. Submission 104767 sets the objective [MEASURED, official B200 SOL 1.000000].
- Hardware is B200 SM100/SM100a for grading and GB300 SM103 for local build, correctness and diagnosis. Apply `prior/HARDWARE.md` ceilings before tuning, including concurrent CTA usage, and cap effective SMs using `FK_TARGET_SMS` clamped to the queried device count. Use the queried count when the override is absent. B200-normalized capacity is at most unity for each actual instruction and data type.
- [MEASURED, frozen B200 board baseline and `task.toml`] The device target is the geometric mean of the card's `T_SOL` readings, equivalent to dividing the timed `T_b` baseline by the ratio in the Worked Example.

target_ms: 0.1102790173
target_window: device

## 1. Problem contract (Math Spec)

Let `T` be token count, `E` global experts, `L` local experts, `H` hidden width, `I` intermediate width and `Q` scale-block width. `G`, `P`, `J` and `K_r` denote the number of routing groups, scores summed per group, groups retained and experts selected, respectively.

| Card tensor | Axes in storage order | Type |
|---|---|---|
| Routing logits and routing bias | `[T,E]` and `[E]` | FP32 and BF16 |
| Hidden states and scales | `[T,H]` and `[H/Q,T]` | E4M3FN FP8 and FP32 |
| First expert weights and scales | `[L,2I,H]` and `[L,2I/Q,H/Q]` | E4M3FN FP8 and FP32 |
| Second expert weights and scales | `[L,H,I]` and `[L,H/Q,I/Q]` | E4M3FN FP8 and FP32 |
| Local expert offset and routing factor | scalars | INT32 and FP32 |
| Output | `[T,H]` | BF16, caller-owned |

- **Routing** — Take the sigmoid of each token's logits. Add the bias for selection, sum the largest `P` biased values in each contiguous group and keep the top `J` groups. Select the top `K_r` biased scores in the retained groups. Normalize the selected **unbiased** sigmoid values by their sum plus the card epsilon, then multiply by the routing factor. The denominator includes selected remote experts. Each rank contributes only experts in its local interval.
- **Expert computation** — Dequantize hidden states by token and channel block. Dequantize each weight using its expert, output block and reduction block scale. The first projection produces halves `x1` and `x2` in that order. Apply `x1 × x2 × sigmoid(x2)`, then project back to hidden width with the second weight. Sum each local expert's contribution into its token with the routing weight and round the resulting output to BF16. A token with zero local routes contributes a zero vector. The frozen judge is authoritative for selection boundaries and numeric tolerance.

## 2. Decision DAG + phase order

| Phase | Decision and delivery | Closing gate |
|---|---|---|
| M0 | D0.1 establishes the runnable seed and freezes its data flow, ABI and resource topology. | `M0-gate` |
| M1 | D1.1 ⇐ D0.1, after `M0-gate`. Compare sparse gate/up operand pipeline depths independently on the seed. | `M1-gate` |
| M2 | D2.1 ⇐ D1.1, after `M1-gate`. Verify the recorded seed projection schedule and live-set baseline. | `M2-gate` |

- `T_b` anchors the RSI timing target. Submission 106686 anchors the official B200 A/B and job 1795822394 anchors the matched GB300 architecture checks. The B200 board baseline supplies aggregate timing. Per-kernel gates use the matching seed's recorded diagnostics and SM100a compiler probes.

## 3. Decision details

### M0 — runnable seed and frozen architecture

#### D0.1 Seed data-flow and resource contract [VERIFY: correctness]

- **Action** — Establish the hash-matched seed as the first runnable lineage with the ABI, dispatch and resource topology below.
- **Purpose** — Preserve the known full-coverage B200 path and give the student a runnable architecture with an attributed baseline for later independent decisions.
- **Trigger condition** — Iteration zero exited `EXHAUSTED` with no milestone or evaluation rows. The staged source matches submission 106686 in the campaign record [MEASURED, source SHA-256 and official result].
- **Cost** — The contract materializes compact expert rows and two projection-boundary tensors in global scratch. CTA-local staging, reduction scratch and accumulators consume resources for each resident CTA. Check compiled metadata and the largest card workload against the B200 limits.
- **Depends on** — None.

**Data flow and intermediate consumption ledger** [MEASURED, hash-matched seed source and SM100a compilation]

| Producer → consumer | Hand-off and ownership | Ruling and falsification |
|---|---|---|
| Clear → route and down projection | Clear per-expert INT32 counts and the token-major FP32 output accumulator. The route kernel owns token selection. Its per-expert slices store INT32 token IDs and FP32 route weights. | Verify reset, zero-local-route output, and normalization over the global selection with the card. |
| Route → plan → both projections | Plan publishes INT32 packed row offsets, tile offsets, live tile count, live row count and tile-to-expert map. Both projections use the same expert row order and live tile mask. Reserve at most `K_r × T` packed rows and a ceiling-divided tile capacity plus one tail allowance per local expert. | Verify coverage of live rows, exclusion of padded rows and common ordering across projections. |
| Gate/up → SwiGLU → down projection | Gate/up writes the logical `[packed row, gate/up channel]` FP32 intermediate in global memory. SwiGLU reads both halves, writes a block-major sequence of E4M3FN residual terms within each packed row and a separate FP32 scale indexed by `[channel block, packed row]`. Down consumes those terms as its activation operand. | The producer accumulator is logically row-by-channel after the sparse weight-first result is reoriented. The consumer requires blockwise packed FP8 activation with a different representation and a separate kernel lifetime. Keep the global hand-off and consumer-local operand staging [SOURCE: smem]. Probe the ABI and compiled operand readback path. A changed orientation, cross-kernel register lifetime or transposed storage falsifies this contract. |
| Down projection → destination write | Apply the FP32 routing weight to a completed expert row and scatter-add by token into the FP32 accumulator. The final kernel casts once to the caller's BF16 destination. | Verify accumulation for repeated tokens, untouched input buffers and output overwrite under the frozen judge. |

**Resource topology and launch ownership** [MEASURED, hash-matched seed source, job 1795822394 and aligned SM100a cross-compile]

- Preserve separate clear, route, plan, gate/up, SwiGLU, down and destination-write launches. Both projections use the capacity-bounded tile-by-column grid with a live tile guard. Only SwiGLU becomes persistent in the long-sequence regime. Preserve the seed's row, output and reduction tiles, operand orientation, warp counts and activation dispatch from the Worked Example. Stage depth is a starting value and is tuned in M1.
- [SYNC: none] The CTA owns operand issue and consumption. Compiler-managed MMA completion synchronizes within the same CTA, while stream ordering publishes the global hand-offs between launches. [PHASE: none] There are no separately scheduled same-role consumer warpgroups.
- [GATHER: serial] A CTA resolves the expert, tile and token addresses before the dependent hidden-state loads. It retains the tile's resolved token indices for reuse across reduction blocks. Across independent CTAs, warp scheduling can cover the address dependency. Down resolves the packed row from the same plan and reuses the route's token and weight for its scatter.
- **Projection shared buffers** — Each CTA owns a weight tile, activation tiles for the projection's terms and, on the pipelined path, scale slots. Seed sparse write/read atoms are vector shared stores and MMA shared descriptors. Seed standard write/read atoms are asynchronous global-to-shared copies and matrix loads, with scalar or vector shared reads for scales. The operand buffers support the ledger's down-activation staging and the paired weight feed in both projections. Sparse MMA also owns compiler-managed completion slots. Route and SwiGLU may use compiler-owned reduction scratch within their own CTA lifetimes. There is no shared exchange allocation across the launches.
- **Issue order and live set** — Entry retains route and address state plus the running FP32 sum. A reduction-block trip holds only that trip's logical activation terms, weight tile, scale values and FP32 partials in the consumer, with any younger supply in shared slots. Sparse consumes FP8 from shared descriptors, completes the tensor-memory partial and reads it for FP32 scale promotion. In the standard path, shared supply for a younger block can progress during the current block's register-fed MMA and promotion. The promotion ends the partial's live range before the next reuse of the accumulator slot. At writeback retain the completed FP32 sum and destination metadata. Budget with compiled registers, dynamic plus static shared storage and TMEM, using the strictest concurrent residency bound in the Worked Example. If a specialization spills or exceeds the envelope, inspect extended live ranges and reduce non-accumulator temporary lifetimes before gate submission.

#### M0-gate — smoke, correctness and mechanism checklist

- [ ] **Entry prerequisite** — The lineage holds a passing whole-machine smoke probe. Every launch in the delivery list lowers at real card shapes and completes, covering the dispatch regimes in the Worked Example. Record the job and exercised roles.
- [ ] **Correctness** [VERIFY: correctness] — Submit `M0-gate` as its own row for the full card. Every workload passes the board judge and integrity checks. Record the device geomean with the whole-machine reading.
- [ ] **Architecture** [VERIFY: ncu-direct] — Match the representative seed's ordered launches, projection grids and CTA sizes in the Worked Example [MEASURED, job 1795822394]. Verify seed dispatch and global ABI in a probe across regimes and check exported SM100a operand types and resource caps. Use the compiled resources as bounds and evidence of conformance.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — For matched local representative input, `stall_long_sb` for each projection is at most its seed-band upper bound in the Worked Example [ESTIMATE, derived from job 1795822394]. Local spill load and store sectors are zero [MEASURED, same job on the seed]. Use the card's NCU command for an explicit profile when the automatic collector is disabled.

### M1 — sparse gate/up operand lookahead

#### D1.1 Compare sparse gate/up pipeline depths [VERIFY: none]

- **Action** — Run the Worked Example's loop-stage A/B only in the sparse gate/up projection. Keep the consumer's reduction block, MMA path, numerical representation, launch geometry and other seed specializations fixed.
- **Purpose** — Test whether issuing younger operand copies while the current reduction block is consumed raises official B200 SOL. The supply stage carries a complete reduction block at the same granularity consumed by the scaled dot step.
- **Trigger condition** — M0 closes on seed 106686 [MEASURED, official B200 SOL 0.932883]. The matched GB300 preflight shows low tensor activity, non-saturating DRAM utilization and zero spill sectors in the representative sparse gate/up [MEASURED, job 1795822394]. Long-sequence scheduling trial 107613 [MEASURED, official B200 SOL 0.931619] motivates isolating the sparse pipeline instead of repeating that scheduling change.
- **Cost** — Extra shared operand slots, copy bookkeeping and prologue/drain work can offset latency hiding. Check the actual aligned and unannotated compiler specializations against the Worked Example and use only the legal alignment facts emitted by the card launch. A missing operand lookahead footprint falsifies the mechanism. A full-coverage official B200 result at or below the seed falsifies the promotion hypothesis for this A/B.
- **Depends on** — ⇐ D0.1.

- **Expressibility** — [EXPR: A=triton.language.range(arg1, arg2=None, step=None, num_stages=None, loop_unroll_factor=None, disallow_acc_multi_buffer=False, flatten=False, warp_specialize=False, disable_licm=False); B=cp.async.wait_group 4; C=->] [MEASURED, local SM100a cross-compile on the aligned source specialization] The API exposes the loop setting. The lower-level spelling is the emitted wait in that build. Confirm the actual launch's specialization with the probe below. Direct instruction escape requires a certified SM100 KB path or a `PROBE PASS` result before use.

#### M1-gate — correctness, effective pipeline and official result

- [ ] **Correctness** [VERIFY: correctness] — Full card and integrity PASS on GB300, with compatible SM100a lowering. Run the official B200 comparison with full workload coverage.
- [ ] **Mechanism-verification line** — Record `PROBE PASS` for the sparse gate/up copy-depth axis. The probe prints `triton.language.range`, the requested loop stage value and the effective compiled operand and wait footprint for both arms on the actual specialization. The seed has no queued async operand lookahead. The candidate must issue later-block operand copies before current-block consumption with a nonzero steady-state wait allowance and drain at exit. Check the aligned footprint and resource bounds in the Worked Example. Keep compiler IR/PTX/SASS as probe evidence and record the verdict on its own. [MEASURED, local aligned SM100a cross-compile] The comparison separates actual activation-and-weight overlap from a wait that covers scales alone.
- [ ] **Performance** — The official B200 A/B passes on full coverage and a score above the seed [MEASURED, submission 106686, SOL 0.932883]. Report submission IDs, workload coverage and the corresponding card device geomean against `T_b`. GB300 counters and latency are diagnostic. A pending official verdict leaves the comparison open. A completed losing candidate leaves 106686 as the promoted seed.

**Advisory NCU analysis** — On the representative sparse case compare gate/up `stall_long_sb`, tensor activity, shared usage, local-memory sectors and kernel duration against the seed. The frozen dense case can serve as a dispatch control. Attribute any gain to the probe-confirmed pipeline before closing the gate.

### M2 — seed projection schedule and live-set record

#### D2.1 Complete the seed projection record for D0.1 [VERIFY: ncu-direct]

- **Action** — Use the schedule and live-set pairs below as the seed reference when preparing the D1.1 comparison. File their conformance evidence under D2.1 as a notes-only delivery after M1. If D1.1 already ran, use its seed arm for the comparison. [ESTIMATE, candidate for a future priced D0.1 amendment] Adopt these pairs as the formal foundation clauses if a later verdict prices reopening D0.1.
- **Purpose** — Identify what each projection actually overlaps and which fragments pay for that overlap. Give D1.1 a baseline for distinguishing later-block operand supply from same-block completion and scale-only prefetch.
- **Trigger condition** — Seed 106686 scored 0.932883 with full B200 coverage [MEASURED, official B200]. Trial 107613 scored 0.931619 with full coverage [MEASURED, official B200]. Use the seed schedule and live sets as the control for the already-planned sparse gate/up experiment following that loss.
- **Cost** — Trace the compiled seed for both projections and dispatch families. Account for the B200 limits on the combined live registers, shared operands and TMEM at concurrent CTA residency. If the budget is exceeded, shorten the lifetime of copy addresses and predicates first, then release packed operands at their last conversion and partials at their last promotion. If spill remains, report the segment and evidence to meta for a new ruling.
- **Depends on** — ⇐ D1.1.

**Paired issue order and live set** [MEASURED, hash-matched seed 106686, launched SM103 specializations and corresponding Triton 3.6.0 SM100a IR, PTX and machine instructions]. Here `j` is a reduction block within one CTA's output tile. The Worked Example gives the prefill counts and live-word caps for the segment rows.

| Segment | Issue, wait target and overlapping work | Coexisting fragments |
|---|---|---|
| Entry / prologue | Resolve route and tile metadata before operand addressing. Sparse primes no later block. Standard issues and commits the initial blocks' weight, weight scale, activation terms and row scale before the first consumer wait. Copies can progress while the remaining prologue addresses and predicates are prepared. | Route indices, row validity, operand bases and copy/address state. Standard's prefetched data stays in shared slots. |
| Supply — sparse | Load and stage the current block `j`'s E4M3 weight and activation terms. Publish the shared operands to the MMA path before issue. The seed issues this supply in the same trip that consumes it. | Current packed operand staging fragments, route/address state and running FP32 sum. The descriptor-fed MMA uses the shared tiles. |
| Supply — standard | At the head of trip `j`, wait for the oldest copy groups covering `j` before loading operands from shared. The prologue issued `j` for the first trips. Thereafter the refill for `j` was issued two trips earlier. The younger block `j+1` can remain in flight. | Current shared-to-register operand fragments, copy/slot metadata, scales as loaded and running sum. Younger blocks occupy shared slots. |
| MMA / completion — sparse gate/up | Issue the weight-first chain for `j`, commit it and wait on that same trip's chain before TMEM readback. The seed puts descriptor/issue and handshake bookkeeping around the chain. Readback overlaps loop-index and address updates before the register result is consumed. | Shared operand descriptors, current TMEM partial, running sum and route/address state. |
| MMA / completion — sparse down | Issue the weight-first chain for each activation term of `j` in residual order. After each commit, wait for that term issued in this trip. The first and second waits protect transfer of the partial to the next term's TMEM slot. Complete that transfer before the dependent term issues. Final-chain flight covers predicate preparation before the blocking retry. | Shared weight and term descriptors, current TMEM partial and its transient transfer fragment, running sum and route/address state. Earlier partials cease to be live after their transfer. |
| MMA / completion — standard | Load and unpack current E4M3 operands to FP16 for the register MMA. Gate/up consumes its activation term. Down reuses the weight across its residual terms and accumulates the terms into one current-block partial. The freed shared slots receive `j+2` refill copies during the MMA and promotion of `j`. Gate/up starts that refill with weight copies during the MMA and commits the remaining groups around promotion. Down issues the refill groups during the later MMA work. Promotion consumes the synchronous MMA output through register dependencies. | Current packed fragments through last unpack, FP16 MMA fragments, current FP32 partial, running sum, and refill address/predicate state. Younger operand tiles stay in shared memory. |
| Promotion | Sparse waits for the current block's final TMEM load before using its FP32 fragment. Scale/address work can proceed around readback. Standard folds the register partial by fragment while later copies progress. Apply the matching current-block scales and fold into the FP32 running sum. End each packed fragment's lifetime at its last unpack and each partial fragment's lifetime at its fold. | Current scales and scale temporaries, one block's FP32 partial fragments and running sum, plus next-address or copy bookkeeping. |
| Drain / writeback | Sparse finishes the last block's same-trip completion and readback. Standard drains all remaining copy groups after the final consumer trip. Gate/up stores the completed tile. Down loads the route weight and applies it before scattering the completed contribution. | Completed FP32 sum, destination addressing and validity, and down's route weight. Operand and partial fragments are retired. |

#### M2-gate — seed schedule and register-lifetime conformance

- [ ] **Correctness and performance** [VERIFY: correctness] — Use the full-card correctness and integrity PASS for the same executable tree. Record its card device geomean against `T_b` and carry forward its full-coverage official B200 result. Use the permitted same-tree gate reading.
- [ ] **Mechanism-verification line** — Record `PROBE PASS` on seed 106686 when both projections match the issue, tile-relative waits and coexistence rows in both regimes and the live-word caps in the Worked Example. Reproduce the matched specializations and attach compiler evidence to the verdict. An earlier wait that drains the standard younger block or an extra live operand or partial that exceeds the cap falsifies the contract.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — On the matched standard seed control, both projections must meet the Worked Example's `tensor_pct` floors [ESTIMATE, relaxed from the GB300 seed NCU reading] with zero local load/store sectors [MEASURED, same profile]. The floors catch loss of overlap and allow ordinary counter drift. In sparse seed diagnostics, check zero local sectors and use the probe for same-block completion. Use an explicit card NCU profile when the automatic collector is disabled. Use barrier stalls only to attribute a miss.

## 4. Known dead ends

| Evidence | Ruling |
|---|---|
| [MEASURED, iteration-zero trajectory] `EXHAUSTED` with a missing decision graph and no timing or correctness rows | Establish M0 and run its gate. The record supplies no kernel verdict. |
| [MEASURED, official B200] Submission 107613 scored 0.931619 at full coverage against 106686 at 0.932883. | The measured long-sequence scheduling change lost the comparison. This phase tests the separate sparse pipeline lever. |

## 5. Global correctness / performance gate

- The immutable SOL-ExecBench judge in `eval/leaderboard.py` owns output tolerances and sanity and integrity checks. Pass every workload, including fresh-input and runtime checks configured by the card. Record workload UUIDs and the mismatched contract when any workload fails. See the Worked Example for the frozen numeric defaults.
- Record comparable full-group CUPTI device geomean as `device_median_ms`, its window basis and the ratio to `T_b`. The configured device threshold is in §0. Rank and promote by full-coverage official B200 SOL and report progress toward the official leader independently.
- Resource health is determined from compiled metadata and the observed launch, including CTA and SM shared storage, registers, warps, threads, clusters, TMEM, spills and total HBM. Use GB300 observations for diagnosis and enforce the B200 resource bounds for both arms.

## 6. Rules

- Deliver decisions in phase order. Use a separate gate row with its own whole-machine evidence or a permitted same-tree reading. Before first green, use compile and local contract probes for build steps and record them as NEUTRAL. Smoke each newly mounted launch-sensitive mechanism separately. After green, log one measurement per tree and retain correctness and the performance watermark within the harness noise policy. Join bundled decision IDs with `+` and record shared budgets and knobs for attribution.
- If the same bundle FAILs whole-machine twice in a row, unbundle it. If this requires a temporary conservative form, log `[PLACEHOLDER: …]`, restore the intended forms one at a time after green and log `[RESTORED: …]` for each. Clear the ledger before closing the gate.
- Use `[MEASURED, source]` for observations and `[ESTIMATE, basis]` for derived expectations. The gate rules one line at a time. `PASS` records the measured value and job. `N/A` removes a structurally inapplicable line. `DEFERRED` requires a comparable reference meeting the line, measured insensitivity to the current phase's levers and a named later gate whose lever can falsify the claim. `INFEASIBLE` requires a metric-by-metric reference comparison and goes through the meta diagnosis reachability check. The final gate settles all deferred lines. A mechanism miss requires attribution before closure even when performance passes.
- Read the staged seed `kernel.py`, its provenance in `prior/`, the frozen card and licensed public references. Preserve the existing seed provenance. Keep implementation bodies out of the milestone and keep hardware-interface examples in the certified KB. Treat oracle-only paths as forbidden student inputs. Reject copied online code, frozen judge modifications, workload lookup and benchmark-specific output shortcuts under the card and harness guard.
- Freeze the M0 signature and topology once established. Evaluate planned stage tuning within that topology. For an explicitly priced coupled supply/consumer granularity difference, use the joint verdict path in POLICY §3.

### Tightness rules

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

- **Card geometry** [ESTIMATE, fixed literals from `eval/leaderboard/problem.json`] — `E=256`, `L=32`, `H=7168`, `I=2048`, `Q=128`, `G=8`, `P=2`, `J=4`, `K_r=8` and routing epsilon `1e-20`. All 19 entries, `wl0` through `wl18` in card order, have `T = 7, 1, 32, 80, 901, 16, 15, 14, 14107, 11948, 62, 59, 58, 57, 56, 55, 54, 53, 52`. Use at least `wl0`, `wl4` and `wl8` for smoke across the three dispatch regimes. Judge the entire group at the gate. The card defaults are absolute and relative tolerance `1e-2` and required matched ratio `0.99` [ESTIMATE, frozen `eval/leaderboard.py` constants].
- **Anchor** [MEASURED, frozen B200 board baselines] — `T_b` device geomean is `4.842529581887931 ms`. The geometric mean of the workload `T_SOL` readings rounds to `0.1102790173 ms`, matching `task.toml`. [ESTIMATE, quotient of the two geomeans] The implied `T_b/T_SOL` speedup is `43.9116×`.
- **Seed settings** [MEASURED, source at SHA-256 `74989d7b871da2f56140eefa81153d42f9c1f3ee01f9316dfca995ebcc244231`] — Sparse `T≤80` uses the weight-first projection order, row tile `16` and starting stage count `1` for both projections. Standard `T>80` uses the activation-first order, row tile `32` and starting stage count `3`. Both use output and reduction tiles of `128` and `4` warps, with `1` warp for planning. SwiGLU stores `3` E4M3FN terms per block and uses `4` rows per direct CTA. For `T≥2048` it uses `8` rows per persistent CTA and `8 × effective_sms` CTAs. Packed capacity is `8T` rows, tile capacity is `ceil(8T/M)+32` and the clear/write tile is `2048` elements.
- **SM100a seed precision and storage** [MEASURED, local aligned cross-compile of the matched seed] — Sparse gate/up and down lower to dense E4M3 operands on `tcgen05.mma.cta_group::1.kind::f8f6f4`, with FP32 partials. Standard gate/up and down convert E4M3 storage operands to FP16 at the dot and lower to `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`. Respect those instruction-specific paths in the resource model. Dynamic shared bytes and TMEM columns per CTA are `(18440, 32)` and `(22536, 64)` for sparse gate/up and down, then `(41224, 0)` and `(57608, 0)` for standard gate/up and down. Sparse same-block completion waits protect TMEM readback. Standard steady copy waits leave `4` and `6` younger groups, respectively, with a full drain at exit.
- **Seed prefill and wait readings for D2.1** [MEASURED, matched SM100a compiler captures at `wl0`, `wl4` and `wl9`] — Sparse has `0` prefetched blocks and completes `1` gate/up chain or `3` dependent down chains per trip. Standard prefills `2` blocks, starting with `j=0` and `j=1`. Steady-state refill starts in trip `j-2` for the block consumed in trip `j`. The steady copy wait leaves exactly one younger block's groups in the seed and the exit wait permits zero outstanding groups. The immediate readings above describe the seed's compiled schedule.
- **Seed segmented register bill for D2.1** [MEASURED, instruction-level live ranges from the hash-matched SM100a cubins at `wl0`, `wl4` and `wl9`] — Units are live 32-bit general-register words per thread. In the body, exclude the traced FP32 running sum and the current MMA/readback partials from the non-accumulator count. Count addresses, register-held predicates, operand packing/unpacking and scales in the budget. Entry and exit use the more conservative total live-word upper bound. Counts across rows are maxima of disjoint segments.

| Segment | Sparse gate/up | Sparse down | Standard gate/up | Standard down |
|---|---:|---:|---:|---:|
| Entry / prologue, total upper bound | 89 | 81 | 82 | 115 |
| Supply / initial consumer wait | 110 | 99 | 95 | 118 |
| MMA / completion | 73 | 77 | 102 | 188 |
| Promotion | 107 | 110 | 81 | 78 |
| Drain / writeback, total upper bound | 63 | 63 | 50 | 64 |
| Non-accumulator cap, whole projection [ESTIMATE, rounded up from the live-range bill] | 112 | 112 | 104 | 192 |

- **Seed projection profile for D2.1** [MEASURED, local GB300 NCU on seed 106686, profiler process 2843542] — At `wl4`, gate/up and down read `65.32%` and `75.74%` `tensor_pct`. The sparse `wl3` and long-sequence `wl8` launches and both `wl4` launches report zero local load/store sectors. [ESTIMATE, `0.90×` the observed `wl4` readings rounded down] The standard seed floors are `58.7%` and `68.1%`, respectively. GB300 measurements diagnose conformance on the seed.
- **M0 representative** [MEASURED, job 1795822394, GB300 `wl0`] — The ordered seven launch roles have grids `25`, `7`, `32`, `1152`, `14×16`, `2016`, `25`. Planning uses `32` threads and each other launch uses `128`. Gate/up `stall_long_sb` spans `9.69–9.84` and down spans `7.82–8.23` in the sampled calls. Both projections have zero local-memory load/store sectors. The cited gate/up readings are `1.59%` tensor activity and `30.23%` DRAM utilization. [ESTIMATE, `1.25×` observed upper readings, rounded up] The local `stall_long_sb` ceilings are `12.30` and `10.29`. This band catches a large indirect-feed regression and allows run-to-run counter drift.
- **M1 isolation and compiler price** [ESTIMATE, proposed A/B] — Candidate changes the sparse gate/up loop from `1` to `3` stages on top of 106686. Leave the sparse down projection at `1` and the standard projections at `3`. [MEASURED, local Triton 3.6.0 SM100a cross-compile, `wl0`-like sizes] With pointer alignment annotations corresponding to the seed launch footprint, `1` uses `18440` dynamic shared bytes, has no asynchronous copy wait, and uses `128` registers/thread. `3` uses `55448` dynamic shared bytes, queues FP8 weight and activation copies, and emits `cp.async.wait_group 4` in steady state and `cp.async.wait_group 0` at drain, using `96` registers/thread. Both emitted cubins use `32` TMEM columns, report `1024` static shared bytes and zero stack bytes. The separate unannotated build reproduces the diagnostic `18584` dynamic shared bytes at `3` and `cp.async.wait_group 2`. Its wait covers scales while FP8 operand staging remains synchronous. The official B200 result and runtime specialization of the candidate remain to be measured.
- **B200 capacity** [ESTIMATE, specification in `prior/HARDWARE.md` and dense FP8 peak supplied in the diagnosis] — Use `148` scheduling SMs locally, `48 KiB` default/static shared per CTA, `227 KiB` opt-in shared per CTA, `228 KiB` shared per SM, `65536` registers per SM and `255` per thread. Limits are `64` resident warps, `2048` resident threads, `32` resident CTAs, `1024` threads per CTA, `8` CTAs per portable cluster, and `512` TMEM columns (`256 KiB`) per SM. Keep total HBM within `180000000000` bytes including inputs, outputs, harness, allocator headroom and native scratch. The largest seed's explicit scratch is about `2.96 GB` [ESTIMATE, sum over seed buffers at the longest `T`]. The nominal `5 PFLOP/s` dense FP8 peak bounds applicable paths only. Sparse gate/up and down use FP8 input arithmetic. Standard uses FP16 MMA. INT4 and NVFP4 rates are inapplicable.
- **M1 resource envelope** [ESTIMATE, B200 limits applied to the compiler readings] — For aligned sparse gate/up use at most `56 KiB` total shared per CTA with opt-in where required, at most `128` registers/thread and `32` TMEM columns per CTA. With `128` threads, register capacity bounds the aligned seed to at most `4` resident CTAs and shared capacity bounds the aligned candidate to at most `4`, before resource rounding and other limits. Account for up to `128` concurrent TMEM columns from those CTAs and check the stricter effective bound with launch metadata. Verify the precise resource and wait footprint of each launched specialization before timing. The probe identifies loss of full-block operand lookahead or excess residency cost independently of the official score.
