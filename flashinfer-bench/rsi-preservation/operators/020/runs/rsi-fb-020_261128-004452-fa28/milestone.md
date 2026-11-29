# rsi-fb-020 milestone

## 0. Problem statement and target

- Compute the local expert contribution of grouped, block-scaled FP8 MoE with DeepSeek routing. The frozen card in `eval/leaderboard/problem.json` specifies the destination-passing `run` interface, workload group and equivalent eager reference. The card's SOL-ExecBench judge controls numerical equivalence and integrity.
- [MEASURED, `arch_baseline.json` and the frozen board card] The reference is the official B200 scoring baseline `T_b`. The run uses the configured `cupti_kernel_span` device window over the complete call and the geometric mean across the card group. The configured target is the board `T_SOL` geomean. See the Worked Example for the reference and ratio.
- [MEASURED, official B200 campaign] The staged `kernel.py` matches full-coverage submission **106686**, SOL **0.932883**. Leader **104767** sets the official objective at **1.000000**. Latest completed trial **107613** scored **0.931619** with full coverage after making both long-sequence projections persistent. Use the seed for a down-projection stage-depth comparison on its direct projection grid.
- Grade on B200 SM100 and use GB300 SM103 for local correctness, compatibility and diagnosis. Apply the B200-normalized ceiling of unity per verified operand type and instruction path, and the concurrent resource ceilings in the Worked Example. For capped grids, clamp `FK_TARGET_SMS` to the actual device count and use the queried count when the override is absent.

target_ms: 0.1102790173
target_window: device

## 1. Problem contract (Math Spec)

Let `T` be token count, `E` global experts, `L` local experts, `H` hidden width, `I` expert intermediate width and `Q` the scale-block width. Let `G` be the number of routing groups, `P` the number of scores summed per group, `J` the number of retained groups and `K_r` the number of selected experts.

| Input or output | Storage axes | Type |
|---|---|---|
| Routing logits and bias | `[T,E]` and `[E]` | FP32 and BF16 |
| Hidden states and scales | `[T,H]` and `[H/Q,T]` | E4M3FN and FP32 |
| Gate/up weights and scales | `[L,2I,H]` and `[L,2I/Q,H/Q]` | E4M3FN and FP32 |
| Down weights and scales | `[L,H,I]` and `[L,H/Q,I/Q]` | E4M3FN and FP32 |
| Local expert offset and routing factor | Scalars | INT32 and FP32 |
| Output | `[T,H]` | Caller-owned BF16 |

- **Routing** — Form unbiased sigmoid scores and add bias for selection. Rank contiguous groups by the sum of their highest `P` biased scores. Select the highest `K_r` biased expert scores within the retained `J` groups. Normalize the selected unbiased scores by their sum plus the card epsilon, then multiply by the routing factor. Include remote selections in the denominator and accumulate contributions only from the local expert interval. The card governs selection boundaries.
- **Expert output** — Dequantize the input and weights using their block scales. The first projection produces halves `x1` and `x2` in that order. The down projection consumes `x1 × x2 × sigmoid(x2)`. Sum the routing-weighted local contributions for each token and store the final BF16 result. A token with no local assignments has zero local output.

## 2. Decision DAG + phase order

| Phase | Goal and dependency | Closing gate |
|---|---|---|
| M0 | D0.1 adopts the runnable seed so its ABI and topology are verified together on one lineage. D0.2 ⇐ D0.1 completes the down-projection staging evidence. | `M0-gate` |
| M1 | D1.1 ⇐ D0.1, after `M0-gate`. Isolate the long-sequence down-projection pipeline-depth lever. | `M1-gate` |

- [MEASURED, B200 `arch_baseline.json`] The board reference anchors both device-time reports. Its per-kernel NCU record is empty. For launch and mechanism checks use the identified seed as the architecture control, with the current GB300 preflight and the archived hash-matched SM100a compiler readings in the Worked Example. The official full-card score of the seed anchors the candidate promotion comparison.

## 3. Decision details

### M0 — seed adoption and architecture verification

#### D0.1 Adopt the hash-matched seed [VERIFY: correctness]

- **Action** — Establish the staged seed as the first runnable lineage with the dispatch, intermediate ABI and resource topology recorded below.
- **Purpose** — Restore the missing entry point and verify the full launch chain before changing a tuning lever.
- **Trigger condition** — The run stopped at iteration zero with `EXHAUSTED` and an empty decision ledger. The staged source matches official submission 106686 [MEASURED, source SHA-256 and full-card campaign result].
- **Cost** — The seed uses global scratch for routed rows, projection intermediates and FP32 output accumulation. Operand staging, accumulators and reduction scratch consume CTA-local resources. Check the largest workload and account for concurrent CTA residency under the B200 ceilings.
- **Depends on** — None.

**Data flow and intermediate consumption ledger** [MEASURED, staged seed and matched SM100a compiler record]

| Producer → consumer | Storage, ownership and ordering | Consumption and falsification | Consumer-local shared access atoms (write → read) |
|---|---|---|---|
| Clear → route and down | The wrapper allocates global counts and token-major FP32 output scratch. Clear initializes both before route appends expert rows and down accumulates output. | Probe reset and zero-local-route output under the card. | — |
| Route → plan → both projections and SwiGLU | Route uses per-expert slices of token IDs and FP32 route weights. Plan publishes live row and tile counts, expert prefix offsets and the tile-to-expert map. Both projections use the same packed row order. Stream ordering publishes these stores to later launches. | Probe that live tiles cover routed rows, masks exclude padding and the same row maps to the same expert in both projections. Packed row capacity is bounded by `K_r × T`. Tile capacity allows a partial tile per local expert. | — |
| Gate/up → SwiGLU → down | Gate/up stores its FP32 tile with logical row-by-channel orientation in wrapper-owned global scratch. SwiGLU writes E4M3FN residual terms in channel-block order within each packed row and FP32 scales in block-major order. Down reads the terms for its activation operand after the pointwise launch. | The first accumulator's logical orientation is row-by-channel in both dispatch families after output reorientation. Down requires scaled activation blocks in its own launch. Preserve the global hand-off and consumer-local staging [SOURCE: smem]. A mismatched block, scale, row ownership or operand feed falsifies the ABI or staging contract. | [MEASURED, job 1795827734, seed SM100a SASS] **Sparse** — vector shared stores `STS.128` → direct shared-descriptor reads by `UTCQMMA`. **Standard direct** — async global-to-shared writes `LDGSTS.E.BYPASS.128` → matrix loads `LDSM.16.M88.4` into registers. **Standard long-sequence** — async global-to-shared writes `LDGSTS.E.BYPASS.128` → matrix loads `LDSM.16.M88.4` into registers. |
| Down → finish | Down applies the FP32 route weight and atomically adds by token into the cleared global FP32 scratch. Finish reads it after down completes and casts once into the caller's BF16 buffer. | Probe repeated routes and verify the destination overwrite and input integrity with the frozen judge. | — |

**Resource topology and execution** [MEASURED, staged seed, current preflight job 1795826702 and archived matched SM100a compiler record]

- Keep separate clear, route, plan, gate/up, SwiGLU, down and finish launches in stream order. A projection CTA owns one expert row tile and output-column tile and holds its FP32 sum across reduction blocks. Both projection grids are capacity-bounded with a live tile guard. SwiGLU uses a persistent grid in the existing long-sequence regime. The Worked Example supplies starting depths, tiles and warp counts.
- [SYNC: none] The same CTA issues and consumes its projection operand stream. Compiler-managed completion protects CTA-local MMA work and stream ordering publishes cross-launch intermediates. [PHASE: none] There are no independently scheduled same-role consumer warpgroups.
- [GATHER: serial] Both projections resolve tile and expert metadata before forming dependent addresses. Gate/up retains the routed token IDs and reuses them across reduction blocks. Down consumes packed activation rows and resolves route IDs and weights for the final scatter. Independent warps and CTAs can cover the address latency.
- **Shared buffer inventory** — Stage the paired weight and activation tiles together for the projection consumer. Sparse projection operands use vector shared stores and MMA shared descriptors. Standard projection operands use asynchronous copy into shared and matrix loads, with scalar or vector shared reads for scale slots. The down activation buffer serves the ledger's staging ruling. The weight buffer feeds the same consumer MMA and down reuses the same tile across residual terms. Count compiler-managed completion or reduction scratch in the CTA that owns it.

| Segment | Issue and wait relation | Live set |
|---|---|---|
| Entry and prefill | Resolve routing metadata and form the current tile's addresses. Standard preissues whole reduction blocks before its first wait. Sparse supplies the current block within its consumer trip. | Route indices, validity, operand bases and copy state. Younger standard operands reside in shared slots. |
| Supply and MMA | Standard waits for the block consumed in the current trip, issued in the prologue or an earlier trip. Younger copies can progress during the current FP16 MMA and scale promotion. Sparse issues the current FP8 chain and waits on that trip's completion before TMEM readback or transfer to the next down term. | Current operand fragments and scales, route/address state, FP32 running sum and current partial. Sparse keeps the current TMEM partial and its transient transfer fragment. Standard releases packed operands at their last unpack. |
| Promotion and drain | Fold the current partial with its matching scales and end its lifetime. Standard drains outstanding copies on exit. Sparse completes the last chain before writeback. | Retain the running sum plus scale/address temporaries until promotion, then the completed sum and destination metadata. Use the seed's segmented reference caps and the B200 occupancy accounting in the Worked Example. |

#### D0.2 Verify down-projection activation staging [VERIFY: sass-derived]

- **Action** — Record a compiled-footprint probe for the write and read instruction families of the down-projection activation buffer in every seed dispatch.
- **Purpose** — Verify D0.1’s shared-memory consumption contract before freezing the seed topology.
- **Trigger condition** — D0.1 has landed and M0 is still open. Submission 106686 [MEASURED, official B200 SOL 0.932883, 19/19 workloads] supplies the hash-matched control measured in the ledger.
- **Cost** — Cross-compile and disassemble the runtime-aligned down specializations for SM100a. Trace both sides to the residual-term staging buffer. An absent or different family on either side, or a match on instructions that serve another buffer, falsifies the contract.
- **Depends on** — ⇐ D0.1.

#### M0-gate — smoke, correctness and mechanism checklist

- [ ] **Entry prerequisite** — Obtain a passing whole-machine smoke probe for the hash-matched seed. Every launch role must lower and complete at real card shapes across the dispatch regimes in the Worked Example. Record the probe job before submitting this gate.
- [ ] **Correctness and data-flow continuity** [VERIFY: correctness] — Submit the gate on its own row. Pass the frozen judge and integrity checks across the full group. Verify that output follows input changes through the full launch chain. Record the same-tree device-window geomean against the board reference for context.
- [ ] **Architecture** [VERIFY: ncu-direct] — Match the ordered representative launch roles, CTA sizes and grids in the Worked Example [MEASURED, job 1795826702]. Verify dispatch and intermediate ABI across the regimes with the smoke/probe evidence and cross-check the SM100 compiled precision paths and B200 resource accounting.
- [ ] **Down activation staging** — Record a D0.2 `PROBE PASS` before closing M0. Attach the seed hash, SM100a target and the write/read pair attributed to the activation buffer for each dispatch. Each pair must match the D0.1 ledger.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — On the matched sparse input, the projections' `stall_long_sb` stay within the seed bounds and their local load/store sectors stay zero. On the standard seed control, both projections retain the `tensor_pct` floors in the Worked Example. [ESTIMATE, derived from the matched seed NCU readings] These bands catch a large gather or overlap regression and allow ordinary diagnostic counter variation. Use the card NCU path when automatic collection is disabled.

### M1 — long-sequence down-projection pipeline depth

#### D1.1 Compare down-projection stage depths

- **Action** — Compare the seed loop depth and the shallower candidate from the Worked Example only in the existing long-sequence down projection. Hold the direct projection grids, tile, operand orientation, reduction-block granularity, precision, ABI and other dispatches at the seed settings.
- **Purpose** — Test whether fewer simultaneously staged operands reduce residency pressure enough to repay lost copy lookahead on B200. Each stage supplies a complete reduction block with the weight, activation terms and scales for the consumer's same-block work.
- **Trigger condition** — M0 has passed. Trial 107613 [MEASURED, official B200 SOL 0.931619 at full coverage] tested persistent projection scheduling and its SM100a build reported a two-CTA register bound for down. Submission 106686 [MEASURED, official B200 SOL 0.932883 at full coverage] supplies the direct-grid control. Measure the direct-grid residency independently.
- **Cost** — Shorter lookahead can expose operand latency. Cross-compile both runtime-aligned SM100a specializations and record shared memory, registers including allocation rounding, warps, threads, TMEM and spill/stack evidence. Use the strictest B200 residency limit for each arm. A verified smaller ring with no residency improvement falsifies the occupancy hypothesis. An unchanged compiled depth falsifies the mechanism. Use local correctness and diagnostic NCU to check any loss of overlap or spill.
- **Depends on** — ⇐ D0.1.
- **Expressibility** — [EXPR: A=triton.language.range(arg1, arg2=None, step=None, num_stages=None, loop_unroll_factor=None, disallow_acc_multi_buffer=False, flatten=False, warp_specialize=False, disable_licm=False); B=cp.async.wait_group 6; C=-] [MEASURED, installed Triton API signature and archived hash-matched SM100a control compilation, respectively] A's launch reading must print the API symbol and the actual specialization value for both arms. B describes the control footprint. Obtain the candidate footprint from a recorded `PROBE PASS` or a certified SM100 Triton KB mechanism. Record an absent footprint or compiler error if applicable. A and B each require a measured job reading before a toolchain-limit ruling.

#### M1-gate — correctness, effective stage depth and official payoff

- [ ] **Correctness and integrity** [VERIFY: correctness] — Both arms pass the frozen card across the full group. Exercise both long-sequence dispatch cases and confirm that the other specializations retain the seed depth. Check the SM100 path and B200 limits before timing.
- [ ] **Mechanism-verification line** — Record `PROBE PASS` for the down-projection stage-depth axis. Compare the compiled effective staged block count, prefill and steady-state wait relation against the seed control in the Worked Example. The candidate must show a shorter effective operand pipeline, with unchanged complete-block consumption and a final drain. Attach the compiled evidence and the B200 residency and spill report for both arms. A changed source setting with the same effective stage depth misses the line.
- [ ] **Performance** — Record the candidate device-window geomean against `T_b` for the RSI ledger [MEASURED, board anchor in the Worked Example]. Send the isolated correct candidate for official evaluation. Promote it only with full official B200 coverage and a score above the seed's [MEASURED, submission 106686]. Link the exact submission result before closing the official comparison. Retain 106686 as the verified artifact while the result is pending or if the candidate loses.

**Advisory NCU analysis** — Compare down-projection tensor activity, long-scoreboard stalls, active warps and local-memory sectors on matched long-sequence GB300 inputs. Diagnose whether the SM100a resource change can help B200 and whether shorter copy overlap introduces stalls. Use the official B200 result for candidate ranking.

## 4. Known dead ends

| Evidence | Decision implication |
|---|---|
| [MEASURED, official B200 campaign] The two-projection persistent-grid trial 107613 scored 0.931619 with full coverage, below the seed's 0.932883. | D1.1 isolates long-sequence down depth on the seed projection grids. |
| [MEASURED, archived student iteration 2] Increasing sparse gate/up depth failed the frozen matched-ratio check. The case and reading are in the Worked Example. | D1.1 applies to the standard long-sequence down specialization. |

## 5. Global correctness / performance gate

- Apply the frozen destination-passing judge and integrity checks to every card workload using its declared tolerance. Preserve the card inputs, outputs and timing boundary. Full official B200 SOL governs promotion. Record local time in the specified device window as diagnostic evidence with the board reference and observed window basis.
- For launch or footprint drift, first check specialization and ABI. For excess `stall_long_sb`, check the tile and token address chain. For a `tensor_pct` miss, check which block each copy wait targets and the remaining younger copy overlap. For spill or a residency loss, check the segmented live set and allocation-rounded SM100 footprint. Account for CTA and SM limits simultaneously and keep total runtime HBM in budget.
- Use the measured reference and control readings at each gate. A mechanism miss requires attribution before closure even when performance passes.

## 6. Rules

- Delivery granularity is free within DAG dependencies. Sub-steps have no independent acceptance line. Submit each gate as a separate acceptance row. After green, a notes-only gate may reuse a same-tree KEEP reading. A kept delivery marked `[CLOSES: M<k>-gate]` files a separate gate row with that same reading.
- Record one reading per commit with its source. Before first green, build sub-steps are NEUTRAL and receive a compile and local-contract probe. After green, preserve the performance watermark beyond measurement noise. Bundle records join decision IDs with `+` and identify the budgets they share. Measure, judge and revert at the recorded bundle granularity.
- Mount a newly introduced high-risk launch mechanism individually with its own smoke. If the same build bundle fails twice in succession, unbundle it. Any temporary conservative substitute must carry `[PLACEHOLDER: D<x>.<y> → <real form>]`, and the restoration must carry `[RESTORED: D<x>.<y>]` before gate acceptance.
- Use [MEASURED] for observed facts with their job or record and [ESTIMATE] for derived budgets and hypotheses with their basis. **PASS** takes one dated or job-linked evidence line. **N/A** removes a structurally inapplicable line discovered at runtime. **DEFERRED** needs a comparable reference that meets the line, measured insensitivity to the current levers with an explanation, and a named receiving gate that can falsify the explanation. The last gate rules every deferred line. **INFEASIBLE** needs a metric-by-metric reference comparison and the meta reachability ruling. A reference that meets the line in the same envelope rules out that exit.
- Read the staged `kernel.py`, its `prior/` provenance and campaign data, the frozen `eval/` card and licensed public references. Oracle-only source paths are forbidden student inputs. Keep implementation bodies out of the milestone and hardware-interface examples in the certified KB. Reject copied online code, unlicensed reuse, harness edits, workload lookup and benchmark-specific output shortcuts under the harness guard.
- Freeze the M0 signature and resource topology at its gate. Tune depth within the recorded supply and consumer granularity. A measured stage/consumer granularity mismatch calls for the joint verdict in POLICY §3.

### Tightness rules

- Early performance health lines may be relaxed when they specify what failure they catch and what variation they allow. Tighten at the phase that owns the lever. A miss beyond the relaxed band uses the three-condition DEFERRED analysis or the INFEASIBLE ruling.
- Declared companion-group intermediate commits may regress within their ledger declaration. Settle their performance at the closing gate. Refine an independent regression within the step when the gain can be estimated as positive. When the magnitude is unknown, use the A/B outcome.
- Correctness and structural completion remain binary at every gate and are ineligible for relaxation or deferral.

## Worked Example

- **Card geometry and judge** [ESTIMATE, fixed card literals in `eval/leaderboard/problem.json` and `eval/leaderboard.py`] — `E=256`, `L=32`, `H=7168`, `I=2048`, `Q=128`, `G=8`, `P=2`, `J=4`, `K_r=8` and routing epsilon `1e-20`. In card order the `19` sequence lengths are `7, 1, 32, 80, 901, 16, 15, 14, 14107, 11948, 62, 59, 58, 57, 56, 55, 54, 53, 52`. Smoke at `wl0`, `wl4` and `wl8` covers the three dispatches. The long-sequence cases are `wl8` and `wl9`. SOL judge defaults are `atol=rtol=1e-2` and matched ratio at least `0.99`, with the card and its integrity checks authoritative.
- **Timing anchor** [MEASURED, `arch_baseline.json`, frozen board card and run config] — The B200 `T_b` device geomean is `4.842529581887931 ms` across the full group. The `T_SOL` geomean rounds to `0.1102790173 ms`. [ESTIMATE, quotient of the geomeans] This target implies `43.9116×` versus `T_b` in the same window.
- **Seed settings** [MEASURED, staged source SHA-256 `74989d7b871da2f56140eefa81153d42f9c1f3ee01f9316dfca995ebcc244231`] — Sparse `T≤80` is weight-first with row tile `16` and stage depth `1`. Standard `T>80` is activation-first with row tile `32` and stage depth `3`. Both projections use output and reduction tiles of `128` and `4` warps. Planning uses `1` warp. Packed capacity is `8T` rows and tile capacity is `ceil(8T/M)+32` for projection row tile `M`. SwiGLU stores `3` E4M3FN terms per block and uses `4` rows per direct CTA. At `T≥2048` it uses `8` rows per persistent CTA and `8 × effective_sms` CTAs. The projection grids remain direct.
- **Seed compiled precision and resources** [MEASURED, archived aligned SM100a compilation of the identical source] — Sparse gate/up and down use dense E4M3 operands on the `tcgen05.mma.cta_group::1.kind::f8f6f4` path with FP32 partials. Standard gate/up and down unpack E4M3 to FP16 and use `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`. Both paths accumulate in FP32. These precision paths use neither INT4 nor NVFP4. Dynamic shared bytes and TMEM columns per CTA are `(18440,32)` and `(22536,64)` for sparse gate/up and down, then `(41224,0)` and `(57608,0)` for standard gate/up and down. Sparse primes no later block and waits for same-trip completion. Standard prefills two blocks, starts the steady refill for block `j` in trip `j−2` and preserves one younger block at the consumer wait. The seed's standard down steady wait permits `6` younger copy groups and the drain permits `0`. Report these instruction-level readings as evidence for the probe.
- **Down activation staging evidence** [MEASURED, job 1795827734, disassembly of the hash-matched seed’s SM100a cubins] — `wl0` supplies the sparse dispatch. `wl4` and `wl9` supply the standard direct and standard long-sequence dispatches respectively. The down cubin SHA-256 starts with `98f5c23ef642` for `wl0` and `0da07b4a28c6` for both standard workloads.
- **Seed segmented live set** [MEASURED, archived aligned SM100a schedule and live-range capture] — Non-accumulator live register-word peaks per thread for sparse gate/up, sparse down, standard gate/up and standard down are `110, 110, 102, 188` in the loop. Entry upper bounds for all live words are `89, 81, 82, 115` and drain/writeback upper bounds are `63, 63, 50, 64` in the same order. [ESTIMATE, rounded loop budgets] Use `112, 112, 104, 192` as seed reference caps excluding the running FP32 sum and current MMA/readback partials. Use the allocated SM100 register footprint separately for residency.
- **M0 mechanism controls** [MEASURED, current job 1795826702, GB300 `wl0`] — Ordered launch grids are `25, 7, 32, 1152, 14×16, 2016, 25`. Planning uses `32` threads and the other launches use `128`. Maximum sampled `stall_long_sb` is `9.87` for gate/up and `8.30` for down. Both show zero local load/store sectors. [ESTIMATE, multiply maxima by `1.25` and round up] The sparse ceilings are `12.34` and `10.38`. [MEASURED, archived matched seed GB300 NCU process 2843542 at `wl4`] Standard gate/up and down `tensor_pct` are `65.32%` and `75.74%`. [ESTIMATE, multiply by `0.90` and round down] The standard floors are `58.7%` and `68.1%`.
- **M1 A/B** [ESTIMATE, isolated candidate] — Compare `3` stages in 106686 with `2` stages only for down at `T≥2048`. A standard down stage carries a weight tile, the packed activation terms and matching scales. At seed geometry the logical payload is `128×128 + 3×32×128 + (32+1)×4 = 28804` bytes. One fewer such slot can reduce the shared footprint, subject to compiler storage reuse, padding and metadata. Verify the physical ring and effective lookahead for both arms. [MEASURED, archived student iteration 2] The previous sparse gate/up increase from `1` to `3` stages at `wl0`, `T=7`, matched `97.0045%` against the `99%` requirement.
- **B200 bounds** [ESTIMATE, capacity model from `prior/HARDWARE.md`] — Cap local scheduling at `148` SMs through the runtime override. Shared limits are `48 KiB` static/default per CTA, `227 KiB` with opt-in and `228 KiB` per SM including dynamic storage, padding and concurrent buffers. Register limits are `65536` words per SM and `255` per thread. Also enforce `64` resident warps, `2048` resident threads, `32` resident CTAs, `1024` threads per CTA, `8` CTAs per portable cluster and `512` TMEM columns (`256 KiB`) per SM with allocation granularity. Total HBM ceiling is `180000000000` bytes including harness and runtime headroom. The largest seed scratch is about `2.96 GB` [ESTIMATE, sum of wrapper buffers at the largest `T`]. The stage candidate uses the same global allocations. [ESTIMATE, concurrent budget for the `128`-thread down CTA] Three resident CTAs would each need at most `77824` rounded shared bytes and `21845` rounded register words under the SM totals. Use the actual allocation granularity and stricter effective limit, and report the limiting resource for both arms.
