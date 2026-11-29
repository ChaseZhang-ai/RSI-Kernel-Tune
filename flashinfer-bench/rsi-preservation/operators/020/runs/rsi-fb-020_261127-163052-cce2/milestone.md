# rsi-fb-020 milestone

## 0. Problem statement and target

target_ms: 0.110279
target_window: device

- **Operator** — DeepSeek grouped routing and FP8 block-scaled local expert MoE, with a BF16 destination-passing output. Fixed workload scope and dimensions are in Worked Example.
- **Reference and clock** — The sole timing reference is the frozen B200 SOL-ExecBench board baseline in `arch_baseline.json`, with per-workload board readings in `eval/leaderboard/problem.json`. Its group device time is **4.842530 ms** [MEASURED, frozen board]. The target above is the geometric mean of the matching board `T_SOL` readings, **0.110279 ms** [MEASURED, frozen board, geometric mean], or **2.27730% of the reference time** [ESTIMATE, ratio of those group readings]. Use the card's `cupti_kernel_span` device window and full workload group. The official objective is to match the public B200 leader's SOL of **1.000000** [MEASURED, campaign record]. Official SOL and the local device-time target are recorded separately.
- **Equivalence and tools** — The executable correctness golden is the card's eager definition, using the full frozen suite and the original judge and integrity checks in `gpu_entry.sh` and `eval/bench.py`. The optional NCU entry is `eval/ncu_run.py`. This run has an empty reference NCU signature, and the loop config disables NCU collection.
- **Evidence for the starting tree** — `prior/B200_CAMPAIGN.json` records submission **106686**, score **0.932883**, with all **19** workloads passing and timed [MEASURED, official B200]. The earlier complete seed scored **0.932109** [MEASURED, official B200 submission 106250]. The current `kernel.py` hashes to the stronger submission's source. These scores identify the seed and its official standing.
- **Hardware** — Grade on B200 SM100/SM100a. Use GB300 SM103 for local validation on the locked runner. Use `prior/HARDWARE.md` as the envelope for every candidate, including local builds. The specified B200 dense FP8 peak is **4.5 PFLOP/s** [ESTIMATE, nominal hardware specification used for roofline]. The hardware card specifies **148 SMs**, **48 KiB** default and **227 KiB** opt-in shared memory per CTA with **228 KiB** per SM, **65,536** 32-bit registers per SM with **255** per thread, **64** resident warps, **2,048** resident threads and **32** resident CTAs per SM, **1,024** threads per CTA, **8** CTAs per portable cluster, **512** TMEM columns per SM, and **180,000,000,000 bytes** of HBM. Aggregate resource use across concurrently resident CTAs and count both framework and native allocation in the HBM budget. Larger clusters require explicit SM100 support and opt-in within the hardware card's limits. For persistent work and per-SM allocations use `FK_TARGET_SMS` capped by the queried SM count, or the queried count by default.

## 1. Problem contract (Math Spec)

Let T be tokens, E global experts, L local experts, H hidden width, I expert width, Q the scale block width, and o the global offset of local expert zero. The card uses the following logical layouts.

| Argument | Shape | Dtype |
| --- | --- | --- |
| `routing_logits`, `routing_bias` | [T,E], [E] | FP32, BF16 |
| `hidden_states`, `hidden_states_scale` | [T,H], [H/Q,T] | E4M3FN, FP32 |
| `gemm1_weights`, `gemm1_weights_scale` | [L,2I,H], [L,2I/Q,H/Q] | E4M3FN, FP32 |
| `gemm2_weights`, `gemm2_weights_scale` | [L,H,I], [L,H/Q,I/Q] | E4M3FN, FP32 |
| `local_expert_offset`, `routed_scaling_factor` | scalar | int32, FP32 |
| `output` | [T,H] | BF16, preallocated destination |

- **Dequantization** — Multiply each hidden value X[t,h] by its scale at [floor(h/Q),t]. Multiply each weight W[e,n,k] by its scale at [e,floor(n/Q),floor(k/Q)].
- **Routing** — For token t, let s be the sigmoid of its logits and b be the bias. Score each contiguous expert group by the sum of its two largest s+b values. Keep the highest-scoring groups and select the highest s+b experts within them using the card's selection cardinalities. For each selected e the mixture is `routed_scaling_factor * s[e] / (sum(s over all selected experts) + epsilon)`, with epsilon from Worked Example. Normalize over the global selection before checking whether e belongs to this rank. Ranking and combination use the eager reference's top-k contract and full card judge.
- **Expert result** — For each selected local expert e, compute the dequantized first projection, divide it into equal halves u and v in output-axis order, and use `u * SiLU(v)`. The dequantized down projection of this activation contributes to the token output with the mixture above. Sum local contributions in FP32, then write BF16. A token with no selected local expert has a zero output.

## 2. Decision DAG + phase order

| Phase | Goal | Dependencies and delivery |
| --- | --- | --- |
| M0 | Establish the verified seed as a runnable foundation | D0.1 → D0.2 → D0.3 → M0-gate. D0.1 establishes continuity and the workspace ABI before D0.2 verifies launches and resource topology. D0.3 records the measured projection schedule and live-set contract. Submit the gate on its own after the whole-machine smoke. |

- **Existing delivery** — At an empty ledger, verify the seed hash against the official submission, run the build self-checks on the existing `kernel.py`, and record D0.1 and D0.2 against that source. The build may be delivered together as `D0.1+D0.2` with the shared routed-row/tile and workspace budgets recorded. The gate evaluates the unchanged entry through the normal driver.
- **First speed decision handoff** — After M0, obtain the official per-workload timings for the exact seed submission from the coordinator. If the archived record supplies only the aggregate, request the timing rows for that submission or a full official B200 replay of the identical source through the coordinator. Join on workload UUID, check the source hash, timing window and full coverage, and compare each seed time with its frozen B200 `T_SOL` alongside its contribution under the official scorer. Use that breakdown and B200 resource bounds to rank the first hypothesis for the teacher's next decision. With no workload breakdown yet, record that evidence gap for the teacher. Local GB300 results verify correctness and mechanisms. Official B200 evidence selects the speed decision.

## 3. Decision details

### M0 — Verified seed foundation

#### D0.1 — Data flow and numerical contract [VERIFY: correctness]

- **Action** — Deliver the verified destination-passing seed's clear → route → plan → first projection → SwiGLU pack → down projection/reduce → output conversion data flow.
- **Purpose** — Establish producer-to-consumer continuity for the same input-dependent expert rows as the eager definition and freeze the public signature and per-call workspace ABI.
- **Trigger condition** — The frozen group is present and the workspace source hash matches the complete official B200 seed. In the build self-check, smoke the existing chain with real inputs before recording delivery.
- **Cost** — The plan and activations cross launch boundaries in device global memory. Preallocate the destination according to `window.toml`. Bound scratch from the token count, selection cap, and expert tile capacity, adding the original reference and harness allocations for the full resource check.
- **Depends on** — None.

Per-call workspace ledger, transcribed from the checked-in seed source:

| Intermediate | Producer and initialization | Layout and consumer | Handoff |
| --- | --- | --- | --- |
| Route counts, token IDs, mixture | `run` allocates. Clear zeros counts. Route increments counts and writes each valid slot. | Counts indexed by local expert. Token IDs and FP32 mixtures in expert-major per-token capacity. Plan reads counts, projections read counts and token IDs, down projection reads mixtures. | Mask by valid counts. Ordinary stores for route slots and atomics for counts. Launch ordering publishes the prefix. |
| Row and tile plan | `run` allocates. Plan writes prefixes, totals and live tile owners. | Expert row and tile starts, total rows/tiles, tile-to-expert map. Projections read live tiles. SwiGLU reads total rows. | Plain store/load with stream order. Grid tails return before reading beyond live tile owners. |
| First projection | `run` allocates. First projection writes every live row. | Compact expert-prefix rows with FP32 first-projection channels contiguous within each row. SwiGLU reads both halves. | Plain store/load with stream order. Valid rows are defined by the routed total. |
| Packed SwiGLU and scale | `run` allocates. SwiGLU writes live rows. | E4M3FN residual terms adjacent by reduction block within a row, with an FP32 scale plane indexed by block then compact row. | Plain store/load with stream order. Down projection reads only live rows. |
| Token accumulator | `run` allocates. Clear zeros every element. | Token-major FP32. Down projection adds weighted local contributions. Final conversion writes the destination. | FP32 atomic add then plain load after completion on the same stream. |

The projection-to-projection consumption path passes through a global FP32 tensor, an intervening elementwise launch, and global activation packing. There is no direct MMA-to-MMA register or shared exchange across these launches. Compiler-owned operand staging inside a projection is accounted for in D0.2. The FP32 first-projection live set ends at the packing interface.

#### D0.2 — Expert tiles and launch topology [VERIFY: ncu-direct]

- **Action** — Preserve expert-owned row tiles crossed with output-channel tiles, block-scale FP8 dot products with FP32 promotion per reduction block, FP32 token reduction, and the seed's direct versus persistent activation regimes in Worked Example.
- **Purpose** — Reuse a weight tile across its routed rows, bound overlaunch by the tile plan, and preserve the seed's route and precision behavior across sparse and longer workloads.
- **Trigger condition** — D0.1 has established the workspace handoff and the seed shape dispatch applies. Confirm launch geometry and collect compiled resource metadata for every distinct specialization in the frozen group.
- **Cost** — Projection CTAs retain the FP32 output accumulator across reduction blocks. Row indices and tile address state span the projection. A reduction block owns FP8 operands, its dot partial and the FP32 scale product through promotion, after which the partial's live range ends. SwiGLU owns row-local FP32 values through conversion and hands off packed terms and a shared scale through global memory. Projection stages are starting values. Compare compiler-reported resource use with §0, including allocation granularity, resident CTA overlap and compiler-owned operand staging. Derive occupancy from the tightest actual limit. A resource breach falsifies the launch configuration.
- **Depends on** — ⇐ D0.1.

- **Orchestration** — [SYNC: none] [PHASE: none] The seed assigns no explicit separate producer and consumer warp roles or staggered consumer warpgroups. Inter-kernel handoffs are ordered by the CUDA stream.
- **Indirect feed** — [GATHER: prefetched] The source-level issue order loads the tile owner and a vector of valid token IDs in the projection prologue, ahead of the first hidden-state operand fill. The same token vector addresses hidden values and scales throughout the reduction. The down projection uses compact rows for activation loads and retains the token vector for output scatter. There is no explicit empty-buffer wait in the seed. Inspect the warmed specialization's emitted IR for the loop-invariant vector index load and use its compiled trace or disassembly as report evidence when available. Device issue order and stall shares are open measurements.

#### D0.3 — Projection issue order and segmented live-set budget [VERIFY: ncu-direct]

- **Action** — Measure and record the paired issue order and segmented live-set budget of both projections from the exact seed's GPU-loaded binaries.
- **Purpose** — Establish which reduction-block MMA chains can still be outstanding during operand supply and FP32 scale promotion, and bound the register cost of that coexistence.
- **Trigger condition** — D0.2 has identified the frozen projection specializations and the source hash matches the official seed. Capture the cubins from warmed normal card launches on the locked runner and record the seed hash, device architecture, job, workload-to-binary mapping, and compiler version. Cover each distinct binary used by either projection across the frozen dispatch regimes.
- **Cost** — Use a measurement-only probe. For each distinct schedule, align the prologue and consecutive reduction blocks through the drain and write one row per segment with its instruction boundaries, issue order, chain and block identities, completion handoffs, MMA chains that may still be in flight (or explicitly none), coexisting fragments and their storage, and peak live non-accumulator 32-bit GPR words per thread. Resolve each wait to the delivery and iteration that satisfy it, and record the prologue's prewarm depth. Derive the cap as the maximum per-instruction live GPR count after subtracting only accumulator words proven live at that instruction. Include address, operand and scale registers and account for shared memory and TMEM separately. Record spill evidence and check the allocation and residency against §0. If the measured budget is exceeded, check retained upstream or converted fragments first, then duplicate operand or address temporaries, and escalate unresolved excess with the probe evidence.
- **Depends on** — ⇐ D0.2.

- **Source candidate** [ESTIMATE, source dependencies] — The first projection has one dot chain per reduction block. The down projection's packed residual terms feed a single dependent dot chain per block. Scale promotion consumes the block partial and ends its live range. Use the measured binary to settle overlap, wait targets and coexistence. Record zero outstanding asynchronous chains at a segment boundary if the lowering and handoff establish it.
- **Evidence and timing** — Use the paired schedule and liveness readings in Worked Example as the local reference. Record the warmed binary hashes, disassembly and register liveness in the probe report. If the liveness display rejects a cubin, use a control-flow and def-use analysis anchored to the same instruction bytes. Count uncertain GPRs toward the cap. Resolve chain identities and wait targets before issuing a passing probe verdict. Use the frozen board `T_b` in §0 and Worked Example for the full-group `cupti_kernel_span` timing comparison. Local SM103 measurements establish the local mechanism. Attribute an SM100 schedule only to evidence from an identified SM100 build.

### M0 Gate

- [ ] **Entry prerequisite** — Whole-machine GPU smoke on the exact evaluated tree. Use real shapes covering all frozen cases and exercise each kernel and dispatch regime. Synchronize to confirm that all launches finish, then record the smoke probe verdict with `max_diff=n/a`.
- [ ] **Correctness and continuity** [VERIFY: correctness] — Run the unscoped full-workload card gate. Require each official case to pass numerical, shape, dtype and integrity checks and produce a valid timing. Verify input-sensitive output for the split chain. Consecutive failed evals with the same bit-identical max diff trigger an audit of the producer, initialization, address and consumer columns in D0.1.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — A warmed GPU launch trace of one normal call in each dispatch regime must show the seed's ordered kernel families and launch geometries from Worked Example, including both grouped projections and direct versus persistent activation dispatch. Check that the first-projection compiled IR retains the token-vector load outside the reduction loop. The expected reference for this footprint is the seed source [ESTIMATE, static launch inventory and dependency order]. The runtime trace and emitted IR supply the job evidence. A missing stage, wrong grid or indirection repeated inside the reduction fails this line even when the output passes.
- [ ] **Indirect-feed stall check when a matched profile exists** [VERIFY: ncu-direct] — For the indirect first-projection kernel, compare `stall_long_sb` to the architecture-reference band at the same workload and resource envelope. Default ceiling is **1.25 ×** the measured reference value [ESTIMATE, policy band derived from a matched profile]. The configured run has no matched reference profile. Use the launch/IR mechanism line above for closure in this run and record that the stall comparison was unavailable.
- [ ] **Resource conformance** [VERIFY: ncu-direct] — Check launch geometry and available compiler or profiler resource metadata against §0 for every specialization, including any compiled register, shared-memory and TMEM usage. Record actual launch and workspace bounds and the limiting residency resource. Use compiler metadata for resources when the profiler cannot supply them.
- [ ] **Projection schedule and live-set mechanism-verification line** [VERIFY: ncu-direct] — Require a `PROBE PASS` on the exact-seed evidence from D0.3. The probe must match the captured binaries to the warmed projection launches and validate complete, paired schedule and live-set rows for every distinct projection specialization, including resolved handoffs and a measured per-segment non-accumulator cap. Keep the instruction transcription in the probe report.
- [ ] **Timing record** — Record the full-group device-time geometric mean and timing basis against the frozen reference in §0. M0 acceptance comes from correctness and the mechanism predicates. The target governs the driver's performance objective.

**Four-state ruling** — `PASS` records one line with [MEASURED, job] evidence. `DEFERRED` requires the reference to meet the metric within the same resource envelope, measured local non-response and its mechanism explanation, and a named receiving gate. At the last structural gate each deferred line must close or receive a final `INFEASIBLE` ruling under §6. `N/A` removes a structurally inapplicable line discovered at runtime. A missed mechanism line blocks closure until its cause and ruling are recorded.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
| --- | --- | --- | --- |
| — | No evaluated student decision in this run | — | — |

## 5. Global correctness / performance gate

- **Correctness** — Use the SOL suite's finite-output and nonzero-output sanity checks, BF16 destination shape and dtype, and matched-ratio rule in `eval/leaderboard.py`. For each output at least **99%** of elements must satisfy `abs(candidate − reference) ≤ 0.01 + 0.01 * abs(reference)` [ESTIMATE, literal card judge thresholds]. Use the frozen inputs, all correctness rounds and all integrity checks from the card.
- **Performance health** — Keep timing basis, clocks, device resource caps and workload coverage comparable. Require valid positive device timings across the full group. Collect per-stage launch data for mechanism attribution. Use paired B200 scores with full workload coverage for official selection and retain the strongest confirmed eligible source. When no matched NCU reference exists, use the M0 probe and resource metadata as specified above.

## 6. Rules

- **Delivery** — Keep the signature and M0 topology frozen at closure. Follow the phase order. Build substeps use compile and local contract probes and are NEUTRAL until first whole-machine green. Record one measurement per evaluated delivery with its provenance. Submit each gate as a separate record. Use the closest already-measured tree for notes-only acceptance as the driver allows.
- **Build safety** — Mount high-risk additions separately with a whole-machine smoke after each. If the same bundle FAILs twice in a row across trace, launch or full correctness, unbundle it before retry and use the driver's placeholder and restoration ledger for any triggered conservative form. Resolve the placeholders before submitting a gate.
- **Ratchet and bookkeeping** — After green, revert regressions outside noise. Record grouped IDs joined with `+`, their shared budgets, and one atomic measured verdict. A reverted bundle goes into §4 as a unit, with unbundling as the normal retry precondition. The driver settles a declared companion group's performance at closure.
- **Evidence and L0** — Mark measurements with their reading and estimates with their derivation. Allowed reading includes the workspace seed, the card, `prior/`, and certified `hw_kb/` entries. Public references may inform concepts. Use existing code within its license. An evaluator fence or source audit that detects copied online code, disclosed optimized implementation bodies, or modified judge or timing files rejects the delivery. Keep hardware interface usage in the KB and use a GPU certificate for KB mechanisms.
- **INFEASIBLE** — Give a metric-by-metric reference comparison and a reachability bound under §0. A metric the reference meets within the same resource budget is insufficient for this ruling. Stop only via the driver's `cause_class: INFEASIBLE` with reachability BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, policy disproof multiplier].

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

[MEASURED, frozen card and board] The fixed axes and board times below are from the card. The routing denominator uses epsilon **1e-20** from its eager definition.

| Hidden H | Expert width I | Local L | Global E | Scale block Q | Groups | Retained groups | Selected experts |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7168 | 2048 | 32 | 256 | 128 | 8 | 4 | 8 |

| Workload | Tokens T | Local expert offset | B200 T_b (ms) | B200 T_SOL (ms) |
| --- | ---: | ---: | ---: | ---: |
| wl0 | 7 | 192 | 1.751459 | 0.040237 |
| wl1 | 1 | 32 | 1.053234 | 0.017239 |
| wl2 | 32 | 32 | 4.533608 | 0.126490 |
| wl3 | 80 | 96 | 6.584779 | 0.161104 |
| wl4 | 901 | 96 | 12.157988 | 0.186521 |
| wl5 | 16 | 224 | 2.816502 | 0.074735 |
| wl6 | 15 | 32 | 1.490723 | 0.028771 |
| wl7 | 14 | 0 | 2.602902 | 0.068984 |
| wl8 | 14107 | 32 | 44.556087 | 0.520369 |
| wl9 | 11948 | 128 | 31.810993 | 0.338040 |
| wl10 | 62 | 96 | 3.921976 | 0.103598 |
| wl11 | 59 | 160 | 3.931607 | 0.109334 |
| wl12 | 58 | 64 | 5.814812 | 0.149548 |
| wl13 | 57 | 96 | 5.313916 | 0.143800 |
| wl14 | 56 | 64 | 5.274458 | 0.155287 |
| wl15 | 55 | 128 | 4.920840 | 0.138049 |
| wl16 | 54 | 128 | 4.601449 | 0.132300 |
| wl17 | 53 | 32 | 5.031946 | 0.138043 |
| wl18 | 52 | 160 | 3.496870 | 0.097823 |


Seed launch and workspace expectations [ESTIMATE, calculated from the source whose official submission is recorded in §0]:

| Dispatch regime | Token range | Projection row tile M | Starting projection stages | Projection warps | SwiGLU row tile A | SwiGLU grid |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Sparse direct | T ≤ 80 | 16 | 1 | 4 | 4 | (ceil(C/A), I/Q) |
| Direct | 80 < T < 2048 | 32 | 3 | 4 | 4 | (ceil(C/A), I/Q) |
| Persistent SwiGLU | T ≥ 2048 | 32 | 3 | 4 | 8 | (8 × effective SM count), grid-strided over active row/block tiles |

- Routed row capacity C = 8T and tile capacity P = ceil(C/M) + L. Projection output and reduction tile widths are Q. The sparse projection transposes the dot on both projections. The remaining regimes use direct operand orientation.
- Each activation block uses one shared FP32 scale and three E4M3FN terms. The terms represent the value and two successive rounding residuals in the scaled domain. The down projection accumulates their dots before the per-block FP32 scale promotion.
- Expected launch sequence is **7** launches: clear (ceil(TH/2048)) → route (T) → plan (L) → first projection (P × 2I/Q) → SwiGLU (table above) → down projection (P × H/Q) → finish (ceil(TH/2048)). The projection grids cover capacity and reject CTAs beyond the live tile count. Plan uses **1** warp per CTA. Other launches use **4** warps per CTA.
- The largest case, wl8, has **2,957,744,676 bytes** of seed scratch [ESTIMATE, sum of source allocation sizes]. This is the per-call sum `4(L + (2L+2) + P) + 8LT + 4C(2I) + 3CI + 4C(I/Q) + 4TH` before allocator overhead, inputs, destination and other harness memory.

Projection schedule and live-set evidence for D0.3 [MEASURED, exact-seed locked GB300 smoke and loaded cubin disassembly, 2026-11-27 17:07 UTC, Triton 3.6.0]. The smoke passed on all **19** frozen workloads. Cubin SHA-256 prefixes were `731a58f5` and `e9e28168` for sparse first, `aa72cada` and `bcece50b` for sparse down, `d035161b` for direct and persistent first, and `97417191` for direct and persistent down.

- **Sparse waits** — With reduction block `b` current, there is no MMA prologue prewarm. The first projection waits for its own `UTCQMMA` chain of `b`. The down projection waits for the matching completion of each term of `b` before reading its partial. The first two terms each forward that partial through a TMEM read and store to the next term's accumulator slot. The third term can be outstanding during row-mask preparation. Scale promotion follows the final wait and TMEM load in each projection. No chain of `b` crosses the backedge to `b+1`.
- **Direct and persistent waits** — The copy prologue prewarms two reduction blocks. At iteration `b`, the operand wait targets `b` from that prologue or from the copy issued in `b−2`. The loop supplies `b+2` and the exit drains outstanding copy groups. Warp `HMMA` carries no outstanding asynchronous MMA chain between these segments. Scale promotion starts after its own subfragment is ready, while MMA work for other subfragments of the same block can still issue.

Caps below are conservative maxima in occupied 32-bit GPR words per thread, taking the larger reading when two cubins implement a row. The segment register count excludes only the verified loop-carried output accumulator registers at their occupied instructions. It can include transient partial accumulators and therefore bounds the actual non-accumulator live set from above. The prologue and drain use the total occupied count as the bound. Shared-memory and TMEM fragments do not count as GPR words. The loop-carried FP32 output fragment and row/address state coexist throughout the reduction segments.

| Projection and dispatch | Ordered segment and potentially outstanding MMA | Other coexisting fragments | Cap |
| --- | --- | --- | ---: |
| Sparse first | Operand fill and publication, none | Staged FP8 weight and hidden operands, staging and descriptor temporaries | 110 |
| Sparse first | Issue through completion wait for the chain of `b` | Shared operands and TMEM block partial | 73 |
| Sparse first | After completion through scale preparation, none | Completed TMEM partial, scale-load and mask temporaries | 107 |
| Sparse first | Partial load and FP32 promotion through backedge, none | GPR block partial and FP32 scale product | 106 |
| Sparse down | Operand fill and publication, none | Staged FP8 weight and packed terms, staging and descriptor temporaries | 116 |
| Sparse down | Issue through completion wait, one term of `b` at a time in term order | Shared operands, term TMEM partial and mask temporaries | 83 / 83 / 95 |
| Sparse down | Completed partial forwarding after each of the first two waits, none | TMEM partial and GPR forwarding fragment, next term's shared operands | 99 / 99 |
| Sparse down | After the last wait through scale preparation, none | Completed TMEM partial, scale-load and mask temporaries | 124 |
| Sparse down | Final partial load and FP32 promotion through backedge, none | GPR block partial and FP32 scale product | 125 |
| Direct and persistent first / down | Operand copy wait and preparation before first `HMMA`, none | Staged FP8 operands and scales, GPR unpack and conversion temporaries | 95 / 118 |
| Direct and persistent first / down | First `HMMA` through the start of FP32 promotion, synchronous chains of `b` | GPR FP16 operands, FP32 dot subfragments, scale and supply temporaries | 131 / 220 |
| Direct and persistent first / down | Start of FP32 promotion through backedge, synchronous remainder of `b` | GPR dot subfragments, FP32 scale products, future-block supply temporaries | 113 / 110 |

- **Prologue / drain caps** — Sparse first **89 / 63**, sparse down **99 / 75**, direct and persistent first **82 / 50**, direct and persistent down **115 / 64**. No MMA chain is outstanding in either segment. The prologue holds launch, row and supply state. The drain retains the output fragment and writeback addresses, plus mixture state for the down projection. The six cubins contain no local-memory load or store instructions [MEASURED, static disassembly].
- **Liveness provenance** — `nvdisasm` liveness mode rejected the non-sparse down cubin's reported allocation. Offline disassembly views of its unchanged executable bytes, with the register-display metadata adjusted separately to two bounds above the last used GPR, gave identical occupied-register sets. Only the original cubin ran on the GPU.
