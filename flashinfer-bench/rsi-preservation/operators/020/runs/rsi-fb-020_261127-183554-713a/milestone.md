# rsi-fb-020 milestone

## 0. Problem statement and target

target_ms: 0.1102790173
target_window: device

- **Operator** Compute one expert-parallel rank's contribution to a block-scaled FP8 MoE, from grouped routing through both expert projections to the BF16 token output. The frozen workload list and dimensions are in the Worked Example.
- **References and window** The architecture timing reference is the official SOL-ExecBench scoring baseline `T_b` in [arch_baseline.json](arch_baseline.json). The configured target is the geometric mean of the card's official B200 `T_SOL` readings [MEASURED, frozen board rows in eval/leaderboard/problem.json]. The unchanged `eval/bench.py` / `eval/leaderboard.py` path uses the card's eager definition for correctness and the cold-L2, single-call CUPTI kernel span for the device reading. The B200 campaign ranks submissions by the official aggregate SOL, recorded separately from the device-time geomean.
- **Starting architecture** Adopt the existing Triton `kernel.py` as the M0 seed. Its SHA-256 matches both `prior/submission.py` and the source recorded for official B200 submission 106686. That submission's SOL and coverage establish the campaign starting point [MEASURED, prior/B200_CAMPAIGN.json]. The local trajectory stopped before evaluation [MEASURED, run.log].
- **Hardware** Use B200 SM100/SM100a as the target and GB300 SM103 for local checks. Enforce the B200 ceilings in the Worked Example, use the effective SM count from the runtime query and clamped `FK_TARGET_SMS` override for persistent work, and preserve the portable SM100 export.

## 1. Problem contract (Math Spec)

Let `T`, `E`, `L`, `H`, `I`, and `B` denote token count, global and local expert counts, hidden and intermediate widths, and quantization block width. The card fixes the following destination-passing signature and layouts.

| Argument | Shape and layout | Type |
|---|---|---|
| `routing_logits`, `routing_bias` | `[T,E]`, `[E]` | FP32, BF16 |
| `hidden_states`, `hidden_states_scale` | `[T,H]`, `[H/B,T]` with scales block-major | E4M3FN, FP32 |
| `gemm1_weights`, `gemm1_weights_scale` | `[L,2I,H]`, `[L,2I/B,H/B]` | E4M3FN, FP32 |
| `gemm2_weights`, `gemm2_weights_scale` | `[L,H,I]`, `[L,H/B,I/B]` | E4M3FN, FP32 |
| `local_expert_offset`, `routed_scaling_factor` | Scalars | int32, FP32 |
| `output` | Preallocated `[T,H]` | BF16 |

- **Routing** For each token, take the sigmoid of the logits. Add the routing bias for selection. Score each group by the sum of its highest biased scores using the card's group-score count. Keep the highest-scoring groups, then select the highest biased experts within those groups. A selected expert's mixture weight is its unbiased sigmoid divided by the sum of the selected unbiased sigmoids plus the reference epsilon, multiplied by the routed scaling factor. Normalize across the global selection before filtering to the local expert interval.
- **Expert function** Dequantize each FP8 input or weight element by multiplying by its block's scale. Apply the first projection with the expert's weight matrix. Split the result along its last dimension into equal-width halves `u` and `v`. The intermediate is `u × SiLU(v)`. Project that intermediate with the same expert's second weight matrix.
- **Output** Sum each token's selected local expert contributions using the mixture weights, then convert the FP32 result to BF16 in the destination. A token with no local selections contributes zero.

## 2. Decision DAG + phase order

| Phase | Decision order | Closing gate |
|---|---|---|
| M0 | D0.1 adopts and verifies the seed → D0.2 binds its projection schedule and segmented register budget. | `M0-gate`, submitted on its own after the smoke and projection certificates |

## 3. Decision details

### M0 — Runnable B200 seed

#### D0.1 Adopt the verified seed [VERIFY: correctness]

- **Action** Adopt the SHA-matched workspace seed for the unchanged destination-passing entry and record its dataflow and launch footprint before evaluating variants.
- **Purpose** Establish a locally executable, correctness-checked foundation so later decisions can be evaluated independently against the official seed.
- **Trigger condition** The M0 ledger is empty and the workspace source hash matches the full-coverage official seed. Start by checking the hash, then request the whole-machine smoke probe below. After the probe passes, record D0.1 on the existing seed. A notes-only checkpoint or an empty delivery commit is sufficient when the hash already matches.
- **Cost** The split pays for global intermediates, an output accumulator and a separate final cast. The projection CTAs use register-resident FP32 accumulation and stream FP8 operands and scales. The shorter regimes pay for masked launch capacity, and the long regime pays for persistent traversal over live activation tiles. Apply the resource bounds below before accepting a launch.
- **Depends on** — None.

| Contract item | M0 binding from the seed source |
|---|---|
| Delivery list and ownership | Clear route counts and token accumulator → route by token and append to per-expert lists → derive expert row offsets, live tile counts and tile ownership → first grouped projection → SwiGLU and residual packing → second grouped projection with weighted FP32 token scatter → BF16 conversion. Launches run in order on the calling stream. Weights are expert-local and stream by reduction block. |
| Intermediate ABI | Route lists pair token IDs with mixture weights. The first projection materializes compact expert-major FP32 rows with the two halves in order. SwiGLU materializes block-interleaved E4M3FN residual terms and separate block-major FP32 scales. The second projection reads all terms, promotes the block-scaled result into an FP32 tile accumulator, and scatters to the token-major FP32 accumulator. |
| Projection topology and live set | Each projection CTA owns one expert-row tile and one output-column tile. It retains its output tile accumulator across reduction blocks. Each block consumes its FP8 fragments and scale product before advancing the output accumulator to the next block. The down projection also holds the block partial across residual-term contributions. FP32 first-projection rows end at the SwiGLU conversion and cross the launch boundary through global memory. The seed defines no explicit shared exchange buffer or register handoff between projection kernels. Compiler-managed MMA operand staging, instruction atoms and exact register allocation require compiled metadata or profiler evidence. |
| Launch geometry and levers | The sparse projection uses reversed dot operand orientation. Mid and long projections use the standard orientation. Projection tiles, warp counts and the direct versus persistent activation dispatch follow the Worked Example. Projection pipeline stages are seed starting values. |

**Intermediate consumption-path ledger**

| Produced tensor | Consumer and orientation | Ruling and falsification |
|---|---|---|
| First projection, compact expert rows with output features contiguous | Pointwise SwiGLU consumes both feature halves. | Materialized FP32 global handoff across launches. A trace with a missing producer or consumer falsifies the pinned split. |
| SwiGLU residual terms, compact expert rows with block-interleaved terms | Down projection MMA consumes route rows and reduction blocks, with the sparse operand orientation selected by regime. | The pointwise producer materializes global FP8 terms and global block scales for the separate down projection. A trace with a separate gather or packing launch, or numerical failure of the unmodified card judge, falsifies the M0 delivery. There is no direct MMA-to-MMA intermediate. |

- [SYNC: none] No explicit cross-role handoff in the seed source. The stages exchange data through ordered kernel launches and global scratch.
- [GATHER: serial] Expert tile metadata and first-projection token IDs are read before the dependent input tiles. Token IDs are loaded as a tile vector and reused across the reduction loop. The down projection uses compact activation rows and scatters by token ID. Parallel output-column CTAs and subsequent operand pipelining are the available latency-hiding opportunities [ESTIMATE, seed source].
- [PHASE: none] No explicit independent, phased consumer warpgroups in the seed source.

#### D0.2 Bind the seed projection schedule and register budget [VERIFY: correctness]

- **Action** Record one GPU-backed projection contract pairing issue order and wait targets with the fragment sets and live non-accumulator GPR caps in the Worked Example.
- **Purpose** Preserve the seed's latency-hiding windows and expose the register pressure they require before freezing the foundation.
- **Trigger condition** The adopted seed has a passing smoke certificate and M0 is open. Inspect both projection launches in each smoke regime and bind the schedule and the live-set bill together before submitting the gate.
- **Cost** The sparse lowering holds operands in shared memory and block partials in TMEM. The wider lowering holds prefetched operands in shared memory and consumes register fragments while it refills the copy pipeline. The running FP32 output accumulator stays live across reduction beats in both cases.
- **Depends on** — ⇐ D0.1.

Use `j` for the current reduction beat of the CTA's output tile. Record the following relations from the actual launched specializations [MEASURED, locked GB300 replay of smoke job 1795805489 and disassembly of the launched cubins]. The intervals describe emitted instruction order.

| Segment | Issue order, target of the wait, and work scheduled in flight | Coexisting fragments |
|---|---|---|
| Prologue and feed | Sparse stages the current operands with no advance MMA beat. The wider path pre-warms the operand copies listed in the Worked Example. Its steady-state wait at `j` consumes operands and scales for `j` issued by an earlier beat. The initial waits consume the corresponding prologue copies. | Running FP32 accumulator once initialized, row and column metadata, predicates and addresses. Sparse holds weight and activation staging fragments and the weight scale. The wider path holds copy addresses and slot state, then loads the current operand fragments from shared memory. |
| Sparse first projection | Issue the current beat's asynchronous MMA chain and check its completion immediately. Activation-scale address generation, loads and the scaled fold follow the wait for that beat. | Current staged operands and TMEM partial alongside the running accumulator, weight scale and addressing state. The fold also holds the returned FP32 partial and row scales. |
| Sparse down projection, early residual terms | Issue the residual terms in order. Each early wait targets its own term of the current beat before the partial is moved through GPRs into the next TMEM destination. The issue window contains completion and transfer-address bookkeeping. | Current weight and staged residual terms, in-flight TMEM partial, running accumulator and address state. The partial carried through GPRs ends at the TMEM store. |
| Sparse down projection, final residual term and fold | Issue the final term and schedule row-validity predicate preparation before its phase check. The wait targets the final term issued in this beat. Activation-scale loads and the scaled fold follow that wait. | Final TMEM partial and running accumulator coexist with row-validity state and weight scale. After retirement, the returned partial, row scales and running accumulator coexist through the fold. |
| Wider projection, MMA and refill | Execute warp MMA on the ready beat, preserving the down projection's residual dependency order per output fragment. Refill copies for a future beat are interleaved with current-beat MMA instructions. Scale and fold each fragment after its warp MMA result becomes available through the register dependency. | Running accumulator, current block partial and FP8 operand fragments, with scale operands and refill addresses, masks and slot state. The copy pipeline holds future payloads in shared memory. |
| Drain and writeback | Sparse completes the last current-beat wait and fold before writeback. The wider path drains the copy groups at exit. The first projection stores expert rows, and the down projection weights and scatters the token contribution. | Final FP32 accumulator, store or scatter addresses and predicates, and the down projection's mixture weights. The block partial ends at its fold. The first projection's materialized FP32 intermediate ends at the separate SwiGLU conversion. |

Count peak live 32-bit non-accumulator GPR words per thread over each interval, including wait retries. Exclude only proven accumulator carriers and charge ambiguous values to the working set. Record shared memory and TMEM separately and check the combined resident allocations against the B200 ceilings. If a reading exceeds its cap or spills, first check for a retained copy of a transferred or folded partial, then check whether addresses or predicates were extended beyond their consumers. If the evidence still disagrees, report the first mismatched interval and keep the gate open.

#### M0-gate

1. **Whole-machine smoke certificate** Run a standalone GPU probe through `PROBE_REQUEST` on the adopted workspace tree using the unchanged card's workload views and input generator. Call the real DPS entry and synchronize for the real workload shapes identified for smoke in the Worked Example. Require successful lowering and completion of every stage in every dispatch regime. Collect the mechanism trace below in the same probe using a second call per case. Report each contract with its own `PROBE PASS max_diff=n/a` or `PROBE FAIL max_diff=n/a` verdict. Attach the job evidence to D0.1 and submit the gate separately.
2. **Correctness and continuity** [VERIFY: correctness] Require the card evaluator to pass every official workload and its existing integrity checks, with a real output comparison for each case. If consecutive failures show bit-identical per-tensor diffs, inspect initialization, route coverage and the inter-kernel handoffs before changing numerics.
3. **Mechanism-verification line** [VERIFY: ncu-direct] The configured reference has timing only and `ncu_available = false`, so use a runtime GPU launch trace as the observable substitute. Within the isolated DPS call, require the ordered seed launch footprint listed in the Worked Example, with zero extra gather, packing or fallback compute launches [ESTIMATE, static source footprint]. Capture actual GPU activity after warming the same shape, with input and output allocation before the trace. Record ordered kernel families, grid/block geometry where exposed, and job evidence per smoke regime. This is the observable split and direct-feed check available in place of `stall_long_sb`; the trace does not price gather latency. A mismatched footprint leaves M0 open even when the evaluator passes. Record available compiled resource metadata against the B200 ceilings.
4. **Projection schedule and live-set verification** [VERIFY: correctness] Use one standalone `PROBE_REQUEST` on the adopted seed to bind each projection launch to its loaded cubin and record the issue/retire sequence, each wait's source beat, the intervening work, and live GPR peaks against the D0.2 caps. Capture the runtime resource readings and inspect the matching compiled code for spill traffic. Report a `PROBE PASS max_diff=n/a` for each workload and projection only when the schedule and the live-set bill both match, the cubin shows no spills, and the B200 ceilings hold. Missing evidence for either half leaves M0 open. Attach the probe evidence to D0.2 and close the gate on its own row.
5. **Projection tensor activity backstop** [VERIFY: ncu-direct] In the D0.2 probe, collect `tensor_pct` (`sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`) from the individual warmed projection launches using standalone NCU. Match by workload, launch order and grid. Require each result to meet the corresponding local seed floor in the Worked Example. The floor catches a loss of tensor activity from a missing projection or a drained operand pipeline and allows modest variation under the same GB300 clocks and input generator. Record a probe verdict with the readings. The B200 reference supplies the timing baseline in §0.

**Gate ruling** Record a clean line as `PASS: <mechanism> [MEASURED, job N] <reading>`. Use DEFERRED only with same-envelope reference reachability, measured local non-response and its explanation, plus a named receiving gate with a falsification test. Correctness and structural completion cannot be deferred. Use INFEASIBLE only under §6. Use N/A only to remove a line found structurally inapplicable at runtime. Give every deferred line a final ruling by the last structural gate.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| — | No measured dead ends. | — | — |

## 5. Global correctness / performance gate

- **Correctness** Use the board's existing SOL tolerance and finite-output policy in `eval/leaderboard.py`, with any overrides from the frozen card. Require every official workload to pass. Use the evaluator's reported status as the verdict.
- **Performance** Record the full cold-L2 device-span geomean and its timing basis over the frozen group. M0 accepts correctness, architecture conformance and mechanism evidence. Use the target in §0 for the driver's device-time comparison and the official B200 SOL and full coverage for campaign ranking. Local GB300 results establish correctness and mechanism evidence.

## 6. Rules

- Deliver decisions in dependency order. Sub-steps have a compile and local probe self-check during build. Submit every gate as its own row. A notes-only gate can reuse a prior KEEP reading for the same evaluated tree where the driver permits it. Record shared budgets and all decision IDs in a multi-decision delivery. Attribute a bundled revert to the combination and unbundle for attribution.
- Record one evaluation per eligible code delivery. Build-phase NEUTRAL rows carry no whole-machine reading. Label measured numbers with their job or recorded source and estimates with their derivation. Keep clear regressions outside the foundation.
- Smoke each newly mounted high-risk mechanism separately. If the same multi-decision bundle fails whole-machine twice in a row, unbundle and use the failure-triggered fallback and placeholder ledger in the student protocol. Restore the real forms and clear the ledger before closing the gate.
- The signature and M0 topology freeze after acceptance. Later tuning is delivered by independent decisions inside that contract. Read the current campaign record before selecting a candidate and retain the best verified official seed.
- Allowed reads include the current workspace branch, milestone, in-tree evaluation contract, `prior/` and certified `hw_kb/`. Check licensing before incorporating prior code. External reference implementations and other implementation branches are forbidden reads. Public material may inform mechanism descriptions. Reject copied online code, an implementation body in the milestone, or changes to the card, judge or timing path.
- For INFEASIBLE, give a metric-by-metric reference comparison and a reachability counter-proof. The stop requires a meta diagnosis of INFEASIBLE with reachability BLOCKED and an optimistic floor above the policy threshold [ESTIMATE, meta_milestone.md reachability rule].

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

- **Card dimensions** [MEASURED, frozen definition] `E=256`, `L=32`, `H=7168`, `I=2048`, first projection width `4096`, scale block `B=128`. Routing uses 8 groups, the top 2 scores per group, 4 retained groups and 8 selected experts. The normalization epsilon is `1e-20` [MEASURED, frozen reference definition].
- **Timing and campaign** [MEASURED, arch_baseline.json and frozen board rows] The B200 reference `T_b` geomean is 4.842529581887931 ms, and the `T_SOL` geomean rounds to 0.1102790173 ms for the same CUPTI device window. Their ratio is approximately 43.9116 [ESTIMATE, ratio of those reference readings]. Official seed 106686 scored 0.932883 SOL with 19/19 timed and zero failures, against the recorded 1.000000 public leader [MEASURED, prior/B200_CAMPAIGN.json].
- **Seed footprint** [ESTIMATE, kernel.py static launch list] Expect 7 kernels in order: `_clear`, `_route`, `_plan`, `_gemm` (first projection), `_swiglu`, `_gemm` (down projection and scatter), `_finish`. Require the same count in all three regimes. Check the plan launch uses 1 warp and the other launches 4 warps. The projection column tile and reduction block are both 128. The down feed stores 3 interleaved FP8 terms per activation block with one FP32 scale per route and block. Scratch capacity is at most 8 candidate routes per token for the compact GEMM intermediates.
- **Workspace bill** [ESTIMATE, seed allocation sizes × dtype bytes] The largest workload has `T=14107` and route capacity `C=112856`. The FP32 projection, FP8 residual terms, scales and FP32 token accumulator account for `4C(2I) + 3CI + 4C(I/B) + 4TH` bytes. Including route and tile metadata, the seed requests about 2.96 GB of scratch before allocator overhead. Count the card and reference allocations separately when checking peak HBM.

| Official workloads | Sequence lengths [MEASURED, frozen card] | Seed parameters [ESTIMATE, static values in kernel.py] | Smoke case |
|---|---|---|---|
| wl0–wl3, wl5–wl7, wl10–wl18 | 7, 1, 32, 80, 16, 15, 14, 62, 59, 58, 57, 56, 55, 54, 53, 52 | `T ≤ 80`, projection row tile 16, stage start 1, activation row tile 4, direct activation grid | wl3 |
| wl4 | 901 | `80 < T < 2048`, projection row tile 32, stage start 3, activation row tile 4, direct activation grid | wl4 |
| wl8, wl9 | 14107, 11948 | `T ≥ 2048`, projection row tile 32, stage start 3, activation row tile 8, persistent activation grid of 8 CTAs per effective SM | wl8 |

- **D0.2 wait targets and lookahead** [MEASURED, locked GB300 replay of smoke job 1795805489, launched cubins and matching compiler IR] Sparse `wl3` has zero advance beats and current-beat phase waits after each asynchronous dot, one for the first projection and three for the down projection. The first two down waits precede the partial transfers. Mid and long `wl4` and `wl8` pre-warm beats 0 and 1. In beat `j` the copy wait consumes beat `j`, issued by beat `j−2` in steady state, while refill issues beat `j+2`. The seed's copy-group wait immediates are `4` for the first projection and `6` for the down projection, with an exit drain of `0`. These immediates describe the observed seed staging setting.

| D0.2 segment caps, 32-bit non-accumulator GPR words per thread [MEASURED, disassembler live ranges of GB300 smoke cubins] | Sparse first | Sparse down | Mid/long first | Mid/long down |
|---|---:|---:|---:|---:|
| Prologue | 89 | 81 | 82 | 115 |
| Current-beat feed or copy wait through operand readiness | 110 | 99 | 95 | 118 |
| Sparse early down terms and partial transfers | — | 92 | — | — |
| Sparse first/final term in flight, through completion | 89 | 92 | — | — |
| Sparse post-wait scale and fold | 107 | 110 | — | — |
| Wider warp MMA, refill and fold | — | — | 131 | 220 |
| Drain and writeback | 63 | 63 | 50 | 64 |

- **D0.2 budget basis** [MEASURED, locked GB300 replay of smoke job 1795805489] The caps conservatively charge live or touched GPRs shown by the disassembler except the identified loop-carried FP32 addends, including the retry blocks. The wider down cubin requires a disassembly-only metadata copy to read live ranges with the local disassembler. Its instruction bytes match the launched cubin. The first/down pairs use 32/64 TMEM columns in the sparse regime and zero in the wider regime, with no local load or store spill instructions in any projection cubin.

| D0.2 tensor activity | Seed first / down [MEASURED, standalone NCU on locked GB300, 2026-11-27 19:10 UTC] | Floor first / down [ESTIMATE, about 80% of the sparse readings and 5–6 percentage points below the wider readings] |
|---|---:|---:|
| wl3 | 2.85% / 6.20% | 2.25% / 4.95% |
| wl4 | 65.19% / 75.92% | 60% / 70% |
| wl8 | 68.36% / 75.88% | 63% / 70% |

- **B200 ceilings** [ESTIMATE, hardware policy bounds] Use at most 48 KiB shared memory per CTA by default, 227 KiB with opt-in, and 228 KiB total per SM. Enforce 65,536 32-bit registers per SM, 255 per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs and 1,024 threads per CTA. The portable cluster limit is 8 CTAs. SM100's 512 TMEM columns give 256 KiB per SM. Include simultaneous allocations and hardware granularity when checking residency. The HBM budget is 180,000,000,000 bytes including evaluator and native allocations. Local persistent scheduling uses the clamped `FK_TARGET_SMS=148`. At that cap the seed's persistent activity grid is 1,184 CTAs [ESTIMATE, 8 × 148]. The in-tree B200 profile lists 8 TB/s HBM bandwidth [ESTIMATE, nominal hardware specification].
