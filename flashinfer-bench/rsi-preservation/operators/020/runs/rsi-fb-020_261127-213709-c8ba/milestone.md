# Grouped FP8 MoE milestone

## 0. Problem statement and target

- Deliver the card's destination-passing Triton MoE from routing logits through the BF16 local-expert sum. The full workload group and regime presets are in Worked Example.
- target_ms: 0.1102790173 [MEASURED, card board target] `task.toml` rounds the geometric mean of the card's B200 `t_sol_ms` readings.
- target_window: device
- [MEASURED, card architecture baseline] `arch_baseline.json` records the board scoring reference `T_b` at 4.8425295819 ms on B200 in the CUPTI kernel-span window. [ESTIMATE] The equivalent throughput factor is `T_b / target_ms ≈ 43.9116`. The card's eager definition is the numerical judge.
- [MEASURED, official submission 106686] The checked-in seed timed the full group with SOL 0.932883 and zero failed workloads. The campaign reports a leader of 1.000000. The seed is the trial control and the best confirmed artifact.
- [ESTIMATE, limits from `prior/HARDWARE.md`] Target B200 SM100/SM100a with 148 SMs. Use GB300 SM103 for local compilation, smoke and correctness. Validate SM100 compilation and use official B200 results to rank candidates.
- [ESTIMATE, B200 hardware limits] Budget 48 KiB default or 227 KiB opt-in shared memory per CTA and 228 KiB per SM. Budget 65,536 registers per SM, 255 per thread, 64 warps, 2,048 threads and 32 CTAs per SM, and 1,024 threads per CTA. Follow compiled allocation granularity and the strictest residency limiter. Keep any simultaneously live TMEM allocations within 512 columns per SM and total device memory, including harness and native allocations plus headroom, within 180,000,000,000 bytes. Use the real queried SM count capped by `FK_TARGET_SMS` when it is set.

## 1. Problem contract (Math Spec)

- Keep the card's destination-passing `run` signature, input order and dtypes. The caller supplies a BF16 output indexed by token and hidden channel.
- For each token, compute sigmoid scores and add routing bias for selection. Rank groups by the sum of their leading biased scores, retain the specified groups, and select the specified experts from the retained groups. Form mixture weights from the **unbiased** scores and normalize over all globally selected experts with the definition's epsilon, then multiply by the routed scaling factor.
- Dequantize each input or weight by its own block scale. For each selected expert in the local interval, compute the first projection, split it into `X1, X2`, apply `X1 · SiLU(X2)`, and compute the down projection. Sum the local expert results for each token with their mixture weights, and convert the sum to BF16. Tokens with no local routes produce zeros.
- The definition in `eval/leaderboard/problem.json` and the unmodified SOL-ExecBench harness supply the equivalence contract in §5.

## 2. Decision DAG + phase order

| Phase | Dependency order | Closing row |
| --- | --- | --- |
| M0 | Establish the verified seed architecture on the existing workspace tree. Tile and dispatch contract → route plan → up projection → activation handoff → down projection and output. | `M0-gate` |
| M1 | After M0 passes, run the independent sparse down-projection depth trial against the same seed. | `M1-gate` |

The board reference has a device-span baseline and an empty NCU digest. This card has NCU collection disabled and Triton per-iteration SASS census is unavailable. Use the compiled resource report and GPU probe verdicts below for mechanism verification.

## 3. Decision details

### M0 — verified seed and first runnable gate

#### D0.1 Dispatch and tile contract [VERIFY: correctness]

- Action: Adopt the seed's shape-keyed projection tiles, CTA warp counts and activation dispatch, using direct grids for projections and a bounded persistent grid for the long-sequence activation.
- Purpose: Give the plan and consumers a common projection row tile and a predictable work mapping.
- Trigger condition: Entry into M0 on the provided seed. Check the seed identity and record the dispatch predicates for every card workload.
- Cost: Direct grids reserve route capacity and skip excess tiles. Persistent activation CTAs stride over live work. Projection stage values in Worked Example are starting values.
- Depends on: root.

#### D0.2 Routing and work-plan ABI [VERIFY: correctness]

- Action: Adopt the seed's local expert counts, per-expert token and mixture slots, compact live-row prefixes, and expert tile directory.
- Purpose: Preserve globally normalized routing while assigning each live local route to one expert row and tile.
- Trigger condition: Local expert filtering follows global selection and normalization. The plan derives live-row and tile counts from actual local routes.
- Cost: Route slots and plan entries occupy global workspace. Stream ordering publishes the plan after routing and gives the consumers a consistent row and tile map.
- Depends on: ⇐ D0.1.

#### D0.3 Up projection and indirect feed [VERIFY: correctness]

- Action: Adopt indirect FP8 up projection with scale promotion per quantization block and a compact FP32 gate/up destination.
- Purpose: Reuse the route plan through the reduction and keep the scale product associated with its own K block.
- Trigger condition: A live route-plan tile supplies expert and token indices. [GATHER: serial] Plan and token indices resolve inside the CTA before the dependent input gathers and are reused across its K blocks. The seed amortizes the dependency over the tile reduction and concurrent CTAs.
- Cost: Hold row/index metadata and the FP32 tile sum across the K loop. The current block's FP8 partial becomes dead after FP32 scale promotion. Mask invalid rows and skip capacity-only tiles.
- Depends on: ⇐ D0.1 D0.2.

#### D0.4 SwiGLU and activation handoff [VERIFY: correctness]

- Action: Adopt the seed's FP32 SwiGLU and residual E4M3 expansion with a shared scale per activation row and quantization block.
- Purpose: Preserve the precision of the nonlinear boundary while supplying FP8 block operands to the down projection.
- Trigger condition: The up projection has published compact gate/up rows for the plan's live-row count.
- Cost: The gate/up tensor is read from global memory. The activation handoff writes the component planes within each K block and scales indexed by block then compact row. Residual work is local to the activation tile.
- Depends on: ⇐ D0.1 D0.2 D0.3.

#### D0.5 Down projection and token sum [VERIFY: correctness]

- Action: Adopt the seed's block-scaled down projection over the activation planes and mixture-weighted FP32 scatter sum followed by the BF16 destination store.
- Purpose: Accumulate only live local-expert contributions, with one output rounding after the per-token sum.
- Trigger condition: The plan and activation handoff are visible and the token accumulator has been cleared. [GATHER: serial] Expert and row addresses resolve from the live tile directory before operand loads. The token map and mixture drive the scatter and their tile-level cost is amortized over the reduction.
- Cost: Hold the output tile sum, current block partial and its operand group only as their lifetimes require. Apply the block scales after the component dots consume the block. Mixture-weighted atomics may contend when local experts share a token.
- Depends on: ⇐ D0.1 D0.2 D0.4.

#### M0 resource-topology contract

- Intermediate consumption-path ledger [ESTIMATE, seed source]: No direct MMA-to-MMA accumulator operand alias. The up accumulator is in compact expert-row × channel order and is consumed by SwiGLU through a global FP32 tensor. The down dot consumes the separately formed global E4M3 activation in route-row × K order, with the operand order swapped in the sparse specialization. The final FP32 sum is consumed by the BF16 store. A probe that finds an extra live route, a missing component or different block-scale ownership falsifies the handoff.
- Exchange inventory [ESTIMATE, seed source]: The named cross-kernel buffers are global. Compiler-managed projection operand staging belongs to the current K block and any prefetched blocks. Check compiled resources against §0. The seed source defines no separate shared-memory intermediate exchange.
- Issue and live sets [ESTIMATE, seed source]: [SYNC: none] and [PHASE: none] for the projection CTAs. Triton schedules the operands for the same CTA that consumes them. Log the generated issue and wait relation with projection metadata. A consumer must see the operands for its own scale block, and a stage slot can be reused after its last dot. The persistent FP32 tile sum and route metadata span the reduction. The current partial expires after scale promotion. Operands outside the current block may live only as part of its configured lookahead. Diagnose excess live resources or spills before increasing depth.

#### D0.6 Seed projection schedule and live-set contract [VERIFY: correctness]

- Action: Record the paired issue order and live-set contract below on the adopted seed, using the SM100 build as the schedule and resource reference. Let `k` denote the scale block the CTA consumes in the current loop iteration.
- Purpose: Give the M0 projection baseline a tile-specific dependency and register budget before D1.1 tests additional sparse lookahead.
- Trigger condition: Both seed projections lower and launch. Capture a seed probe verdict during M0 before starting D1.1. The board reference supplies the device-span baseline and its projection schedule and live-range bill are unavailable. [MEASURED, seed probe rsi-projection-seed.d8BWnqcy] The seed loop exposes `tl.range(..., num_stages=STAGES)` and the selected values are in Worked Example. Compiled TTGIR identifies the wait's operand group and the seed disassembly establishes final issue order. [EXPR: A=tl.range(..., num_stages=STAGES); B=CompiledKernel.asm["ttgir"]; C=->]
- Cost: Use the corresponding non-accumulator GPR cap for each segment in Worked Example and the §0 B200 limits for allocation and residency. After the last FP8 unpack for a fragment, release its packed source. After scale promotion consumes a partial fragment, carry only the updated FP32 sum to the next block. If the probe exceeds a cap or finds spills, first shorten dead operand and partial lifetimes, then rematerialize cheap row masks or address offsets. If either check still fails, report the segment and the excess to meta as a falsification of the seed contract. The seed depths and wait immediates document the baseline. D1.1 prices its own lookahead footprint.
- Depends on: ⇐ D0.3 D0.5.

| Segment | Seed issue order, wait target and overlap [MEASURED, seed probe rsi-projection-seed.d8BWnqcy] | Coexisting seed fragments [MEASURED, same probe] |
| --- | --- | --- |
| Prologue | Both resolve route metadata before operand supply. Sparse starts with zero K blocks pre-warmed. Direct and long enqueue the first two K blocks before entering the loop, issuing weight, weight scale, activation plane(s), then row scale for each block. | Route indices, row validity, operand addresses and FP32 running-sum initialization. Direct and long also hold the first two staged FP8 operand and scale groups in shared memory. |
| Supply | Sparse loads and stages block `k`'s FP8 operands in the same iteration, with the weight scale loaded for that block. The staging rendezvous covers block `k` before its first MMA. Direct and long wait for the async operand and scale copies of block `k`, issued in the prologue for the first two iterations and two iterations earlier thereafter. The wait permits block `k+1`'s copy groups to remain pending. | Running FP32 sum, route/address state and masks. Sparse holds current FP8 weight and activation fragments in staging. Direct and long hold current packed FP8 fragments, initial FP16 unpacked fragments and the other shared-memory slot for the next block. |
| Dot and refill | Sparse issues and commits the current block's up MMA or the down component MMAs in order. Each completion wait targets the just-issued chain for that component of block `k`. Down reads and writes the partial between components, waiting for the TMEM read and write of that same partial before the next component. Down overlaps row-scale mask preparation with the final chain. Up reaches its completion wait before scale preparation. Both serialize FP8 supply for the next block until after the current block is promoted. Direct and long interleave the refill of block `k+2` with block `k`'s FP16 MMA instructions. Each MMA consumes converted operands from block `k`. The dot dependencies use register scoreboarding. | Running FP32 sum, current block partial, route/address state and masks. Sparse keeps the current shared FP8 weight and activation planes and holds intermediate down partials in TMEM or in transfer registers. Direct and long keep the current packed and unpacked operand fragments as needed, current scales as loaded, refill addresses and the two shared slots as their ownership advances. |
| Scale promotion | Sparse completes the final MMA for block `k` and waits on its TMEM readback before that partial feeds the scale update. Row-scale loads and the FP32 update follow completion. Direct and long begin scale updates for finished subfragments of `k` while later subfragments of `k` still issue MMA. The up refill can continue through promotion. | Running sum, remaining current-block partial, current row and weight scales and their addressing state. Direct and long may still hold unpacked operands for unfinished subfragments and shared lookahead groups. |
| Epilogue | Direct and long drain outstanding copy groups at loop exit. Up stores the promoted sum. Down loads the mixture and scatters the weighted sum. | Final FP32 sum, row or token indices, output addresses and masks. Down also holds mixture weights and weighted scatter values. |

### M0-gate

- [ ] Whole-machine smoke certificate [VERIFY: correctness]. Run the existing destination-passing entry through every dispatch regime at the real workload shapes and record the passing GPU job that lowers and launches every kernel. Submit the gate as its own row.
- [ ] Full correctness [VERIFY: correctness]. Pass the unmodified card across the full group, including the output ABI and input-dependent dataflow. Check zero-route output and route-to-token continuity in the probe.
- [ ] Mechanism-verification line [VERIFY: correctness]. Use a GPU route/plan and handoff probe as the observable substitute for `stall_long_sb`, which has no card reference reading. Live tile coverage and token/row gathers must match the independently computed map exactly, with no missing, duplicated or out-of-range live task. Check that block-scale indexing survives the activation handoff and record projection launch and resource metadata against the Worked Example and §0. [ESTIMATE, seed ABI and B200 limits]

- [ ] Mechanism-verification line [VERIFY: correctness]. Record a GPU probe verdict for D0.6 on the adopted seed. Check the compiled tile and component wait targets, pre-warm, overlap or serialization, and segment caps against the seed readings in Worked Example. Check for zero spills and §0 resource fit. A wait that drains the direct/long lookahead at each iteration, a sparse read before its own chain completes, or an over-budget segment fails this line. [MEASURED, seed probe rsi-projection-seed.d8BWnqcy]

### M1 — sparse down-projection operand overlap

#### D1.1 Sparse down-projection pipeline depth

- Action: Isolate the sparse down-projection loop depth as the single changed parameter and try the candidate depths in Worked Example on the verified seed.
- Purpose: [ESTIMATE] Increase overlap between next-block FP8 operand loads and current-block dot work on B200. This targets a load-to-use gap distinct from the long-sequence scheduling trial already pending in `prior/B200_CAMPAIGN.json`.
- Trigger condition: M0 passes and the candidate keeps one supply stage at the same scale-block granularity consumed by the current block's dot chain. Use one paired probe on representative sparse seed and candidate specializations. [EXPR: A=tl.range(..., num_stages=STAGES); B=CompiledKernel.asm["ttgir"] | none(no pipelined loop footprint in the compiled artifact); C=->] Print A and its compiled specialization value from the job. For B, use the same job or a recorded PROBE PASS to establish the generated loop's lookahead and current-block wait target. Record both readings as [MEASURED] with job IDs before considering a toolchain-limit ruling.
- Cost: Each extra lookahead slot can add shared memory, operand liveness and synchronization. Apply the B200 bounds in Worked Example using SM100 allocation metadata, and record spill and residency for each candidate. Mark overlap unproven if the compiler collapses the requested depth or fails to advance a later block's load ahead of current-block consumption. Official full-coverage B200 SOL adjudicates benefit.
- Depends on: ⇐ D0.1 D0.5.

### M1-gate

- [ ] Full correctness [VERIFY: correctness]. Use a distinct student commit for each viable depth on the same seed. Pass the unchanged full card locally, including unaffected regimes, and verify the exported specialization compiles for SM100 within the resource budget.
- [ ] Mechanism-verification line [VERIFY: correctness]. Require a GPU probe verdict from the compiled schedule showing future K-block operands issued before the current block's last dot or completion wait, with the consumer's operand-ready dependency still bound to its own scale block. Report seed and candidate lookahead and compiled SM100 resource usage. [ESTIMATE, loop granularity and seed starting depth] Expect at least one additional live lookahead block over the single-stage seed.
- [ ] Performance. Record full-group device span against the card target in §0 when the matching B200 reading arrives. The relaxed health line is `T_device ≤ T_b` on that same window [MEASURED, card architecture baseline]. It catches regression to baseline-scale latency and allows an incremental improvement short of the final target. Hand off each correct, resource-safe trial that realizes the mechanism to the coordinator for official B200 evaluation. Keep the strongest confirmed artifact available while evaluations run. Equal or lower SOL at full coverage falsifies the projected campaign gain for that depth. A coverage failure disqualifies the candidate.

## 4. Known dead ends

- No student trajectory was recorded before the missing milestone stopped iteration zero. The pending long-sequence projection submission has an open verdict.

## 5. Global correctness / performance gate

- [ESTIMATE, exact harness settings] The SOL-ExecBench card checks output shape, BF16 dtype, finiteness and the zero-output sanity rule. In each round and each workload, at least 99% of output elements must meet `|actual − reference| ≤ 0.01 + 0.01·|reference|`. The harness uses seed 200 and 10 rounds and owns the input generation and integrity checks.
- [MEASURED, board and campaign records] Judge progress on full-workload B200 SOL and the full-group CUPTI device-span geometric mean. Use §0 for the final target and reserve local readings for correctness and diagnostics.
- For each gate line use PASS, DEFERRED, INFEASIBLE or N/A. PASS records one line with [MEASURED, job] evidence. A DEFERRED line requires a same-envelope reference that meets it, measured nonresponse to the local levers with an explanation and a named receiving mechanism whose test could falsify it. Correctness and structural completion are mandatory. Handle INFEASIBLE under §6. Remove an N/A line when structural inapplicability is first discovered at runtime. Close each outstanding deferral at the final structural gate.

## 6. Rules

- Delivery granularity is free within dependency order. Before first correctness PASS, build commits are NEUTRAL and local contract probes provide the build checks. Submit each gate as a separate ledger row. After green use the same-tree reading when the driver supports it. Read each gate's mechanism verdict alongside performance before closing it.
- Record one evidence-backed reading per measured commit. Bundle records join decision IDs with `+` and identify their shared tile, staging and resource budgets. Apply the driver's watermark and noise rules to independent changes in the relevant evaluation. Give a reverted bundle one combined entry and use unbundling for member attribution.
- Mount high-risk runtime mechanisms individually with smoke coverage. If the same bundle fails whole-machine twice in a row, unbundle it. Any temporary conservative form must be logged with `[PLACEHOLDER: decision → real form]`, and its restoration with `[RESTORED: decision]`. Clear the ledger before gate acceptance.
- Use [MEASURED] for recorded results and [ESTIMATE] for source-derived expectations or analytic bounds, with their provenance. For a failing or unsupported gate give a metric-by-metric reference comparison. INFEASIBLE is an evidence-backed diagnosis through the meta driver when reachability is BLOCKED and the optimistic floor clears the policy margin. The present run has no measured floor.
- Read the current workspace kernel, card, listed prior material and hardware KB. Use prior code only under a permitting license. Oracle bodies, restricted reference source locations and equivalent cross-branch implementations are forbidden. Public sources may inform descriptions in original words. Copying public or restricted implementation code into the milestone, KB or a probe voids the delivery. Preserve the frozen harness and timing boundary.

### Tightness rules from the template, section B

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

- [ESTIMATE, card dimensions and exact workload specification] The 19 workloads `wl0`–`wl18` have token counts `7, 1, 32, 80, 901, 16, 15, 14, 14107, 11948, 62, 59, 58, 57, 56, 55, 54, 53, 52` in card order. There are 256 global experts, 32 local experts, 8 groups, top 2 scores per group, 4 retained groups and 8 selected experts. The normalization epsilon is `1e-20`. Hidden width is 7168, intermediate width is 2048, up-projection width is 4096 and the FP8 quantization block is 128.
- [ESTIMATE, checked-in seed `kernel.py`] Both projections use 128 output columns and a 128-channel scale block. Sparse `T ≤ 80` uses 16 routed rows per projection CTA, 1 starting stage, 4 warps and swapped dot operand order, with 4 rows per activation CTA. Direct `80 < T < 2048` uses 32 projection rows, 3 starting stages, 4 warps and 4 activation rows. Long `T ≥ 2048` uses the direct projection settings and 8 activation rows with `8 × effective_sms` activation CTAs. The route-plan launch uses 1 warp per CTA.
- [ESTIMATE, checked-in seed `kernel.py`] Global live-row capacity is `8T`, route slot capacity is `T` per expert, and directory capacity is `ceil(8T / projection_rows) + 32`. The FP32 gate/up handoff has width 4096. The SwiGLU handoff uses 3 E4M3 components per 128-wide block, arranged as 384 consecutive entries with one FP32 scale for the block and row. The E4M3 magnitude cap is 448 and the activation scale floor is `1e-30`. The FP32 token sum has width 7168.
- [ESTIMATE, sparse per-stage raw footprint] Try depth 2 first and qualify depth 3 as a separate variant if resources permit. Depth 1 is the seed control. One weight tile plus 3 activation tiles contains `128 × 128 + 3 × 16 × 128 = 22 KiB` of raw FP8 operands per stage. Depths 2 and 3 therefore account for 44 and 66 KiB before padding, layout and other resources. Use actual compiled totals. Prefer 2 resident CTAs or more when the seed achieves that bound. For a 2-CTA target the per-CTA ceilings are 114 KiB shared memory, 32,768 allocated registers and 256 TMEM columns, with 128 threads per CTA. Require the §0 hard limits, flag any reduction relative to the seed, and rule out a depth that adds spills or falls below `min(seed effective residency, 2)` resident CTAs per SM. The paired comparison must identify the limiting resource and whether extra lookahead was generated.
- [MEASURED, `prior/B200_CAMPAIGN.json`] Submission 106686 is the full-coverage control. Submission 107613 is pending for persistent long-sequence projections. Compare this sparse-only trial against the control using the official card, with sparse workload results for attribution and the full group for SOL.

### D0.6 projection schedule and live-set readings

- [MEASURED, seed probe rsi-projection-seed.d8BWnqcy] Seed `kernel.py` SHA-256 `74989d7b871da2f56140eefa81153d42f9c1f3ee01f9316dfca995ebcc244231` (official submission 106686). Triton 3.6.0 ran both projections at the card shapes of `wl0`, `wl4` and `wl9` on SM103 with synthetic inputs and exact analytic BF16 outputs. Matching specializations were cross-compiled for SM100 with zero stack and local bytes. The direct and long SM100 cubins matched byte for byte per projection. Issue positions and liveness below come from those SM100 cubins and wait ownership comes from their TTGIR. The board-reference schedule is unavailable.
- [MEASURED, same seed probe] The stage values passed to the loop were 1 for sparse and 3 for direct and long. Sparse up has one MMA completion wait per block. Sparse down has three with two partial read/write transfers between them. The direct/long steady copy waits are `DEPBAR.LE SB0, 0x4` up and `DEPBAR.LE SB0, 0x6` down, preserving one newer block's copy groups. The exit wait uses `0x0`. The observed Triton shared-memory allocations are 18,440/22,536 bytes for sparse up/down and 41,224/57,608 bytes for direct and long up/down. Sparse allocates 32/64 TMEM columns for up/down and direct and long allocate zero.
- [MEASURED, same seed probe] Each cap is an upper bound in live 32-bit general-register words per thread. Count the peak over the segment and exclude traced FP32 running-sum and dot-partial words where identified. The prologue and epilogue use conservative total-live bounds. Count the sparse completion retry paths in Dot and refill. The direct/long down liveness read used a disassembly-only metadata workaround for `nvdisasm` 13.2.78 at its register-count boundary. The decoded instructions were checked against the original SM100 cubin.

| Segment | Sparse up | Sparse down | Direct/long up | Direct/long down |
| --- | ---: | ---: | ---: | ---: |
| Prologue | 89 | 81 | 82 | 115 |
| Supply | 110 | 99 | 95 | 118 |
| Dot and refill | 73 | 77 | 102 | 188 |
| Scale promotion | 107 | 110 | 81 | 78 |
| Epilogue | 63 | 63 | 50 | 64 |
