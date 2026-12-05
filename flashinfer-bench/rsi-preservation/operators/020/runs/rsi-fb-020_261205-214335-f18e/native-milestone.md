# rsi-fb-020 milestone

## 0. Problem statement and target

| Item | Contract and evidence |
|---|---|
| Operator | DeepSeek no-aux grouped routing and local FP8 block-scaled MoE. Sequence length varies across the card. |
| Entry | Positional, destination-passing `run` in the single-file submission. Input order and output are specified in §1. |
| Board reference | [MEASURED] SOL-ExecBench board `T_b`, device geometric mean **4.842529581887931 ms** over the workload group in `arch_baseline.json`. Device basis is `cupti_kernel_span`. |
| Stop target | [ESTIMATE] Configured requirement from `task.toml`, **0.1102790173 ms** in the same device window, about **2.2773%** of the measured board baseline. This is a target, with no current student reading. |
| Equivalence | The card judge uses the mathematical reference in `eval/leaderboard/problem.json` and the per-workload SOL-ExecBench tolerances in §5. |
| Hardware envelope | B200 Blackwell SM100, Triton mode (generated `loop.toml` and `hw_kb/triton/sm100/index.md`). The projection design budgets CTA-local operand tiles and FP32 accumulators. Compiler-selected placement and shared-memory footprint are unmeasured. |

target_ms: 0.1102790173
target_window: device

## 1. Problem contract (Math Spec)

Let `T` be the sequence length, `E` the number of global experts, `L` the
number of local experts, `H` the hidden width, `I` the intermediate width,
`G` the number of groups, `G_k` the kept group count, `K_r` the selected
expert count, and `B` the quantization block width. The first projection has
width `U = 2I`.

- Positional inputs, in order, are `routing_logits` FP32 `[T,E]`,
  `routing_bias` BF16 `[E]`, `hidden_states` FP8 E4M3FN `[T,H]`,
  `hidden_states_scale` FP32 `[H/B,T]`, `gemm1_weights` FP8 E4M3FN
  `[L,U,H]`, `gemm1_weights_scale` FP32 `[L,U/B,H/B]`,
  `gemm2_weights` FP8 E4M3FN `[L,H,I]`, `gemm2_weights_scale` FP32
  `[L,H/B,I/B]`, scalar `local_expert_offset` INT32, and scalar
  `routed_scaling_factor` FP32. Write the following argument, `output`
  BF16 `[T,H]`, in place and return nothing.
- For each token, compute `s_e = sigmoid(logit_e)` and rank by `s_e + bias_e`.
  Rank equal-width contiguous groups by the sum of their leading scores, keeping
  the group and expert counts from the Worked Example. Apply the card's
  top-k behavior at the two selection boundaries. Normalize the **unbiased**
  `s_e` over the global selection using the card's denominator offset, then
  multiply by the routed scaling factor. Local filtering occurs after
  normalization.
- For each selected expert with a valid global ID and a corresponding local
  weight row, dequantize every FP8 element by its associated scale. Use its
  hidden block and token for the activation scale, and its output and reduction
  blocks for the expert weight scales. Compute the first projection
  `X @ W1.T`, split it into `u` and `v`, and compute
  `C = u * SiLU(v)`. Apply the second projection `C @ W2.T` and sum contributions using the
  normalized routing weights. A token with no local contribution has exact
  zero output. The reference computes the local reduction in FP32 and
  converts the completed output to BF16.

## 2. Decision DAG + phase order

**M0 → M0-gate.** Select **D0.1** first. D0.1 → D0.2 → D0.3 → D0.4 →
D0.5 → D0.6. Each node adds a build contract to the same submission.
D0.6 completes the runnable chain. File `M0-gate` as its own row after
all decisions and the whole-machine smoke certificate.

| Evidence | Role |
|---|---|
| `arch_baseline.json`, `loop.toml` | Board timing anchor. NCU counters and reference kernel footprint are absent. |
| `prior/kernel.py`, `prior/SOURCES.json`, `prior/B200_CAMPAIGN.json` | [MEASURED] Archived B200 submission **106686** scored **0.932883** over the full card. The manifest identifies its source snapshot. That snapshot informs the phase split, precision choices and tile starting points. The score is historical context. |
| Run log and diagnosis | No student measurements. NCU preflight failed on the missing `packaging` dependency. The gate uses launch smoke and GPU value probes as observable substitutes. |

## 3. Decision details

### D0.1 Entry and continuity contract [VERIFY: correctness]

- **Action** — Establish the destination-passing entry and the typed, same-stream producer-to-consumer handoffs in the ledger.
- **Purpose** — Fix allocation, initialization, addressing and visibility before filling in the stages.
- **Trigger condition** — First selectable build decision for a fresh lineage.
- **Cost** — Global scratch for route metadata, packed activations and the FP32 output sum. Active-row capacity is bounded by `K_r * T`.
- **Depends on** — None.

**Inter-kernel ledger** [ESTIMATE, design derived from the archived Triton seed].
The wrapper allocates scratch per call, and all producers and consumers are
ordered on the invocation stream.

| Intermediate | Location, shape and type | Producer / initial value | Consumer / access contract |
|---|---|---|---|
| Expert counts and output sum | Global `[L]` INT32 and `[T,H]` FP32 | Clear writes zero every call. | Route increments counts atomically. Down projection adds into the sum atomically. Finish loads the sum and writes the destination. |
| Route lists | Expert-major global `[L,T]` token IDs INT32 and mixing weights FP32 | Route plain stores to unique reserved slots. Unused slots are masked. | Planner consumes the counts. Projections read valid IDs and the down projection reads the paired weights. |
| Row/tile plan | Global INT32 expert row offsets, expert tile offsets, tile owners, and active row and tile totals | Planner plain stores populated metadata. | Projection and activation grids plain load active metadata before indexing routes or workspaces. |
| First projection | Global FP32 packed active rows by `U`, feature-contiguous | First projection plain stores owned live rows. | Activation plain loads the two halves of each live row. |
| Encoded activation and scale | Global packed rows with residual components grouped by reduction block, FP8 E4M3FN, and FP32 scale indexed by block then row | Activation plain stores one common scale and the component payloads. | Down projection plain loads matching components and scales for each live row and reduction block. |

### D0.2 Global routing and local route lists [VERIFY: correctness]

- **Action** — Compute grouped routing once per token and publish unique local expert slots with the globally normalized weights.
- **Purpose** — Group projection work by local expert while preserving the denominator over every selected expert.
- **Trigger condition** — Each live token, including selections wholly outside the local expert interval.
- **Cost** — Per-token selection across the global expert axis and one reservation per retained local assignment.
- **Depends on** — ⇐ D0.1

### D0.3 Active expert work plan [VERIFY: correctness]

- **Action** — Derive packed row offsets and expert-owned projection tiles from the local counts.
- **Purpose** — Bound work and workspace by routed assignments and prevent padding from contributing.
- **Trigger condition** — After route publication, including empty experts and partially populated tail tiles.
- **Cost** — A separate metadata launch and one tile-owner record per active tile. A safe tile-list capacity is `ceil(K_r * T / M) + L` for projection row tile `M`.
- **Depends on** — ⇐ D0.2

### D0.4 First block-scaled projection [VERIFY: correctness]

- **Action** — Assign each projection CTA an expert row tile and an output block and reduce over native scale blocks with FP32 promotion.
- **Purpose** — Reuse the expert weight tile across routed rows and preserve each reduction block's scale before combining partials.
- **Trigger condition** — Each active expert tile and output block. Use the projection regimes in the Worked Example.
- **Cost** — One FP32 running accumulation tile and a block-local partial tile, plus the current operand working set and compiler-managed staging. Global writes contain only live projection rows.
- **Depends on** — ⇐ D0.3

**Projection topology** [ESTIMATE, prior source starting point]. CTA lanes
cooperate on a single output tile. Output and reduction tile widths equal
the native scale-block width. Logical output ownership stays fixed if the
short regime exchanges the physical matrix operand order. Projection metadata
is ready before the reduction. Within each reduction block the operand
slices feed the dot, the finished partial feeds FP32 scale promotion, and
the partial's lifetime ends at promotion. Keep the running accumulation live
across blocks and release operand slices when their dot work retires. In the
down projection, residual components share the current weight tile and feed
one block partial. Stage depth in the Worked Example is an initial setting.
Lowering chooses physical operand placement and the exact MMA atom.

| Segment | Logical live-set budget [ESTIMATE, derived from tile dimensions] |
|---|---|
| Resolve tile | Expert and tile metadata, valid-row mask and at most `M` routed token IDs. |
| Dot and scale | One running `M × B` FP32 tile and one `M × B` FP32 partial. The non-accumulator payload per logical operand stage is one `B × B` FP8 weight tile, one `M × B` FP8 tile per activation component, and the current block scales. |
| Publish | The completed `M × B` tile and its live row metadata. The output write has no remaining reduction-block operands. |

- [SYNC: none] Cross-kernel publication uses stream order and the CTA uses compiler-managed collectives. There are no dedicated producer/consumer roles.
- [GATHER: serial] The projection tile descriptor and the routed token IDs are data-dependent. The CTA resolves these at tile startup, then reuses the resolved row addresses across the reduction blocks. Down projection inputs use affine packed-row addressing after plan resolution, with indirect token addressing for the output scatter. Startup lookup cost is amortized across the block reduction and output columns. There is no inter-tile prefetch requirement.
- [PHASE: none] There is no relationship between staggered consumer warpgroups in this topology.

**Intermediate consumption-path ledger.** There is no direct MMA-accumulator-to-MMA operand handoff. The first projection writes FP32 rows to global memory for an intervening activation transform, which emits a different operand into global memory for the down projection. The contract has no explicitly managed shared-memory intermediate exchange buffer. Compiler-managed operand staging is outside that exchange ledger. An observed direct forwarding path or an extra explicit exchange would falsify this split.

### D0.5 SwiGLU activation ABI [VERIFY: correctness]

- **Action** — Form SwiGLU in FP32 and publish a block-scaled E4M3FN residual expansion with a shared FP32 scale per row and reduction block.
- **Purpose** — Supply FP8 down-projection operands while preserving the activation to higher accuracy than a single rounded FP8 component.
- **Trigger condition** — Each live packed row and intermediate block, including blocks whose values are all zero. Use the direct or persistent row grid from the Worked Example.
- **Cost** — Multiple FP8 components per activation element and a scale per block. Each component represents the residual left by its predecessors, with the component sum reconstructed under the common scale. All-zero blocks require a finite encoding that decodes to zero.
- **Depends on** — ⇐ D0.4

### D0.6 Down projection and destination writeback [VERIFY: correctness]

- **Action** — Project the packed residual expansion, scale each block partial in FP32, and accumulate the weighted result at its original token before the BF16 destination write.
- **Purpose** — Complete the routing-to-output chain with the correct output for overlapping routes and empty local selections.
- **Trigger condition** — After the activation payload is ready. Finish writes every destination element, including elements with no local contributions.
- **Cost** — A dot contribution per component and FP32 atomic contention where multiple local experts contribute to the same token.
- **Depends on** — ⇐ D0.3 ⇐ D0.5

### M0 Gate (`M0-gate`)

- [ ] **Prerequisite — whole-machine smoke certificate.** Obtain a GPU `PROBE PASS` on the delivery tree. Every delivered kernel must lower and complete its launch at real card shapes. Cover each launch regime, including the shortest workloads and both long workloads. This smoke checks launches and synchronization without comparing values.
- [ ] **Card correctness.** [VERIFY: correctness] All scored workloads pass §5 with the destination fully written. Submit this gate as a separate whole-machine row.
- [ ] **Mechanism-verification line — routing and continuity.** [VERIFY: correctness] Obtain a GPU probe verdict from the delivered route/plan and output path. With distinct, non-tied scores, compare the actual live `(expert, token, weight)` tuples against the card math. Require exact memberships and counts, correct global normalization at FP32 accuracy, and no extra live rows. Change only routing so a token moves from a nonzero local contribution to an entirely nonlocal selection. Its output must match the card reference on the local case and become exactly zero on the nonlocal case. This checks indirect row feed, use of the routing metadata and clearing on repeated calls. The current run has no `stall_long_sb` reference band. The value probe is the acceptance evidence for this data path.
- [ ] **Architecture conformance — plan, block and activation handoffs.** [VERIFY: correctness] On GPU, check that live tile owners cover each routed row exactly once per output block, including a partial tile and an empty expert. Compare the delivered first projection with the card math for distinct non-unit scales in adjacent blocks. Check that the packed activation decodes to the SwiGLU value for a known nonzero test block within its final component's rounding error plus FP32 rounding, and decodes exactly for a zero block. Verify the down projection consumes the encoded components and mixes contributions into the expected token destination. Record actual producer buffers or their decoded values in the probe result.
- [ ] **Timing report.** [MEASURED, board] Record the student device geometric mean on the same workload group and its ratio to the §0 board anchor when the eval produces it. M0 acceptance is based on smoke, correctness and architecture conformance.

**Gate ruling**

| State | Ruling |
|---|---|
| PASS | Record one line with the passing evidence. The end-to-end pass and the mechanism probe both have to pass to close M0. |
| DEFERRED | Applies to an eligible performance line only when measured reference evidence meets it within the same envelope, measured local levers fail to move it with a mechanism explanation, and a receiving milestone is named. M0 has no eligible performance line. |
| INFEASIBLE | Apply §6 and submit the comparison and reachability counter-proof through meta diagnosis. |
| N/A | Use only for a structurally inapplicable check, with the reason recorded. The smoke, card correctness and applicable mechanism checks remain required. |

## 4. Known dead ends

No student trajectory rows. The NCU preflight failure is an environment observation.

## 5. Global correctness / performance gate

| Signal | Criterion |
|---|---|
| Numerical equivalence | Use `eval/leaderboard.py` and each workload's tolerance overrides. [ESTIMATE, card specification] SOL defaults are `atol = rtol = 0.01` and matched fraction at least `0.99` for the elementwise bound `abs(actual - ref) ≤ atol + rtol × abs(ref)`. Honor any workload error cap and the finite-output and all-zero sanity checks. |
| Routing and handoffs | Use the M0 GPU probe verdicts. Wrong membership, weights, zero behavior, or unchanged output after the routing change calls for checking the producer/consumer ledger before changing arithmetic. |
| Device timing | Use the scored group geometric mean and the same device window as §0. Record the ratio to the board reference and investigate failed launches or missing per-workload timings before interpreting it. |
| Profiler counters | The run has no compatible NCU readings. Keep stall, occupancy and traffic attribution open pending a working collection path. |

## 6. Rules

- Deliver in phase and dependency order. Pre-green build commits are NEUTRAL. Each compiles and uses a local GPU probe for its contract. Mount any launch-risk mechanisms one at a time and smoke the whole delivery after each mount. Gate rows stand alone.
- After the first correctness PASS, record one whole-machine measurement per delivery. Reuse the reading for an acceptance-only gate row on the same tree. Revert a clear regression beyond noise, subject to the declared companion-group rule. For a bundle, join decision IDs with `+`, record shared budgets and knobs, and attribute the single result to the bundle. An unchanged bundle needs a changed retry precondition.
- If the same bundle FAILs twice in a row, unbundle it. A temporary conservative form must be recorded with `[PLACEHOLDER: ...]`, and its restoration with `[RESTORED: ...]`. Clear the placeholder ledger before the gate accepts.
- Mark each result with its source as `[MEASURED]` and each analytical or starting value as `[ESTIMATE]` with its basis. Keep reference measurements, historical scores and student results distinct.
- Read the milestone, public card definition and harness, the prior manifest and listed priors, applicable `hw_kb/triton/` entries, and authorized public documentation. The listed priors have unknown licence and may be read for their mechanisms. Copying their implementation or copying online code into a submission, milestone, KB or probe is prohibited. Private oracle and sealed reference source paths are forbidden. A copied body or equivalent line-by-line transcription is rejected. Respect the card's dependency and timed-window rules and leave the judge intact.
- Before declaring INFEASIBLE, record a metric-by-metric reference comparison with matching resource and timing envelopes. The meta diagnosis is the stop channel. [ESTIMATE, policy threshold] It requires a BLOCKED reachability proof with `floor_opt > target × 1.20`. A reference that meets the metric with the same resources supplies no counter-proof.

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

| Item | Value and source |
|---|---|
| Card geometry | [ESTIMATE, exact card specification] `E=256, L=32, H=7168, I=2048, U=4096, B=128`. Scale block counts are `H/B=56, I/B=16, U/B=32`. |
| Routing | [ESTIMATE, exact card math] `G=8` groups of 32, group scores sum the top 2, `G_k=4`, `K_r=8`, and the normalization offset is `1e-20`. |
| Scored workload group | [MEASURED, board timing workload set] The **19** sequence lengths in workload order are **7, 1, 32, 80, 901, 16, 15, 14, 14107, 11948, 62, 59, 58, 57, 56, 55, 54, 53, 52**. |
| Projection and activation launch parameters | [ESTIMATE, starting values sourced from the archived prior] For `T ≤ 80`, use projection row tile `M=16`, exchanged physical operand order, 1 pipeline stage, and direct activation row tile 4. For `80 < T < 2048`, use `M=32`, normal operand order, 3 stages, and direct activation row tile 4. For `T ≥ 2048`, keep those projection settings and use a persistent activation grid with row tile 8 and 8 CTAs per available SM. Start both projections with `N=K=B=128` tiles and 4 warps per CTA. |
| Activation encoding and capacity | [ESTIMATE, prior-derived contract] Use 3 E4M3FN residual components and one scale per row and block. Scale normalized peak magnitude to 448 with a scale floor of `1e-30`. Capacity for packed payloads is `8*T` rows. Scratch widths are 4096 FP32 values for the first projection and `3*2048` FP8 values for encoded activation. |
