# rsi-fb-020 milestone

## 0. Problem statement and target

target_ms: 0.1102790173
target_window: device

- **Operator** — Destination-passing DeepSeek grouped routing and local FP8 block-scaled mixture of experts. The frozen card and workload table in Worked Example define the scope.
- **Timing reference** — [MEASURED, SOL-ExecBench board archive via `arch_baseline.json`] B200 `T_b` is 4.842529581887931 ms, the geometric mean of per-workload device spans. The run sets the stop line to the archived `T_SOL` geometric mean, equivalent to dividing `T_b` by approximately 43.9116. Use the configured stop line above. `window.toml` and `eval/bench.py --mode all` define the comparison. The span covers the first through last kernel of each call, including inter-launch gaps.
- **Correctness reference** — the eager definition in `eval/leaderboard/problem.json`, invoked by the frozen card.
- **Mechanism reference** — [MEASURED, job 1795757075] `.jobs/1795757075/log.txt` profiles the supplied starting kernel on locked GB300 using `gpu_entry.sh ncu` and `eval/ncu_run.py`. `kernel.py` has the SHA-256 recorded for `prior/submission.py` in `prior/SOURCES.json`. The profile anchors local footprint and mechanism checks. `arch_baseline.json` supplies the board timing anchor and has an empty NCU record. Automatic NCU collection is disabled in `loop.toml`, so collect the local mechanism reading through the existing NCU mode on the gate tree.
- **Hardware** — [MEASURED, target profile and job 1795757075] Local GB300 is CC 10.3 with 152 SMs and 1500/3996 MHz locked graphics/memory clocks for the archived profile. [ESTIMATE, published peaks in `target/B200.json`] The graded B200 is SM100/SM100a with 148 SMs, 5 PFLOP/s dense FP8 peak and 8 TB/s HBM peak. Query capability and SM count for launch sizing and compile portable source at runtime. The local profile uses stock Triton 3.6.0 with PyTorch 2.10.0. The pinned B200 profile uses fbtriton 3.7.1 with PyTorch 2.9.0. A stock SM100 cross-compile checks compatibility within that toolchain. Official B200 execution establishes graded coverage and score.

## 1. Problem contract (Math Spec)

Let `T` be the token count, `E` the global expert count, `L` the local expert count, `H` the hidden width, `I` the intermediate width and `Q` the scale-block width. The positional interface writes the supplied output buffer.

| Argument | Logical layout in axis order | Dtype |
|---|---|---|
| `routing_logits` | `[T, E]` | FP32 |
| `routing_bias` | `[E]` | BF16 |
| `hidden_states` | `[T, H]` | E4M3FN |
| `hidden_states_scale` | `[H/Q, T]` | FP32 |
| `gemm1_weights` | `[L, 2I, H]` | E4M3FN |
| `gemm1_weights_scale` | `[L, 2I/Q, H/Q]` | FP32 |
| `gemm2_weights` | `[L, H, I]` | E4M3FN |
| `gemm2_weights_scale` | `[L, H/Q, I/Q]` | FP32 |
| `local_expert_offset` | scalar global index of local expert zero | int32 |
| `routed_scaling_factor` | scalar | FP32 |
| `output` | `[T, H]`, preallocated | BF16 |

- **Routing** — For each token let `s = sigmoid(logits)` and `b = s + bias`. Partition the expert axis into contiguous equal groups. Score each group by its highest biased scores, select the groups with highest group scores, then select the highest biased experts among those groups. If `S(t)` is the selected global expert set, each selected expert has weight `routed_scaling_factor * s[t,e] / (sum(s[t,j] for j in S(t)) + epsilon)`. The normalizer includes selected experts on other ranks.
- **Expert transform** — Decode each activation/weight element by multiplying its FP8 value by the FP32 scale of its input block or weight block pair. For local expert `l`, project the decoded token to `[u, v]` using its first weight matrix, take `u * SiLU(v)` elementwise, then project that vector to the hidden width with its second weight matrix.
- **Output** — For each token, sum the down projections of its selected local experts, weighted by their global routing weights, then round to BF16. An empty local selection contributes zero. Check local offset translation, the transposed input-scale axes, the gated half, and the final write on empty rows when diagnosing mismatches.

## 2. Decision DAG + phase order

| Phase | Goal | Required order |
|---|---|---|
| M0 | Establish the full routed expert pipeline and verify the supplied architecture across its launch regimes. | Start with D0.1, then D0.2 → D0.3 → D0.4 → D0.5 → D0.6 → D0.7. Close with the standalone M0-gate after smoke. |

The supplied Triton starting tree is the build base. Check each decision against that tree and reuse work that already satisfies the contract. The gates are evaluated on the delivered lineage. The DAG for this startup repair ends at M0.

## 3. Decision details

### D0.1 Destination-passing data flow [VERIFY: correctness]

- **Action**: Wire the same-stream chain of clear, route, plan, first projection, SwiGLU packing, down projection and destination write through the frozen entry.
- **Purpose**: Establish end-to-end data-flow continuity before refining individual kernels.
- **Trigger condition**: The first M0 delivery, including calls with an empty local selection and consecutive calls with different inputs.
- **Cost**: Separate launches and per-call global workspace. The caller supplies the final BF16 destination.
- **Depends on**: Frozen card and §1.

| Intermediate | Producer and write | Storage, allocator and initial state | Consumer and read |
|---|---|---|---|
| Counts | Clear writes zero, routing increments atomically | Per-call global int32 by local expert, allocated by `run` | Planner and projections load counts |
| Token IDs and mixtures | Route writes unique reserved slots | Per-call global `[L,T]` int32 and FP32, allocated by `run`. Only published slots are live | Projections load token IDs; down projection loads mixture weights |
| Row and tile prefixes, total rows and tiles, tile-to-expert map | Plan writes prefixes, totals and valid tile owners | Per-call global int32, allocated by `run`. Consumers predicate reads by the published extents | Projections load prefixes and map; SwiGLU loads the row total |
| Paired projections | First projection stores valid rows | Per-call global FP32 `[C,2I]` in compact row order, allocated by `run` | SwiGLU loads matching halves |
| Packed activation and scale | SwiGLU stores every logical live block | Per-call global E4M3FN `[C,3I]` and FP32 `[I/Q,C]`, allocated by `run` | Down projection reads live rows, block components and scale |
| Token sum | Clear writes zero, down projection adds weighted tiles atomically | Per-call global FP32 `[T,H]`, allocated by `run` | Destination write loads the completed sum and stores BF16 |

`C` is route capacity. Same-stream launch order publishes each row above across kernels. Ordinary stores and predicated reads suffice for single-writer workspace.

### D0.2 Routing and compact expert plan [VERIFY: correctness]

- **Action**: Build the local expert lists and independent prefix spaces for packed rows and CTA tiles from the global routing decisions.
- **Purpose**: Exclude remote and empty experts and bound all projection work by the actual local route counts.
- **Trigger condition**: Any nonempty token batch, including a batch whose selected experts are all remote.
- **Cost**: Count atomics during routing, prefix work and an upper-bound launch grid. Reserve up to `T` token slots per expert and `C = T * top_k` compact rows across experts.
- **Depends on**: ⇐ D0.1

Build self-check uses a GPU case with separated routing scores, a nonzero rank offset and both local and remote picks. Compare token/weight pairs as sets per expert because atomic slot order can vary. Check exact counts and prefix endpoints and that every live tile has one owner. The source's tie policy uses lower indices to fill cutoff ties. The frozen evaluator decides equivalence on its inputs.

### D0.3 Block-scaled FP8 projections [VERIFY: ncu-direct]

- **Action**: Use native E4M3FN tensor dots for scale-block partials and accumulate each scale-promoted partial in FP32.
- **Purpose**: Keep activations and weights compact on the feed path and preserve the per-block scale boundary in both reductions.
- **Trigger condition**: Every live routed projection tile.
- **Cost**: One FP32 running output tile and an FP32 dot partial at each reduction-block boundary, plus per-row and per-output-block scales.
- **Depends on**: ⇐ D0.2

Keep the running tile CTA-local over the reduction dimension. Accumulate first-projection partials from the supplied activation. In the down projection, combine the packed components under their common scale within each block before adding the scaled result to the running tile. The weight scale spans one output scale block and one reduction scale block.

### D0.4 SwiGLU packing and intermediate consumption [VERIFY: correctness]

- **Action**: Form SwiGLU in FP32 and publish block-scaled E4M3FN with a leading component and two residual components under one row/block scale.
- **Purpose**: Keep the second projection on the FP8 feed path while retaining more precision than a single rounded component.
- **Trigger condition**: Each valid compact row and intermediate scale block after the first projection.
- **Cost**: A row-block scale reduction and three packed component vectors per block, with additional FP8 dots in the down projection.
- **Depends on**: ⇐ D0.3

| MMA-produced value | Producer ownership | Down-projection activation orientation | Consumption ruling and falsification |
|---|---|---|---|
| Paired FP32 projection, transformed and packed by SwiGLU | Compact route rows by projected channels | Compact route rows by reduction channels, or its logical transpose for the weight-first narrow dot | Global exchange through the distinct SwiGLU launch and packed buffer, as in `prior/submission.py`. Check the unpacked sum of components under the stored scale and compare signed down-projection tiles against the GPU reference. A mismatch falsifies the handoff layout/scale contract. |

The explicit inter-MMA shared-memory exchange inventory is empty. The compiler owns any CTA-local staging inside each projection and any reduction scratch in routing or SwiGLU. The NCU footprint measures allocation size. Physical access atoms and wait encodings have no source transcription in this run.

### D0.5 Weighted scatter and final conversion [VERIFY: correctness]

- **Action**: Reduce weighted down-projection contributions into the cleared FP32 token sum, then write the entire destination in BF16.
- **Purpose**: Preserve contributions when multiple experts select the same token and write zero for tokens with no selected local experts.
- **Trigger condition**: Every call with output elements, including a call with zero local routes.
- **Cost**: FP32 atomic contention on shared token rows, FP32 sum workspace and a final conversion traversal.
- **Depends on**: ⇐ D0.1 D0.4

Build self-check covers a token reached by multiple experts, an empty local row and a second call with a changed routing result to expose stale sums.

### D0.6 Expert-tile ownership and indirect feed [VERIFY: ncu-direct]

- **Action**: Assign each projection CTA one planned expert row tile and one output scale block, with weight-first operand orientation for the narrow row tile and activation-first orientation for the wider tile.
- **Purpose**: Limit padding on sparse workloads, reuse weight blocks across the CTA's live rows, and keep tile ownership independent of the order in which routing publishes slots.
- **Trigger condition**: A device-published tile plan is available. Select the row-tile and SwiGLU dispatch regimes by the batch predicate in Worked Example.
- **Cost**: The capacity grid can launch inactive CTAs. Guard out-of-plan tiles and row tails before payload access. Hold the tile owner and route metadata across the reduction.
- **Depends on**: ⇐ D0.2 D0.3 D0.4 D0.5

[GATHER: serial] Projection CTAs resolve the tile owner before expert-dependent metadata and weights. The first projection resolves token IDs before gathering activation rows and scales. The down projection reads its activation by affine compact row and uses the mapped token for its scatter destination. Resolve indices at tile entry and amortize the dependency over all reduction blocks. Tile mapping varies the output-column tile fastest within a row tile. Long SwiGLU uses a grid sized from the queried SM count and strides over live row/block jobs. Other regimes use direct grid dispatch.

### D0.7 Projection issue order and live-set budget [VERIFY: ncu-direct]

- **Action**: Use cooperative Triton CTAs with the compiler-managed dot pipeline and a separate FP32 promotion per scale block.
- **Purpose**: Keep each dot chain within its scale domain and bound the live working set.
- **Trigger condition**: Both projection roles after the dispatch and precision contracts are fixed.
- **Cost**: Input staging and a transient dot fragment alongside the running accumulator. Stage values in Worked Example are starting values and tunable inside the topology through a separately planned decision.
- **Depends on**: ⇐ D0.3 D0.4 D0.6

[SYNC: none] [PHASE: none] The source declares one cooperative CTA per output tile with compiler-managed synchronization. Same-stream launches carry the inter-kernel dependencies. [ESTIMATE, starting source-level schedule] At tile entry retain one owner and one row-map tile. Per reduction block logically retain at most one weight tile and the activation tile's components for that block, one row scale vector, one weight scale and one live FP32 dot partial in addition to the running FP32 tile and addressing state. Dot-chain operands for later blocks may be staged by the compiler within the selected pipeline depth. Promotion of the current block consumes that block's partial and ends its lifetime. The logical consume point waits for the current reduction block's operand chain. Prewarming and overlap of later operand loads are compiler-managed, with zero explicit cross-role prologue beats. If spills appear, first check accidental retention of old components or partials, then check compiler stage resources against the matching footprint. Persistent spills falsify the live-set budget and go to meta with the profile.

### M0 Gate

- [ ] **Entry — whole-machine smoke certificate.** On the delivery tree, use a GPU smoke probe on real inputs from each launch regime in Worked Example. Invoke the full destination-passing chain and synchronize after its last launch so every delivered kernel lowers and completes. Record the job and `PROBE PASS max_diff=n/a`. This checkpoint covers launch completion. Numeric acceptance is recorded on the gate row.
- [ ] **Correctness and data-flow continuity** [VERIFY: correctness]. Pass the frozen card on the entire workload group under §5. Check that changes to routing or expert input can change the resulting destination on a live-route case and that the empty-local case writes zero. A bit-identical `max_diff` across consecutive failed evals sends diagnosis to the intermediate ledger.
- [ ] **Architecture conformance** [VERIFY: ncu-direct]. On the representative workload reproduce the ordered launch roles, CTA sizes and grids in Worked Example. [MEASURED, job 1795757075] The starting profile shows those roles and the two projection footprints. Use the raw trace to distinguish the two projection launches. [MEASURED, job 1795757075] The reference projection local load and store sectors are zero. Require `spill_ld_sectors == 0` and `spill_st_sectors == 0` for both in the matching local profile.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct]. Require `tensor_pct > 0` in both projections [ESTIMATE, tensor activity is necessary for the FP8 dot mechanism]. The local starter's measured ranges are in Worked Example. This catches a projection that has lost tensor execution and allows different utilization. Confirm E4M3 lowering for both projection routes in the compile report.
- [ ] **Indirect-feed mechanism-verification line** [VERIFY: ncu-direct]. Require projection `stall_long_sb` at or below the matched local caps in Worked Example [ESTIMATE, 1.25 times each starting role's measured maximum]. This catches a material rise in scoreboard stalls while allowing ordinary cross-job variation. Rerun the same workload with the same locked local clocks and use raw per-launch readings for the two roles. If the metric becomes structurally unavailable at runtime, use a GPU gather-contract probe for tile-owner selection, indexed rows/scales and valid masks as the observable substitute and record the unavailable NCU reading in the ruling.

Submit `M0-gate` on its own. M0 closes on verified architecture, mechanisms and correctness. §0 is the driver's device-window stop threshold.

| Gate ruling | Required record |
|---|---|
| PASS | One line, `PASS: <criterion> [MEASURED, job N] <reading>`. |
| DEFERRED | After measured misses, show that the reference reaches the metric within the same envelope, that measured local levers do not move it with a mechanism explanation, and name a planned receiving gate with a falsifiable receiving change. Re-establish all three on each hop and give a final ruling at the last gate. This M0-only DAG has no receiving gate. Correctness, structural completion and locally owned metrics are rigid. |
| INFEASIBLE | After measured attempts, compare metric by metric to the reference and use the §6 reachability rule. |
| N/A | Runtime backstop when a prescribed observation proves structurally inapplicable. Remove that line and record the reason. |

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| — | No decision results recorded. Startup reported the missing milestone. | — | — |

## 5. Global correctness / performance gate

- **Correctness** — [MEASURED, frozen card specification in `eval/leaderboard.py` and `eval/leaderboard/problem.json`] For each workload, the SOL evaluator checks 10 rounds with at least 99% of elements per round satisfying `abs(out - ref) ≤ 0.01 + 0.01*abs(ref)`. Shape, BF16 output dtype, finiteness and the evaluator's nonzero-reference sanity and integrity checks are mandatory. Preserve the whole-group verdict.
- **Performance** — Use the frozen card's geometric mean of per-workload CUPTI device spans. Keep all routed compute and per-call workspace initialization inside the declared window. Use the board anchor and target in §0. A local NCU replay and a fallback CUDA-event timing window serve diagnostic purposes.
- **NCU analysis (advisory)** — Low tensor activity sends diagnosis to dot lowering and the per-block promotion path. High `stall_long_sb` with low tensor activity sends diagnosis to tile-owner and token-index dependencies. Nonzero local sectors send diagnosis to the fragment lifetimes and compiler stages. Interpret these signals on the same workload and device; the archived profile covers only the representative workload on GB300.

## 6. Rules

- **Delivery granularity** — Choose one decision or a dependency-respecting bundle. Join bundle IDs with `+` and log shared tile, workspace, register and scheduling budgets. Its verdict and any retry entry apply to the bundle. A failed bundle can be unbundled for attribution. Submit gate rows alone.
- **Build and measurement** — Before first green, sub-steps compile and probe local contracts and are logged NEUTRAL by the driver. After green, use one whole-machine reading per delivery and reuse the reading for an unchanged tree. Label each measured reading with its job and each estimate with its derivation. Retain above-noise regressions only as declared intermediate states of a companion group. The driver settles acceptance at the phase gate.
- **Runtime failure paths** — Smoke after introducing each high-risk launch mechanism individually. If the same bundle fails whole-machine checks twice in a row, unbundle it and use conservative forms temporarily where needed. Log conservative landings with `[PLACEHOLDER: <decision> → <real form>]` and restorations with `[RESTORED: <decision>]`. Clear the placeholder ledger before gate submission.
- **Freeze** — M0 fixes the DPS signature, dataflow and resource topology. Later authorized decisions may tune levers within that topology. Deliver the decisions in the phase order.
- **Source boundary** — Read the supplied starting tree, frozen card, `prior/` with its provenance manifest, permitted run evidence and `hw_kb/triton/sm100/`. Respect the source licence before copying from a prior. The supplied copy lists an unknown licence, so use the provided `kernel.py` as the starting tree. Sealed oracle code, alternate solution branches and externally viewed implementation bodies are outside the disclosure boundary. Use external public material for mechanisms in your own words and certify hardware claims through the KB's GPU probe rules. Reject copies, renamed copies and line-by-line transcriptions of optimized implementation bodies.
- **INFEASIBLE** — Supply a metric-by-metric reference comparison and measured counter-evidence. A driver stop requires meta diagnosis `cause_class: INFEASIBLE`, BLOCKED reachability and `floor_opt > target × 1.20` per the template. The gate record alone carries no stop authority.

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

**Frozen card** [MEASURED, `eval/leaderboard/problem.json` workload manifest and definition]. `E=256`, `L=32`, `H=7168`, `I=2048`, `Q=128`. Routing takes the top two biased scores per group of 32, selects four of eight groups, then selects eight experts overall. The routing denominator adds `1e-20`. The listed workloads supply `routed_scaling_factor=2.5` at runtime.

| Workload | T | Local expert offset | Launch regime |
|---|---:|---:|---|
| wl0 | 7 | 192 | narrow, direct SwiGLU |
| wl1 | 1 | 32 | narrow, direct SwiGLU |
| wl2 | 32 | 32 | narrow, direct SwiGLU |
| wl3 | 80 | 96 | narrow, direct SwiGLU |
| wl4 | 901 | 96 | wide, direct SwiGLU |
| wl5 | 16 | 224 | narrow, direct SwiGLU |
| wl6 | 15 | 32 | narrow, direct SwiGLU |
| wl7 | 14 | 0 | narrow, direct SwiGLU |
| wl8 | 14107 | 32 | wide, persistent SwiGLU |
| wl9 | 11948 | 128 | wide, persistent SwiGLU |
| wl10 | 62 | 96 | narrow, direct SwiGLU |
| wl11 | 59 | 160 | narrow, direct SwiGLU |
| wl12 | 58 | 64 | narrow, direct SwiGLU |
| wl13 | 57 | 96 | narrow, direct SwiGLU |
| wl14 | 56 | 64 | narrow, direct SwiGLU |
| wl15 | 55 | 128 | narrow, direct SwiGLU |
| wl16 | 54 | 128 | narrow, direct SwiGLU |
| wl17 | 53 | 32 | narrow, direct SwiGLU |
| wl18 | 52 | 160 | narrow, direct SwiGLU |

**Starting parameters** [ESTIMATE, values observed in the supplied source, with the narrow launch footprint corroborated by job 1795757075].

| Choice | Value and derivation |
|---|---|
| D0.2 compact capacity | `C=8T`. Tile capacity `ceil(C/M)+L` covers packing plus rounding each expert's tail separately. |
| D0.4 packed layout | Each 128-channel block occupies three contiguous 128-element component vectors per row. The common FP32 scale uses the block maximum magnitude divided by 448 with a positive floor of `1e-30`, as in the starting source. |
| D0.6 projection tiles | `(M,N,K)=(16,128,128)` for `T≤80`, otherwise `(32,128,128)`. Use four warps per projection CTA, four for route and one for plan. The two projection grids have respectively 32 and 56 column tiles per capacity row tile. |
| D0.6 SwiGLU dispatch | Below `T=2048`, direct grid with four rows per CTA. At or above `T=2048`, eight rows per work item and a persistent grid of eight CTAs per queried SM. Both use four warps and 16 channel blocks. |
| D0.7 stage starts | One compiler stage for the narrow projections, three for the wider projections. A pipeline stage advances by one scale-block reduction tile at the source level. |
| Smoke examples | Use `wl0`, `wl4` and `wl8` for narrow/direct, wide/direct and wide/persistent respectively. The gate correctness workload set contains all 19 rows. |

**Local reference footprint** [MEASURED, job 1795757075, `wl0`, first three complete calls]. For `T=7`, capacity is 56 and tile capacity is 36. Observed grid and block dimensions below omit trailing singleton axes.

| Ordered launch role | Grid | Threads per CTA | Dynamic smem in bytes | Tensor active | `stall_long_sb` |
|---|---:|---:|---:|---:|---:|
| Clear | 25 | 128 | 0 | — | — |
| Route | 7 | 128 | 2048 | — | — |
| Plan | 32 | 32 | 0 | — | — |
| First projection | 1152 | 128 | 18440 | 1.57–1.59% | 9.77–9.88 |
| SwiGLU | 14 × 16 | 128 | 16 | — | — |
| Down projection | 2016 | 128 | 22536 | 4.52–4.66% | 7.95–8.43 |
| Destination write | 25 | 128 | 0 | — | — |

[ESTIMATE] Matched-local `stall_long_sb` ceilings are 12.35 for the first projection and 10.54 for the down projection, using the corresponding observed upper reading times 1.25, rounded up to two decimal places. These are local mechanism bands. Graded timing uses the B200 device-window threshold in §0.
