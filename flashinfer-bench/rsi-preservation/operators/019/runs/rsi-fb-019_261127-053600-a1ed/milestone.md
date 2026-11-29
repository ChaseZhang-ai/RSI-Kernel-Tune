# rsi-fb-019 milestone

## 0. Problem statement and target

- **Operator** — batched causal paged Multi-head Latent Attention prefill. Compressed KV serves as both the content key and the value. The destination-passing entry writes the attention output and per-head log-sum-exp.
- **Scope** — the complete frozen workload group in `eval/leaderboard/problem.json`. See Worked Example for its axes and the M0 smoke cases.
- **Reference and window** — `arch_baseline.json` records [MEASURED, board B200] 1.9569179874062397 ms, the geometric mean of the board's scoring baseline `T_b` over the group. The run uses that record as its architecture timing anchor. The card's FP32 definition reference supplies expected values through `eval/leaderboard.py`. The frozen benchmark uses one call per sample with the prescribed cache flush and CUPTI device span. The architecture record has no per-kernel profile. No library timing baseline was supplied.
- **Target provenance** — the configured governor threshold in `student/governor_ledger.jsonl`, in the device window. The board timing above is the measured baseline. The threshold is a run setting.

target_ms: 0.0011783232
target_window: device

- **Hardware** [ESTIMATE, specification bounds from the supplied B200 profile] — target B200 SM100/SM100a, 148 SMs. Use the locked-clock GB300 SM103 runner for correctness, mechanism checks and directional timing. Reserve official SOL comparison for B200 results.
- **Resource ceilings** [ESTIMATE, specification bounds] — shared memory 48 KiB default or 227 KiB opt-in per CTA, 228 KiB per SM, including padding and pipeline buffers. Registers 255 per thread and 65,536 per SM. Limit residency to 64 warps, 2,048 threads and 32 CTAs per SM, with at most 1,024 threads per CTA. Clusters are bounded by 8 CTAs unless explicit SM100 support and opt-in permit up to 16. Respect the 512-column (256 KiB) TMEM budget per SM and its allocation granularity. Allow at most 180,000,000,000 HBM bytes across inputs, outputs, runtime, reference, allocator and native workspaces, with headroom.
- **Scheduling** — when sizing persistent grids, split counts or per-SM workspaces, cap the scheduling SM count at the smaller of the queried count and `FK_TARGET_SMS` when set. Use the queried count when the override is absent. Select the architecture at runtime and keep the exported path compatible with SM100.

## 1. Problem contract (Math Spec)

| Argument | Logical shape and dtype |
|---|---|
| `q_nope`, `q_pe` | `[total_q, heads, content_dim]` and `[total_q, heads, position_dim]`, BF16 |
| `ckv_cache`, `kpe_cache` | `[pages, page_size, content_dim]` and `[pages, page_size, position_dim]`, BF16 |
| `qo_indptr`, `kv_indptr` | Parallel INT32 prefix-offset arrays delimiting each sequence's query rows and logical KV page indices |
| `kv_indices`, `sm_scale` | INT32 logical-to-physical page IDs and the supplied FP32 scalar scale |
| `output`, `lse` | Caller-owned `[total_q, heads, content_dim]` BF16 and `[total_q, heads]` FP32 destinations |

- **Score** — for a query at sequence-local index \(i\) and head \(h\), score each visible logical KV row \(j\) as \(s_j = \mathrm{sm\_scale}\,(q_{c,i,h}\cdot K_{c,j}+q_{p,i,h}\cdot K_{p,j})\), with cache rows addressed by the page list. Both cache tensors are shared across query heads.
- **Causality** — with local query and KV lengths \(L_q\) and \(L_k\), a key is visible when \(0\leq j < L_k\) and \(j\leq L_k-L_q+i\). The upper bound includes the current token.
- **Results** — over visible keys, the output is the normalized exponential-weighted sum of compressed KV values. LSE is \(\log(\sum_j e^{s_j})/\log(2)\), the base-two form required by the card. An empty KV sequence yields zero output and negative-infinite LSE. An all-masked row within a nonempty KV sequence follows the definition's softmax and LSE behavior. A sequence with no queries has no output rows.

## 2. Decision DAG + phase order

- **M0** — establish the card's staged Triton architecture as the runnable foundation. Bind the existing dispatch to a smoke certificate and a separate `M0-gate` row that runs the complete card.
- Prepare `D0.1` → obtain the whole-machine smoke and mechanism certificate → record `D0.1` → certify the tiled schedule and live-set ledger in `D0.2` → submit `M0-gate` separately.

## 3. Decision details

### D0.1 Card entry and paged prefill foundation

- **Action** — use the staged `kernel.py::run` destination-passing entry and deliver its direct, tiled unsplit and split-plus-merge paths with the topology and starting values below. Start the smoke probe on that seed. After probe PASS, record `D0.1` as a verified delivery, with an empty `files_touched` field if the seed needed no source edit. A staged entry alone does not establish the decision or close the gate.
- **Purpose** — establish a correct launch path for short prefixes, enough independent work for sparse queries over long prefixes, and cache-row reuse across query heads and adjacent queries in bulk prefill.
- **Trigger condition** — first entry to the run with the frozen card and a staged Triton seed. The host selects the route from the query-row and page-index tensor sizes using the ordered predicates in Worked Example. Prefix offsets and page IDs stay device inputs.
- **Cost** — direct work rereads cache rows by head. Tiled work retains queries and output accumulators across key tiles. The split route adds global partials and a dependent merge launch. See Worked Example for the workspace and tile payload estimates.
- **Depends on** — none. This is the M0 root.

[VERIFY: correctness] The frozen card checks both outputs and a GPU probe checks the selected launch topology.

- **Algorithm contract** [ESTIMATE, topology transcribed from the staged seed] — direct work owns a query/head pair. Tiled work owns adjacent queries within one sequence, with heads packed in the query-row axis. It streams causal key tiles, gathers compressed and positional cache rows, and reuses compressed rows for the value reduction. Score, softmax statistics and output accumulation use FP32. The tiled value dot uses BF16 probabilities and compressed values. Only the split route writes global partials.
- **Split intermediate ledger** [ESTIMATE, staged seed ABI] — the tiled producer writes a normalized FP32 value vector and an FP32 LSE in the card's log domain for each live query/head/partition. The value buffer is row/partition/content and the LSE buffer is row/partition, with row denoting flattened query/head. The host allocates both buffers uninitialized. The producer overwrites every live slot, including neutral states for empty partitions. The merge reads the same slots after the producer on the same CUDA stream, combines them using the partial LSE weights, and owns the destination writes. A missing partial, wrong partition stride or a merge ahead of its producer falsifies this contract.
- **Hardware topology** [ESTIMATE, staged seed] — use cooperative Triton CTAs with the warp count and tile ownership in Worked Example. Keep the direct reductions in FP32. In tiled work the content and position dots feed the scalar mask and softmax, whose converted probabilities feed the value dot. The score tile dies after conversion and the persistent row state and value accumulator survive to the next tile. The value update depends on the current tile's softmax state. Triton owns operand layouts, staging and synchronization. Check compiled shared memory, registers and spills per specialization against the B200 envelope before timing.
- **Intermediate consumption-path ledger** — the score accumulator is consumed by masking and softmax. The value dot consumes the resulting probability tile in logical query-row/key order. There is no direct MMA-accumulator forwarding or programmer-owned shared-memory exchange buffer in this seed. Record compiler-selected dot-operand movement and scratch in the probe report when observable. An added explicit exchange buffer or an extra global attention-matrix write would change the topology.
- **Orchestration** — [SYNC: none] cooperative ownership without explicit producer/consumer handoff. [PHASE: none] no independently scheduled consumer warpgroups. [GATHER: serial] page IDs are resolved for the current key tile before its two cache gathers. Lanes cooperate across that tile and independent resident CTAs can cover the dependency. The compiled schedule may overlap adjacent tile work. [VERIFY: ncu-direct] Record `stall_long_sb` for gather attribution only if a matched architecture-reference profile becomes available. This run declares `ncu_available = false` and supplies no reference stall band. Use the GPU probe below for the gate.

### D0.2 Tiled prefill issue, waits and live fragments

- **Action** — complete D0.1's tiled prefill contract with the paired schedule and fragment ledger below. On the delivery tree, launch the tiled cases in Worked Example through the locked runner and inspect each compiled specialization. Record the probe certificate under D0.2.
- **Purpose** — preserve the observed interval in which the packed route supplies the next key tile during the current value dot, and bound the live fragments that buy that overlap.
- **Trigger condition** — D0.1 is delivered and M0 is ready to certify the tiled unsplit, split producer and packed paths. Tile indices in this contract are local to the CTA or split partition.
- **Cost** — the packed route carries current value operands while the next KV tile starts filling the shared slot. All tiled routes carry query fragments, row state and the FP32 value accumulator across tile boundaries. Worked Example gives the payload caps and the separate allocation and spill readings.
- **Depends on** — ⇐ D0.1.

[VERIFY: correctness] Use the GPU probe verdict in M0 Gate. The compiled schedules below come from the staged Triton entry. [MEASURED, locked GB300 runner 2026-11-27 06:28:58 UTC, Triton GPU IR and cubin]

| Segment | Issue, wait target and overlap | Coexisting fragments and non-accumulator working-set cap [ESTIMATE, logical byte model in Worked Example] |
|---|---|---|
| Unsplit and split producer, tile supply and score | The loop resolves page IDs and issues KV loads for the current tile in this iteration. The first consumers depend on those page IDs and KV loads. Compiler CTA waits publish or release query staging and current-tile operand layout scratch before use or reuse. Independent issue and address work can occur before consumption in the same iteration. There is no async group, prior-iteration prewarm or measured intertile overlap in these specializations. | Resident queries, current compressed and positional KV and row/index state. Cap `Qb + Kb + I`. |
| Packed prologue and consumer entry | Prewarm the first live tile. At tile `t` entry the copy wait and CTA rendezvous target both KV operands for `t`, issued in the prologue for the first tile and in the previous iteration for later tiles. Before the first wait there is residual CTA setup with no earlier value dot. On subsequent iterations the supply overlaps the preceding tile's value dot and the loop bookkeeping before this wait. | Resident queries, KV for `t` and row/index state. Cap `Qb + Kb + I`. |
| All tiled routes, score to probability | The content and position score chains for `t` use synchronous warp MMA. The scalar mask and softmax depend on their score for `t`. CTA waits for cross-warp reductions and probability staging are for this same tile and precede their dependent reads. These waits have no next-tile copy running in this segment. The BF16 conversion must end the FP32 probability live range once the FP32 row reduction has consumed it. | Queries and current compressed KV, row/index state, score-derived scalar temporaries and the converted BF16 probabilities. Positional KV is dead after its score use. Cap `Qb + Vb + I + 10MN`. |
| All tiled routes, value update and slot reuse | Value MMA for `t` depends on its BF16 probabilities, compressed KV and rescaled value accumulator. In the packed cubin the CTA reuse fence covers the last shared-operand reads for `t`. Copies and commits for `t+1` interleave with the remaining value MMA for `t` using its already fetched operands. The wait for `t+1` occurs on next entry. The other tiled routes begin the next supply in the next loop iteration. | Queries, current compressed-value and BF16 probability fragments and row/index state. Cap `Qb + Vb + I + 2MN`. Add `Kb` for the packed next-tile issue interval, covering the pending next compressed and positional KV payloads. |
| Packed exit drain | The post-loop copy wait drains the guarded group for the would-be next tile, issued in the final iteration, or the guarded prologue group on the zero-trip path. Independent output/index setup can run before the drain. The drained tile has no consumer. | Pending KV slot and row/index state. Cap `Kb + I`. |

- **Candidate and falsification** [ESTIMATE, qualification on the delivery compiler] — preserve the packed wait relation and the current live-set caps on the selected toolchain. If the probe misses, check for a retained FP32 probability tile after conversion, then for duplicate operand or address fragments. Report the route and segment if a cap remains exceeded or overlap disappears. Use the compiled spill readings in Worked Example for attribution.

### M0 Gate

- [ ] **Prerequisite** — obtain a whole-machine smoke certificate on the delivery tree before submitting `M0-gate`. Use `PROBE_REQUEST: notes/m0_smoke.py` through the existing GPU runner. Use `workload_views`, `gen_inputs` and `allocate_outputs` from the frozen harness for the real-shape cases in Worked Example. Call the staged entry and synchronize for every case, then emit `PROBE PASS max_diff=n/a` for launch completion. The gate owns numerical comparisons.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — in the same probe, use the harness's CUDA activity capture (`leaderboard._profile`) for each smoke case in an isolated, synchronized call after warmup, with input and output allocation outside the capture. Require the ordered launch roles and counts in Worked Example. In particular, the split call must show its tiled producer followed by its merge. A direct, unsplit or packed call must show only its expected kernel. Print the observed roles and counts and emit a probe FAIL if any differs. This is a structural probe against the staged dispatch, with no reference NCU signature available.
- [ ] **Tiled schedule mechanism-verification line** [VERIFY: correctness] — require a GPU probe PASS for D0.2 on the delivery tree. Match the packed prologue and back-edge wait operands to their copy groups in compiled Triton GPU IR, and check the guarded exit drain. In the launched cubin, verify that next-tile copies issue after the shared-slot reuse fence, that their commits precede the last MMA of the current value dot, and that the consumer wait precedes the next score. Check the same-iteration dependencies of the other tiled cases. Print the resolved tile relations, observed per-segment fragment families and logical bytes against the caps, and compiled resource and spill metadata. Emit FAIL for a missing overlap or wait relation, an exceeded logical cap, or a compiled resource allocation outside §0. Use static issue order as the observable and report it with the probe verdict.
- [ ] **Correctness and topology** [VERIFY: correctness] — submit `M0-gate` alone. Require the frozen full-group correctness PASS on both destinations, the smoke and mechanism evidence above, and B200-safe compiled resource bounds where metadata is available. Record the timed-window reading against the board anchor for diagnosis. M0 closes on correctness and architecture conformance.

**Gate ruling** — a clean line records `PASS` with its [MEASURED, job] evidence. Remove a line as N/A only when runtime exposes structural inapplicability. DEFERRED requires same-envelope reference reachability, measured nonresponse to local levers with an explanation, and a named later receiving mechanism with a falsification check. Correctness and structural completion are rigid. A timing reading cannot close a failed mechanism check. Resolve each applicable line as PASS or, with the Rules evidence, INFEASIBLE at the last gate. Re-establish the DEFERRED criteria at every hop.

## 4. Known dead ends

No evaluated student tree exists. The iteration-zero exhaustion was a missing entry file, with no kernel failure or rejected optimization observed.

## 5. Global correctness / performance gate

- **Correctness** — use the frozen `eval/leaderboard.py` judge and the complete official workload group. The card resolves its SOL tolerance per workload. The evaluator requires a matched ratio of at least 0.99 under `abs(err) <= 0.01 + 0.01 * abs(ref)` [ESTIMATE, harness specification], with matching negative infinities allowed by the workload overrides. All other sanity checks stay in the harness.
- **Performance** — record the group device-time geometric mean and per-workload readings using the locked runner and device span in §0. The governor judges its configured target in that window. Use official B200 SOL for competitive comparison. The archived public leader in `prior/baseline-b200.json` is [MEASURED, board snapshot] 0.998735 SOL, for context. The current lineage has no B200 result.
- **Health** — investigate launch failures with the smoke cases and bounds first. If the split launch footprint passes but values fail, inspect partial ownership, partition coverage and empty-partition state. For all routes, check the causal frontier, page indirection and LSE domain against §1.

## 6. Rules

- **Delivery** — deliver any number of ready decision steps per commit, naming each ID and shared budgets or knobs for a bundle. Keep the gate row separate. In the build phase sub-step commits are NEUTRAL checkpoints and local probes supply build evidence. After first correctness PASS, measure each changed code tree once and revert clear regressions outside declared companion groups. Gate-only rows may reuse the same tree's KEEP reading under the runner's rules. A failed bundle is evidence about the composite ID. Unbundle for member attribution.
- **Failure handling** — smoke each newly mounted high-risk runtime mechanism on its own before mounting another. If the same bundle FAILs twice in a row, unbundle it before retrying. If a temporary conservative form is needed in that case, record `[PLACEHOLDER: <decision ID> → <real form>]`, restore the real form with `[RESTORED: <decision ID>]`, and clear the placeholder ledger before the gate.
- **Evidence and freeze** — mark measured claims with [MEASURED] and their source or job. Mark analytical expectations and source-derived, untested choices [ESTIMATE] with their basis. Freeze the entry signature and topology at M0 acceptance. The DAG is the construction scope.
- **Anti-plagiarism** — read the current student workspace's `kernel.py`, frozen card and harness, this milestone, permitted `prior/` material and local Triton or hardware KB documentation allowed by the runner. The seed is already staged and matches the prior manifest. Copy code between files only with a permitting license. Reference/recon source trees, other branches, outside copies of this implementation and web code are forbidden. Follow the runner's path and provenance checks. Reject any delivery that copies prohibited implementation content.
- **INFEASIBLE** — require a metric-by-metric comparison and a sourced reachability counter-proof before asking the driver to stop through meta diagnosis. A reference that meets the metric within the same envelope precludes that proof. The driver requires BLOCKED reachability and a floor above 1.20 times the target [ESTIMATE, policy threshold]. Retry limits and stop decisions belong to the driver.

**Tightness rules for performance metric lines**

Performance metric lines may appear in early milestones in a relaxed form as health checks, but
**the comment must state what exactly is being caught and what is let through**. The tightened
version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
DEFERRED or INFEASIBLE. Evidence that the ref meets it with the same resources **does not support**
INFEASIBLE.

Performance relaxation during the rebuild phase is distinguished by companion group, not applied
across the board. **Intermediate commits inside a companion group** (declared in the ledger) are
expected to regress (let through, not refined, with the performance account settled at the group's
end / the milestone gate). An **independent commit outside a group** (whose conceptual gain can
be estimated as positive) that regresses is a red flag of a dubious implementation → refine it
within this step before freezing, rather than letting it through and freezing.
**Boundary** — for a step whose conceptual gain cannot be estimated in magnitude, "rough
implementation" cannot be told apart from "the concept is useless at this shape", so no forced
judgment. A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid /
binary throughout, with no relaxed version and no deferral.

## Worked Example

- **Card** [ESTIMATE, frozen definition and workload metadata] — `019_mla_paged_prefill_causal_h16_ckv512_kpe64_ps1`, all 38 workloads `wl0`–`wl37`. There are 16 query heads, content width 512, positional width 64 and one token per page. All views allocate 989,669 cache pages. Use the individual axes and sparse metadata tensors from `eval/leaderboard/problem.json`.
- **M0 choices** [ESTIMATE, staged `kernel.py`]. Apply the rows in order. `Q` is total query tokens, `K` is total page-list entries, `M` counts packed query/head rows and `N` counts keys. Each kernel uses 4 cooperative warps. The stage counts are launch starting values.

| Dispatch predicate | Tile and launch topology | Real smoke case `(Q, sequences, K)` | Expected ordered kernel roles |
|---|---|---|---|
| `K <= 16` | One query/head per CTA, `N = max(4, next_power_of_2(K))` | `wl6 (5, 1, 7)` | 1 direct reduction |
| `Q <= 128` and `K <= 256` | `M = 16`, `N = min(128, next_power_of_2(K))`, 1 stage | `wl0 (33, 1, 34)` | 1 tiled prefill |
| `Q <= 128` | `M = 16`, `N = 32`, 32 partitions, 1 stage, then merge per query/head | `wl16 (22, 22, 17759)` | 2 kernels, tiled producer then merge |
| Remaining queries | `M = 32`, `N = 32`, 2 stages, sequence-local packing | `wl25 (16384, 1, 16387)` | 1 packed tiled prefill |

- **Resource accounting** [ESTIMATE, seed dimensions and dtype sizes] — the split workspace on `wl16` is `22 × 16 × 32 × (512 + 1) × 4 = 23,113,728 bytes` before allocator overhead. The wide key tile carries `128 × (512 + 64) × 2 = 147,456 bytes` of logical BF16 KV payload. The two-stage packed route carries `2 × 32 × (512 + 64) × 2 = 73,728 bytes` of logical staged KV payload. These payloads describe live-set scale. Use compiler allocation metadata for actual static and dynamic shared memory and occupancy, including the peak FP32 value-accumulator tile of `32 × 512 × 4 = 65,536 bytes` distributed across its compiled fragments. Bound residency by the minimum of the aligned register, shared-memory, TMEM, warp, thread and CTA limits. A compiled allocation outside the B200 envelope falsifies the starting configuration.

- **D0.2 logical byte caps** [ESTIMATE, tile shapes and element widths] — with content width `C` and positional width `P`, count query payload `Qb = 2M(C+P)`, both key payloads `Kb = 2N(C+P)` and compressed values `Vb = 2NC`. Allow `I = 4(12M+4N)+MN` for row and index vectors and a logical mask. The conversion allowance covers up to two FP32 scalar tiles and one BF16 probability tile. Count aliases once and exclude the score and value MMA accumulator fragments. These are per-CTA logical payload caps. Check compiler padding, replicas, address registers and actual staging allocations separately against §0.

| Tiled probe case | `(M,N)` [ESTIMATE, dispatch] | Supply and score / conversion / value and next issue / drain caps in bytes [ESTIMATE] | Shared bytes / compiler spill count [MEASURED, locked GB300 runner 2026-11-27 06:28:58 UTC] |
|---|---|---|---|
| `wl2` unsplit | `(16,32)` | 57,088 / 58,112 / 54,016 / n/a | 83,968 / 0 |
| `wl0` unsplit | `(16,64)` | 94,976 / 97,024 / 88,832 / n/a | 116,736 / 0 |
| `wl3` unsplit | `(16,128)` | 170,752 / 174,848 / 158,464 / n/a | 182,272 / 196 |
| `wl16` split producer | `(16,32)` | 57,088 / 58,112 / 54,016 / n/a | 83,968 / 0 |
| `wl25` packed | `(32,32)` | 76,800 / 82,944 / 111,616 / 39,936 | 75,776 / 8 |

- **Packed schedule witness** [MEASURED, same GB300 capture] — the compiled IR has one shared slot per KV operand, with one tile prewarmed. Its loop-entry and exit waits lower to `DEPBAR.LE SB0, 0x0`. The cubin places next-tile `LDGSTS` and both `LDGDEPBAR` commits between the first and last HMMA instructions of the current value dot. This transcribes static issue order. The wait depth is a compiler reading. The mechanism check follows which tile each wait serves and the work between issue and consumption.
