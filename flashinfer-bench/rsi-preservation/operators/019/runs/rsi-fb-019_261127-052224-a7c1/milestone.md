# rsi-fb-019 milestone

## 0. Problem statement and target

- **Operator** — Causal paged multi-head latent attention (MLA) prefill over ragged query and KV sequences. The caller supplies the page table and both output destinations.
- **Scope** — The immutable workload group in `eval/leaderboard/problem.json`. The Worked Example gives the fixed dimensions and a launch check for each entry path.
- **Reference and judge** — The frozen SOL-ExecBench card labels the board's `T_b` scoring baseline as the architecture timing reference. `[MEASURED, frozen B200 board archive, arch_baseline.json]` Its group device geomean is **1.9569179874062397 ms** in the CUPTI kernel-span window. The card embeds the eager FP32 definition for correctness. Use `eval/bench.py` for the judge and `eval/ncu_run.py` for the workload-defined NCU entry point. The board archive supplies timing. The GB300 seed preflight supplies local launch data.
- **Hardware** — `[MEASURED, prior/HARDWARE.md and job 1795757104]` Development uses GB300 (`sm103`, 152 SMs), with locked 1500 MHz graphics and 3996 MHz memory clocks. Official grading uses B200 (`sm100`/`sm100a`, 148 SMs). The hardware profiles list 8 TB/s peak HBM bandwidth on both. Build portable Triton source for the queried device. The local stock Triton SM100 cross-check and official fbtriton B200 validation establish different levels of compatibility.
- **Target basis** — The run sets an explicit device-window threshold in `task/task.toml` and the governor ledger. Use the frozen card's group geomean for comparison to that threshold.

target_ms: 0.0011783232
target_window: device

## 1. Problem contract (Math Spec)

Entry point `run(q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)` writes the caller's destinations in place.

| Tensor | Shape and dtype |
| --- | --- |
| `q_nope`, `q_pe` | `[total_q, heads, ckv_dim]`, `[total_q, heads, kpe_dim]`, BF16 |
| `ckv_cache`, `kpe_cache` | `[num_pages, page_size, ckv_dim]`, `[num_pages, page_size, kpe_dim]`, BF16 |
| `qo_indptr`, `kv_indptr` | `[batch + 1]`, int32 CSR offsets |
| `kv_indices` | `[num_kv_indices]`, int32 physical page IDs in logical KV order |
| `sm_scale` | FP32 scalar |
| `output`, `lse` | `[total_q, heads, ckv_dim]` BF16 and `[total_q, heads]` FP32 |

- For sequence `b`, let `Q` and `K` be the lengths from its query and KV offset pairs. For a sequence-local query `i`, visible KV positions satisfy `0 ≤ j < K` and `j ≤ K − Q + i`. Resolve each visible `j` via `kv_indices[kv_indptr[b] + j]`.
- For each head, let `s_j = sm_scale × (dot(q_nope, ckv_j) + dot(q_pe, kpe_j))`. The visible weights are `exp(s_j) / Σ exp(s_j)`. The output is their weighted sum of `ckv_j`, rounded to BF16. `lse = ln(Σ exp(s_j)) / ln(2)` is stored in FP32.
- A sequence with no KV entries produces zero output and negative-infinity LSE. A sequence with no queries writes no rows. On the frozen group every nonempty query row has a visible key.

## 2. Decision DAG + phase order

| Phase | Entry decision | Closing row |
| --- | --- | --- |
| M0 — First runnable architecture | `D0.1` — Qualify the supplied Triton paged-prefill architecture | `M0-gate` |

- **Input evidence** — The run stopped at iteration zero with an empty student ledger. `[MEASURED, job 1795757104]` The locked GB300 preflight launched the seed's representative `_prefill` specialization. The official reference archive has an empty NCU table, so the launch predicates below use the seed's local footprint and the seed-derived path counts.

## 3. Decision details

### D0.1 Qualify the supplied Triton paged-prefill architecture

- **Action** — Use the existing `kernel.py` as the destination-passing Triton foundation and qualify its direct, tiled, and partition-and-merge paths against the frozen card.
- **Purpose** — Establish a runnable checkpoint with ragged sequence ownership, causal page addressing, and both outputs in the frozen ABI.
- **Trigger condition** — At iteration zero, once the frozen card and checked-in seed are available and the ledger has no M0 delivery.
- **Cost** — Tiled programs retain query fragments and FP32 row state while streaming KV tiles. The partitioned path adds an FP32 partial output vector and FP32 log2 LSE per query/head/partition plus a merge launch. Its partial-state footprint scales with query rows × partitions × (CKV width + one statistic).
- **Depends on** — No upstream decision. Prerequisites are the card's destination-passing ABI, input fixtures, and the checked-in Triton entry point.

**Topology contract** `[VERIFY: correctness]`

| Item | Decision and verification basis |
| --- | --- |
| Ownership and split | The direct path owns one query/head per program. The tiled path owns query tiles within one sequence and packs their heads on the row axis. The partitioned path adds a KV-partition axis, with an independent merge per query/head. The Worked Example records the seed's launch parameters. |
| Dataflow and precision | Use the same gathered CKV tile for content scores and values, plus the KPE tile for position scores. Keep running max, sum, and output accumulation in FP32 across tiles. The seed converts probabilities to BF16 for the value contraction. Keep the base-2 statistics domain in the partial ABI and combine normalized partials by their relative LSE weights. Empty partitions carry zero partial output and negative-infinity LSE. |
| Intermediate consumption path | Masking, max-shifted exponentiation, and BF16 conversion transform the score accumulator before the value contraction. The MMA-to-MMA direct-alias ledger is empty because the value operand is the transformed weight tile. The Triton compiler owns its intra-program staging and register allocation. The explicitly managed shared-memory exchange inventory is empty. The two partial tensors are global memory owned by the producer and read by the merge. |
| Orchestration | `[SYNC: none]` Cooperative Triton programs use compiler-managed synchronization with no separately assigned producer role. `[GATHER: serial]` Within the current tile, page IDs resolve before their dependent CKV/KPE loads. Independent rows and CTAs provide the available latency overlap `[ESTIMATE]`. `[PHASE: none]` The seed defines no staggered consumer warpgroups. |

**Local build self-check** `[VERIFY: correctness]`

- Submit a GPU probe through the driver's `PROBE_REQUEST` path on the actual `kernel.py::run`. Use a small ragged fixture with distinct, permuted physical pages and a nonzero prefix. Compare both destinations with the frozen definition. Perturb a visible physical page and check that the selected row responds. Perturb a page used only beyond that row's causal frontier and check that the row is unchanged. Emit the probe verdict and comparison error. The probe is a local check under `D0.1`; if the checked-in implementation passes, record the qualified seed as the delivery.

#### M0 Gate — `M0-gate`

- [ ] **Entry prerequisite** — A passing whole-kernel smoke probe on the delivered tree. Call `run` on the real frozen inputs listed under Smoke cases in the Worked Example, synchronize after each call, and record successful lowering and launch for every dispatch path, including the partition producer and merge. Report `PROBE PASS max_diff=n/a` for this launch-only certificate.
- [ ] **Correctness** `[VERIFY: correctness]` — The unmodified card passes both destinations on the complete workload group. For the split path, the delivered tree's outputs must respond to changed inputs. A constant-output flag or bit-identical per-tensor `max_diff` across consecutive failed evals sends the student back to the producer/merge handoff.
- [ ] **Mechanism-verification line** `[VERIFY: ncu-direct]` — Confirm the dispatch footprint by counting compute launches from one `run` using the workload-defined NCU path or a CUDA kernel trace in the smoke probe. `[ESTIMATE, seed launch graph]` The direct and unpartitioned paths each launch one compute kernel and the split path launches two in producer→merge order. `[MEASURED, job 1795757104]` The representative workload used one `_prefill` launch per call with the grid and block recorded in the Worked Example. A missing merge or an extra materialization launch fails this line even when the output matches.
- [ ] **Indirect-feed mechanism-verification line** `[VERIFY: ncu-direct]` — With the workload-defined NCU path on locked GB300, check the representative `_prefill` `stall_long_sb` against the local seed band. `[MEASURED, job 1795757104]` The maximum seed reading of `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio` was 3.49. `[ESTIMATE, seed preflight maximum × 1.25]` Require at most 4.3625 on the same shape and metric. Attribute a miss to the index→load path before closing. This local sanity bound catches an elongated page-load chain and allows the seed's in-tile address dependency. Use the launch trace for dispatch conformance, including when the profiler metric is structurally unavailable at runtime.

**Gate rulings**

| State | Record or action |
| --- | --- |
| PASS | Record the mechanism, observed value, and `[MEASURED, job N]` on one line. |
| DEFERRED | Requires all three conditions. The reference meets the line in the same resource envelope, measured local attempts show the metric does not respond and explain why, and a named later gate owns a falsifiable receiving mechanism. The current graph ends at M0. Close every applicable line here or give a final INFEASIBLE ruling. |
| INFEASIBLE | Give the Rules-section counter-proof and metric-by-metric reference comparison. |
| N/A | Remove a line only if structural inapplicability is discovered at runtime. |

The M0 Gate closes on smoke, correctness, and applicable mechanism checks. Submit its row separately from `D0.1`.

## 4. Known dead ends

The student ledger is empty. No kernel decision has been evaluated.

## 5. Global correctness / performance gate

- **Correctness** — Use the frozen SOL-ExecBench rule for `output` and `lse` on every workload and required seed. `[ESTIMATE, configured judge thresholds in eval/leaderboard.py and eval/leaderboard/problem.json]` At least 0.99 of the finite comparisons in each output must satisfy `|actual − ref| ≤ 0.01 + 0.01 × |ref|`. Matching negative infinities are allowed by the card. NaNs, unmatched infinities, and all-zero output against a nonzero reference fail its sanity checks.
- **Performance** — Use `device_median_ms` from `eval/bench.py`, the geometric mean of the per-workload device medians, against the run threshold in §0. The M0 Gate has no absolute latency line. The archived B200 reference is the timing anchor, and official B200 results establish board comparisons.
- **Health criteria** — A launch-count miss indicates wrong dispatch or an extra launch. A long-scoreboard miss on the representative workload calls for checking the measured page-address dependency and load path. A numerical miss calls for checking sequence boundaries, the inclusive causal frontier, CKV page reuse, and the LSE domain.

## 6. Rules

- **Delivery granularity** — Deliver a decision alone or bundle compatible decisions with IDs joined by `+` and record their shared budgets and knobs. Attribute measurements, reverts, and dead ends to the bundle. Build commits use the local probe and are recorded as NEUTRAL when the lineage is pre-green. After green, record one measured reading per commit or reuse a same-tree reading for a notes-only row. File each gate as a separate row. Freeze the signature and topology at M0 closure.
- **Build failure handling** — Smoke-test high-risk runtime mechanisms one at a time as they are mounted. If the same bundle FAILs twice in a row, unbundle it before retrying. Track any temporary conservative mechanism with `[PLACEHOLDER: <decision> → <real form>]` and clear it with `[RESTORED: <decision>]` before submitting the gate.
- **Evidence labels** — Use `[MEASURED, job N]` for job observations and identify the archive for frozen board readings. Mark analytic or configured gate expectations `[ESTIMATE]` with their basis.
- **Provenance and L0** — Allowed inputs are the milestone, current checkout including the pre-existing `kernel.py`, frozen card, run evidence, `prior/` and its license metadata, certified Triton SM100 KB, and public documentation. The prior source manifest lists `submission.py` with an unknown license. Use its architectural facts and the seed already in the checkout. Copy only license-permitted prior code. Use public material for mechanisms in original wording and certify those mechanisms through the KB process. Exclude oracle or sealed reference implementation bodies, private solution branches, and copied online code from milestones, probes, and KB. Reject deliveries that violate the source boundary or edit the frozen judge or clock.
- **INFEASIBLE** — Supply a metric-by-metric reference comparison and an evidence-backed optimized floor for the same window. `[ESTIMATE, template A.6]` The driver stops only on a meta `cause_class: INFEASIBLE` with reachability BLOCKED and `floor_opt > target × 1.20`. A metric the reference reaches with the same resources does not establish infeasibility.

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

- **Fixed workload shapes** `[ESTIMATE, frozen card dimensions]` — The full set is `wl0`–`wl37` in `eval/leaderboard/problem.json` under `group`, including the exact offset/index tensors. All have 16 heads, CKV width 512, KPE width 64, page size 1, and 989669 allocated pages. Offsets and page counts vary by workload.
- **Seed dispatch values** `[ESTIMATE, existing kernel.py starting configuration]` — Evaluate the rows in order. All paths use four warps per block. Stage counts are starting values.

| Path | Dispatch predicate | Tile and starting configuration |
| --- | --- | --- |
| Direct | Total listed KV entries ≤ 16 | One query/head per program, key extent `max(4, next_power_of_two(listed KV entries))` |
| Unpartitioned, small query set | Total queries ≤ 128 and total listed KV entries ≤ 256 | Row tile 16, key tile `min(128, next_power_of_two(listed KV entries))`, one stage |
| Partitioned | Total queries ≤ 128 | Row tile 16, key tile 32, 32 partitions and one stage, followed by the per-query/head merge |
| Unpartitioned, larger query set | Remaining workloads | Row tile 32, key tile 32, two stages |

**Smoke cases** `[ESTIMATE, frozen card shapes and seed dispatch]`

| Workload | Total queries | Batch | Listed KV entries | Path |
| --- | ---: | ---: | ---: | --- |
| `wl6` | 5 | 1 | 7 | Direct |
| `wl0` | 33 | 1 | 34 | Unpartitioned, small query set |
| `wl16` | 22 | 22 | 17759 | Partitioned plus merge, ragged |
| `wl25` | 16384 | 1 | 16387 | Unpartitioned, larger query set |

`[MEASURED, job 1795757104]` The `wl0` seed preflight recorded a `(33, 1, 1)` grid and `(128, 1, 1)` block.
