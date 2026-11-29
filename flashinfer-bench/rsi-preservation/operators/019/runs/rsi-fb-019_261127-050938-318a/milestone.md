# rsi-fb-019 milestone

## 0. Problem statement and target

- Operator family — destination-passing Triton causal paged multi-head latent attention prefill. The frozen workload table and parameter values are in Worked Example.
- Correctness judge — the eager definition in `eval/leaderboard/problem.json`, exercised by `eval/bench.py` under the SOL-ExecBench protocol in `eval/leaderboard.py`.
- Scoring reference — the frozen B200 board baseline \(T_b\), recorded in `arch_baseline.json` as [MEASURED, SOL-ExecBench board snapshot] **1.956918 ms** geometric mean over the complete workload group. The eager judge is untimed. No separate library performance baseline is supplied.
- M0 topology basis — the admitted `kernel.py` and its matching prior seed. Job 1795756187 profiles that seed on GB300 using `eval/ncu_run.py`, with the representative readings in Worked Example. The board baseline has no NCU profile. The GB300 observations apply to M0 structure and local comparison.
- Hardware — the run context specifies GB300 for development (CC 10.3, 152 SMs, graphics/memory clocks locked at 1500/3996 MHz) and B200 for grading (CC 10.0, 148 SMs, SM100/SM100a). Use queried device properties for resource-sensitive launch decisions. Keep the Triton source runtime-compiled and cross-check the actual specializations on SM100. Peak compute and bandwidth readings are unavailable in the supplied run inputs.
- Equivalence judge — geometric mean of the frozen card's single-call, cold-L2 CUPTI kernel spans. Require full-group correctness. The recorded stop threshold is the board reference divided by the run's configured ratio of 1.20 [ESTIMATE from the measured reference and configured ratio].

target_ms: 1.630765
target_window: device

## 1. Problem contract (Math Spec)

Let \(Q\) be total query tokens, \(H\) heads, \(G\) allocated cache pages, \(P\) page size, \(D_c\) compressed width, \(D_e\) positional width, \(B\) sequences and \(K\) page-index entries. The card uses dense row-major tensors and one cache position per page as specified in Worked Example.

| Argument | Shape | Type |
| --- | --- | --- |
| `q_nope`, `q_pe` | `[Q,H,D_c]`, `[Q,H,D_e]` | BF16 |
| `ckv_cache`, `kpe_cache` | `[G,P,D_c]`, `[G,P,D_e]` | BF16 |
| `qo_indptr`, `kv_indptr` | `[B+1]` each | int32 |
| `kv_indices` | `[K]` | int32 |
| `sm_scale` | scalar | float32 |
| `output`, `lse` | `[Q,H,D_c]`, `[Q,H]` | BF16, FP32 |

- Each sequence is defined by consecutive entries in the two indptr arrays. For that sequence let \(q\) be its query length, \(k\) its KV length, and \(i\) a zero-based query position. Valid key positions satisfy \(0 \le j < k\) and \(j \le k-q+i\). Each \(j\) addresses the corresponding cache page through the sequence's `kv_indices` slice.
- For each query and head, the natural-logit score is \(s_j=\mathrm{sm\_scale}\,(\langle q_c,C_j\rangle+\langle q_e,E_j\rangle)\), where \(C_j\) and \(E_j\) are the compressed and positional cache rows. The outputs are \(O=\sum_j e^{s_j}C_j/\sum_j e^{s_j}\), stored in BF16, and \(L=\log_2(\sum_j e^{s_j})\), stored in FP32. Sums are over valid keys. Only the compressed cache contributes values.
- Empty query intervals have no destinations. A sequence with an empty KV interval has zero output and negative-infinite LSE. The eager definition's fully masked row within a nonempty KV interval has negative-infinite LSE and NaN output. The frozen workloads all have a nonempty causal prefix for each query, and the board rejects NaNs.
- The public interface is `run(q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)`. The caller owns the output allocations.

## 2. Decision DAG + phase order

**M0 — Runnable seed architecture and first correctness gate.** The public contract enables shape dispatch and the private partial-state ABI, which in turn fix what each kernel owns and what the GPU must validate.

`D0.1 → D0.2; D0.2 → D0.3 and D0.4; D0.4 → D0.5`. Complete all decisions and then submit `M0-gate` as its own row. M0 is the only phase in this patch.

The local mechanism reference is the seed's representative profile [MEASURED, job 1795756187]. Its matching SM103 compiler artifacts identify the exchange and MMA families. The B200 board snapshot anchors the target. Use the existing card NCU task explicitly for the local comparison because routine loop NCU collection is disabled.

## 3. Decision details

### D0.1 Freeze the public contract and numeric domains [VERIFY: correctness]

- **Action** — Use the card's destination-passing entry, per-sequence bottom-right causal alignment, and base-two softmax state with the input scale converted once on the host.
- **Purpose** — Match the frozen mask, both requested outputs, and the numeric domain that any partition producer and merger will share.
- **Trigger condition** — Every call admitted by the card, including ragged batches.
- **Cost** — Keep score accumulation, row statistics, value accumulation and partition merges in FP32. Use BF16 query/cache MMA operands and convert the transient value weights to BF16 for the value MMA as in the seed. Check output and LSE independently against the frozen judge.
- **Depends on** — root.

### D0.2 Dispatch and partition interface [VERIFY: correctness]

- **Action** — Route tiny key lists to the direct reduction, smaller query groups with moderate key lists to an unsplit tiled kernel, smaller query groups with long key lists to tiled partition and merge, and larger query groups to packed unsplit tiles.
- **Purpose** — Establish the end-to-end handoff first, and expose enough parallel work in the low-query, long-prefix regime.
- **Trigger condition** — Use the ordered size predicates in Worked Example and keep the whole group in scope.
- **Cost** — The partition route allocates global FP32 partial state and incurs a dependent launch. Verify the handoff with distinct nontrivial partitions and at least one empty partition before accepting the production chain.
- **Depends on** — ⇐ D0.1.

| Producer | Interface and storage | Allocation and initialization | Consumer | Access and order |
| --- | --- | --- | --- | --- |
| Partitioned tiled attention | FP32 normalized partial output, row-major `[QH,S,D_c]` | Host allocates, each producer writes every owned row/partition including zero for empty partitions | Merge | Ordinary global stores and loads, same-stream producer before consumer |
| Partitioned tiled attention | FP32 base-two partial LSE, row-major `[QH,S]` | Host allocates, each producer writes every owned row/partition including negative infinity for empty partitions | Merge | Ordinary global stores and loads, same-stream producer before consumer |

Here \(S\) is the partition count. Each partition owns a disjoint range of key tiles clipped by the causal frontier. The merger weights each partial output by its relative base-two mass, combines the masses stably, and writes both public outputs. The direct and unsplit routes write public outputs without a partition ABI.

### D0.3 Direct reduction for tiny key lists [VERIFY: correctness]

- **Action** — Assign each direct program one query/head row and reduce the masked gathered key set in FP32 for the score, normalization, and value sum.
- **Purpose** — Avoid tiled MMA setup and an extra launch for a bounded key list.
- **Trigger condition** — The tiny-key predicate in D0.2 selects the route.
- **Cost** — Heads gather their own cache rows. The small key bound limits repeated work and the live operand footprint.
- **Depends on** — ⇐ D0.2.

### D0.4 Query-stationary tile and paged feeds [VERIFY: ncu-direct]

- **Action** — Assign a CTA a sequence-local block of query tokens and their heads, and a key partition when selected, with one cooperative warp team keeping the query tile resident while streaming valid key tiles.
- **Purpose** — Reuse each gathered compressed tile across heads and between the content score and value products.
- **Trigger condition** — D0.2 selects a tiled route. Resolve ragged ownership from the query indptr and clip the key loop at the last valid query's causal frontier. Clip each row at its own frontier before normalization.
- **Cost** — Every CTA owns query operands and an output accumulator for its query tile. Mask extra CTAs, query tail rows, and out-of-range index loads. The indirect chains for query/KV offsets and the page-list gathers are [GATHER: serial] at the dependence level. Offset lookup is paid once per tile, and independent page lanes in a tile issue cooperatively so the resident warp team can cover part of their latency. This contract has no independently scheduled index prefetch stage.
- **Depends on** — ⇐ D0.2.

### D0.5 MMA and on-chip exchange topology [VERIFY: ncu-direct]

- **Action** — Fuse score, online normalization and value accumulation in the tiled CTA, with compiler-managed operand layouts and one tile-local shared exchange from packed weights to the value MMA.
- **Purpose** — Keep FP32 row state and the value accumulator live across key tiles while reusing the compressed operand. Keep the transient score/weight tile within the CTA.
- **Trigger condition** — D0.4 supplies a valid tiled program. Use the seed's Triton BF16 dot family and the starting parameters in Worked Example. Confirm launch resources on the active device and verify cross-target lowering.
- **Cost** — The accumulator and row statistics stay in the CTA's MMA/thread state. The short-lived weight exchange pays one local layout conversion per key tile. [SYNC: none] and [PHASE: none] describe the cooperative team. Its compiler-generated local barriers are intra-CTA, with no distinct producer or alternating consumer workgroups.
- **Depends on** — ⇐ D0.4.

| MMA-derived operand and consumer | Ownership at the score accumulator | Required operand orientation | Ruling and basis | Falsification |
| --- | --- | --- | --- | --- |
| BF16 weights for the value MMA | Query/head rows by key columns | Query/head rows by key reduction dimension | [SOURCE: smem] The matching seed's SM103 lowering converts the score-layout weight fragment to the value A fragment through shared memory. Equal logical orientation gives no proof of a thread-local bijection. Use the observed matrix store/load exchange on the representative configuration. | If the candidate's lowering replaces this exchange with a verified thread-local map, or spills under the stated live-set budget, return the evidence to meta for a topology ruling. |

| Shared storage | Owner and lifetime | Representative access families |
| --- | --- | --- |
| Weight exchange endorsed above | CTA, BF16 weight tile through the current value MMA | [MEASURED, job 1795756187 with matching seed cubin] matrix store `STSM`, matrix load `LDSM` |

The exchange inventory above covers MMA-derived intermediates. The compiler also stages query and cache *inputs* for the score/value operands on the representative specialization. Charge that staging to total shared memory. Use the same compressed tile for both products. The compiler owns physical placement, with the representative compiler report and resource check in Worked Example.

| Segment | Issue / readiness relation | Live set |
| --- | --- | --- |
| Feed and score | Query operands ready from the prologue. Current page addresses precede current cache reads. The current score products consume the same current key tile. | Resident queries, FP32 row/value state, current cache tile, index/address lanes and score fragments. |
| Normalize and pack | Normalization consumes the current score. Packing ends the score/unnormalized-weight live range. | Resident queries, current compressed tile, FP32 row/value state and one score-to-weight transition. |
| Value and advance | Current packed weights and compressed tile feed the current value MMA. The rescaled accumulator carries into the next pass. At software-pipelined starting settings the compiler may cover the current work with the next feed. | Resident queries, row/value state, weight operand until consumption, and only the configured input stages. |

[ESTIMATE] For \(M\) query/head rows and \(N\) keys per tile, charge resident query lanes \(M(D_c+D_e)\), streamed raw operands \(N(D_c+D_e)\) per live feed stage, and up to two \(MN\) score/packing fragments as the logical non-accumulator budget. Add row and index scratch proportional to \(M+N\). This is a live-fragment bound and the representative shared-memory cap in Worked Example includes compiler layout replicas. On spill, first eliminate stale scores or duplicated packed weights, then eliminate redundant address/operand temporaries. Persistent spill falsifies the local budget.

### M0-gate — first green

- [ ] **Whole-machine smoke certificate** — on the delivery tree, use a GPU launch probe through the card's input and destination constructors for the full frozen group. Run the public entry and synchronize, covering direct, unsplit, partition producer and merge launches. Record the covered workload names/routes, job ID and `PROBE PASS max_diff=n/a` only once all launches complete.
- [ ] **Correctness** [VERIFY: correctness] — submit the standalone gate row and require PASS from the frozen full-group judge on both outputs. For the split chain, retain the independent handoff probe from D0.2 showing that distinct partials and an empty partition produce the expected merged output and LSE.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] — use the locked GB300 card NCU task scoped to the Worked Example workloads. Require the declared per-call launch counts and representative CTA grid/block dimensions, plus shared memory within the representative budget and zero representative local spill sectors. Cross-check SM100 compilation for the dispatched specializations using the same portable source.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — for the representative tiled kernel, require `tensor_pct` at or above its Worked Example floor and `stall_long_sb` at or below its Worked Example cap, using the median of kernel instances from the card NCU task. These catch a missing tensor path or a large exposed indirect-feed stall while allowing local variation. End-to-end PASS alone leaves this line open.

**Gate ruling**

- **PASS** — record the result and supporting [MEASURED, job] evidence in one line.
- **DEFERRED** — require measured reference reachability in the same resource envelope, measured nonresponse to the local levers with a mechanism explanation, and the name of a later gate with a falsifiable receiving decision. Correctness, structural completion, and metrics owned by this phase are mandatory here. M0 has no later receiving gate in this patch.
- **INFEASIBLE** — resolve the unclosed line using the reference comparison and the Rules clause.
- **N/A** — remove a line only if runtime evidence establishes structural inapplicability; record the reason. A missing or failed profiler job is a collection problem.

## 4. Known dead ends

None measured. The run log records pre-evaluation exhaustion from the missing milestone, with an empty student status log.

## 5. Global correctness / performance gate

- Correctness uses `eval/bench.py` and the card's SOL-ExecBench per-output matched-element verdict, bounds and sanity checks given in Worked Example. Evaluate every frozen workload.
- For the driver's stop check, require the full-group device-time geometric mean in the §0 window at or below its recorded target. M0 closes on smoke, correctness and architecture/mechanism evidence. Record GB300 comparative readings and B200 grading evidence with the device named.
- If tensor activity misses its floor, check that the BF16 tiled MMA path actually ran, then inspect dependent feed and layout conversions. If `stall_long_sb` exceeds the cap, inspect offset/page dependence and redundant cache loads. If shared memory or spill sectors exceed the representative budget, inspect the declared operand lifetimes and conversion temporaries. Barrier and DRAM metrics are advisory for this cooperative reference.

## 6. Rules

- Each build sub-step has a compile and locally scoped GPU self-check. Land any high-risk launch mechanism individually with smoke coverage. Submit `M0-gate` separately after smoke on the delivery tree.
- Delivery granularity is free within dependencies. Build rows are NEUTRAL before first green. After green, measure each delivery once and use the run's noise tolerance. Revert a clear regression outside a declared companion group. A bundle lists its IDs joined by `+` and the budgets shared. Record the measured result and any dead end against the composite ID.
- If the same multi-decision bundle FAILs twice in a row, unbundle before retrying. If a conservative form is needed after that trigger, record `[PLACEHOLDER: <id> → <real form>]` and `[RESTORED: <id>]` per the driver protocol. A gate requires a cleared placeholder ledger.
- Freeze the public ABI and M0 topology at closure. Stage counts are seed starting settings. Lever tuning requires its own later decision backed by a measurement.
- Mark hardware readings [MEASURED] with their job or snapshot, and derived criteria [ESTIMATE] with their derivation. Cite calibrated facts where they are used.
- Allowed reads include the current workspace's admitted `kernel.py`, frozen `eval/` and card contracts, this milestone, the designated prior and its manifest, local DSL package sources, and the Triton KB. The supplied prior has an unknown license. Use its architecture as evidence and require permissive provenance for any code transfer. Public material may inform mechanisms in your own words. Forbidden reads include oracle/upstream equivalent operator implementations, other branches and disallowed external source paths under the harness L0 rule. The harness rejects forbidden reads or source copying, and protects the frozen card and evaluator.
- An INFEASIBLE ruling needs a metric-by-metric reference comparison and a demonstrated hardware lower bound in the same timed window. The driver acts on a meta diagnosis of INFEASIBLE with BLOCKED reachability and the template's floor criterion. The current diagnosis records OPEN.

**Template §B — Tightness rules for performance metric lines**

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

**Frozen card inputs** — `eval/leaderboard/problem.json` specifies \(H=16\), \(D_c=512\), \(D_e=64\), \(P=1\), and \(G=989669\) throughout. The matched-element judge uses absolute and relative coefficients of 0.01, minimum matched ratio 0.99 per output, no separate maximum-error cap, and permits paired negative infinities. The absolute error bound is \(0.01+0.01|\mathrm{ref}|\). These are card constants.

| Workload | Total queries \(Q\) | Sequences \(B\) | KV indices \(K\) |
| --- | ---: | ---: | ---: |
| wl0 | 33 | 1 | 34 |
| wl1 | 1 | 1 | 34 |
| wl2 | 17 | 1 | 19 |
| wl3 | 52 | 4 | 67 |
| wl4 | 376 | 1 | 381 |
| wl5 | 287 | 1 | 288 |
| wl6 | 5 | 1 | 7 |
| wl7 | 1187 | 3 | 1205 |
| wl8 | 10 | 1 | 12 |
| wl9 | 3 | 1 | 5 |
| wl10 | 13 | 1 | 14 |
| wl11 | 26 | 2 | 32 |
| wl12 | 8987 | 56 | 14390 |
| wl13 | 29 | 1 | 34 |
| wl14 | 2 | 2 | 53 |
| wl15 | 1028 | 1 | 1038 |
| wl16 | 22 | 22 | 17759 |
| wl17 | 15 | 1 | 18 |
| wl18 | 69 | 3 | 90 |
| wl19 | 3024 | 3 | 3029 |
| wl20 | 1954 | 28 | 2044 |
| wl21 | 199 | 1 | 203 |
| wl22 | 473 | 5 | 491 |
| wl23 | 96 | 1 | 98 |
| wl24 | 6053 | 11 | 6091 |
| wl25 | 16384 | 1 | 16387 |
| wl26 | 43 | 1 | 46 |
| wl27 | 6 | 6 | 109 |
| wl28 | 805 | 4 | 814 |
| wl29 | 58 | 1 | 60 |
| wl30 | 123 | 2 | 185 |
| wl31 | 4 | 4 | 121 |
| wl32 | 3842 | 20 | 3916 |
| wl33 | 15883 | 18 | 15937 |
| wl34 | 15092 | 26 | 15187 |
| wl35 | 138 | 4 | 151 |
| wl36 | 8 | 1 | 12 |
| wl37 | 10870 | 2 | 10875 |

**M0 starting configuration** — transcribed decision values from the admitted seed. Read the dispatch predicates top-down. Zero queries require no launch.

| Predicate | Route and ownership | Logical tile / partition count | Starting stages |
| --- | --- | --- | --- |
| \(K\le16\) | One direct CTA per query/head | Key width at least 4, rounded up to a power of two | Compiler default |
| \(Q\le128\) and \(K\le256\) | One tiled CTA per query token with all heads | \(M=16\), \(N\) next power of two of \(K\) capped at 128 | 1 |
| \(Q\le128\) | Tiled partition per query/partition, then one merge CTA per query/head | \(M=16\), \(N=32\), \(S=32\) | 1 |
| Remaining calls | Pack two query tokens and all heads per CTA inside each sequence | \(M=32\), \(N=32\), \(S=1\) | 2 |

The seed uses four warps on each route. The packed grid can reserve \(\lceil Q/2\rceil+B-1\) CTA slots with excess slots masked after sequence mapping. The base-two scale is \(\mathrm{sm\_scale}\log_2 e\) [ESTIMATE from the change-of-base identity]. For the SM103 representative specialization the compiler emits BF16 \(16\times8\times16\) tensor atoms with FP32 accumulation, and shared matrix store/load at the weight exchange [MEASURED, job 1795756187, matching seed lowering]. This is report evidence for compiler instruction selection.

**Local M0 gate readings** — use the frozen `gpu_entry.sh ncu` task with `FK_LB_WORKLOAD_SCOPE` set to the chosen workload. Interpret per-call launch counts from the repeated kernel sequence. On the representative `wl0`, the seed reports one tiled kernel per call, grid \((33,1,1)\), block \((128,1,1)\), static plus dynamic shared memory 116736 bytes per block, and zero local load/store sectors [MEASURED, job 1795756187]. Require the same launch footprint, shared allocation at or below that observed cap, and zero spill sectors on this representative.

- [ESTIMATE from job 1795756187 and the seed dispatch] Confirm one launch each on `wl6` (direct) and `wl25` (packed), and two on `wl16` (partition producer and merge).
- [MEASURED, job 1795756187] On `wl0`, the seed's median `tensor_pct` was 1.055% and median `stall_long_sb` was 2.565 stalled warps per active issue. [ESTIMATE] Require `tensor_pct ≥ 0.84%` (80% of seed median, rounded) and `stall_long_sb ≤ 3.21` (125% of seed median, rounded). This admits variation in scheduling and rejects loss of tensor work or a large new gather delay.
