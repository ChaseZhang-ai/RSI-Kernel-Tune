# rsi-fb-012 milestone

## 0. Problem statement and target

- **Operator** — Batched paged grouped-query attention decode. The frozen card defines the workload group, tensor layouts, and destination-passing interface. Concrete shapes are in Worked Example.
- **References and runner** — The eager PyTorch definition in `eval/leaderboard/problem.json` is the numerical judge. The official B200 board's scoring baseline `T_b` is the timing reference. Use the locked card runner `gpu_entry.sh` with `eval/bench.py` for the suite and `eval/ncu_run.py` for scoped profiling. Use the complete group and the card's cold-L2 single-call CUPTI device span for the gate reading.
- **Baseline** — [MEASURED] The board's full-group geometric mean of `T_b` is 0.16180530406483898 ms, archived in `arch_baseline.json`. The diagnosis's configured threshold below corresponds to approximately 196.89647× that baseline [ESTIMATE, calculated from the archived baseline and configured threshold].
- **Objective** — Restore launch and correctness coverage before speed tuning. The official full-coverage B200 SOL objective is at least 0.992633 [MEASURED, public leader in `prior/B200_CAMPAIGN.json`]. The RSI device-time stop threshold is the configured value below [MEASURED baseline, threshold supplied by the diagnosis]. Track official SOL and RSI timing on their respective scorecards.

target_ms: 0.0008217786
target_window: device

- **Hardware** — NVIDIA B200, CC 10.0 / SM100a, 148 SMs, 8 TB/s HBM bandwidth [ESTIMATE, published limits in the B200 profile], and 2.5 PFLOP/s dense BF16 for roofline accounting [ESTIMATE, diagnosis]. GB300 CC 10.3 has 152 SMs on the local runner [MEASURED, run hardware]. Keep the locked 1500 MHz SM and 3996 MHz memory clocks from the card [MEASURED, job 1795811738].
- **Resource envelope** — [ESTIMATE, B200 limits in `prior/HARDWARE.md`] Allow at most 48 KiB default/static shared memory per CTA, 227 KiB per CTA with opt-in, and 228 KiB per SM. Bound CTA and resident threads at 1,024 and 2,048, resident warps and CTAs at 64 and 32, and registers at 255 per thread and 65,536 per SM. Count rounded per-CTA allocations and simultaneous CTAs against every SM limit, including the 512-column TMEM budget. Use a single CTA per cluster for the seeded paths [ESTIMATE, seed launch configuration]. Budget all allocations, including native workspaces and runtime headroom, within 180,000,000,000 bytes [ESTIMATE, B200 HBM ceiling]. Use the positive `FK_TARGET_SMS` override clamped to the queried SM count, or the queried count when absent, for split caps and other SM-sized resources. The local override is 148 [ESTIMATE, run configuration].

## 1. Problem contract (Math Spec)

| Tensor | Layout | Type |
|---|---|---|
| `q` | [batch, query heads, head dimension] | BF16 |
| `k_cache`, `v_cache` | [pages, page size, KV heads, head dimension] | BF16 |
| `kv_indptr` | [batch + 1], row offsets starting at zero and ending at the index count | int32 |
| `kv_indices` | [index count], page IDs in the order each row attends to them | int32 |
| `sm_scale` | Scalar | FP32 |
| `output` | [batch, query heads, head dimension] | BF16 |
| `lse` | [batch, query heads] | FP32 |

- For each row, attend over the tokens in the pages selected by its half-open interval in `kv_indices`. Query head `h` uses the KV head given by the floor of `h` divided by the query-heads-per-KV-head ratio.
- For a nonempty row and a query head, let `s_i = sm_scale × dot(q, K_i)` over the selected pages. The output is the normalized sum of `exp(s_i) × V_i` and `lse = ln(sum_i exp(s_i)) / ln(2)`. An empty row has zero output and negative-infinity LSE. Both destinations are written in place through the frozen `run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse)` interface.

## 2. Decision DAG + phase order

| Phase | Order | Deliverable |
|---|---|---|
| M0 | D0.5 → D0.6 → M0-gate | Isolate the exact seed's launch failures by dispatch path, repair the evidenced launch defect if localized, and certify full-group launch and numerical coverage. Complete the BF16 probability handoff ledger before freezing the topology. |

- **Architecture starting point** — Use the supplied workspace `kernel.py` at the seed hash in Worked Example. Keep its direct paths and split-producer/merge topology as the M0 starting contract. Resolve launch coverage before the M0 freeze on the calling interface and resource topology.
- **Comparison basis** — The board `T_b` anchors timing. Official seed launch status and the local representative seed profile in Worked Example anchor the launch and indirect-feed checks respectively. The board archive supplies no B200 NCU signature for these failure paths.

## 3. Decision details

### D0.5 Isolate and repair seed launch failures by dispatch path

- **Action** — Reproduce the exact seed's reported launch failures path by path, correct any localized fault, and certify synchronized launches across the full frozen group on the delivery tree. [VERIFY: correctness]
- **Purpose** — Resolve the launch-coverage defect before numerical or speed attribution. Preserve the direct output ownership and the split-producer/merge record contract across the cases that already launch.
- **Trigger condition** — The official seed reports runtime failures on both grouped direct and large-batch split. Start with the two grouped-direct failures and the split failure in Worked Example. Use their same-specialization passing controls before expanding to the latest trial's failures and the entire suite.
- **Cost** — One isolated cold reproducer per failing case plus a whole-group smoke. A split call adds a scratch allocation and a merge launch. Bound every live allocation and compiled specialization by §0. Compare the failing case and its passing control on the same locked runner, with unchanged card inputs and output allocation.
- **Depends on** — Exact seed and frozen card (root).

| Build self-check | Evidence to capture |
|---|---|
| Exact source and launch | Match the seed hash. Use the card workload views, input generation, and preallocated DPS outputs. Run each first case and control in a fresh process, logging the workload UUID, actual launch path, effective tile and launch dimensions, compiled SM100 resource metadata, and the first exception stage. Synchronize the grouped direct launch and each split-stage launch in the reproducer to locate asynchronous faults. Record cold compile versus launch versus a failure during the existing card harness. Keep synchronization and trace instrumentation in the reproducer. |
| Grouped direct | Check the value partitions, output and LSE writer ownership, page-index masking on the partial token tile, cache-address bounds, and effective launch resources. Compare the failures with the passing workload using the same specialization. |
| Large-batch split | Check the split producer and merge separately. Verify row ownership, disjoint live scratch slots, masked tails, and identical tile, record stride, and split-cap semantics between producer and merge. Check that the final owned split covers the remaining row if the cap is active. Verify that every merge-consumed record was written. |
| Evidence-driven repair | On an asynchronous launch error, use the smallest reproducer that retains the fault and obtain a Compute Sanitizer memcheck reading. Change the implicated launch parameter or ownership rule and rerun the matching control. If all seed launches complete locally, retain that result with compiler and runtime provenance, run the unmodified card's full suite locally, and leave official B200 confirmation open for the exact exported tree. |

**M0 algorithm contract and resource topology**

- Direct decode owns the row output within the launch. The tiny path works per query head. Grouped direct owns a KV-head group and a value-width partition, and assigns one LSE writer per head. Split decode owns a row interval per live slot and KV-head group, keeps query fragments local, and traverses paged KV by token tile. Use FP32 score reduction, normalization, accumulation, and split records. The seed's matrix value product consumes probabilities rounded to BF16.
- [SYNC: none] The seeded Triton CTAs have no dedicated supply and consumer warp roles. [PHASE: none] There is no explicit phase schedule across consumer warpgroups. [GATHER: prefetched] Index issue order is tile-batched before forming the dependent K/V addresses. The seed uses tile-local work without a producer-ring empty-wait. Keep that issue order in compiler inspection and record any SASS observations in the report.
- The live set proceeds from query and gathered K into score and row statistics, then from probabilities and V into the output accumulator. Keep the query and, where needed, the running FP32 peak, denominator, and accumulator across a split-tail tile. End the upstream score live range after normalization and conversion. Use the seed launch parameters in Worked Example as starting values. Check compiled shared memory, rounded register allocation, TMEM, and minimum legal residency against §0 for each specialization.

| Intermediate or operand | Owner, path, and lifetime |
|---|---|
| Q and gathered K/V for matrix paths | CTA-local operand staging from global tiles into compiler-managed shared layouts and matrix operand descriptors where lowered that way [ESTIMATE, seed dataflow]. K belongs to the score product and V to the value product. Confirm shared staging and allocation from the target compiler. |
| BF16 probabilities for the value product | [SOURCE: smem] [ESTIMATE, seed topology] CTA-local exchange from normalization to the matrix consumer, with the write layout and read operand documented per tile from compilation. The campaign reports matrix/shared vector stores and descriptor reads on a prior grouped path [MEASURED, submission 107424 source record]. Treat those atom observations as report evidence for their source. |
| FP32 partial output, peak, and denominator | Split producer writes the per-slot, per-query-head global record. Merge reads the live records for a row and normalizes the output. Both stages share the same tile-to-slot mapping, record stride, and cap. Lifetime spans the ordered producer and merge launches within the call. |

### D0.6 Certify the BF16 probability handoff by value consumer

- **Action** — Complete the D0.5 probability inventory entry with separate grouped-direct and split consumption-path rulings on the delivery tree before M0 freezes. [VERIFY: correctness]
- **Purpose** — Tie each CTA-local BF16 exchange to the score producer's actual accumulator ownership and the value MMA's operand layout, with evidence for the write and read sides.
- **Trigger condition** — D0.5 has produced a launchable delivery tree and a matrix value product consumes rounded BF16 probabilities. Inspect each compiled exchange regime, including the split continuation when present.
- **Cost** — Capture the converted producer layout, shared layout, consumer operand index and layout, and both access instruction families from the exact specialization. Each ruled buffer is CTA-local from BF16 conversion through its value MMA's consumption, including every live split tile. Account for the exchange in the compiled shared-memory and residency checks under §0.
- **Depends on** — ⇐ D0.5.

| Value consumer | Producer accumulator ownership → consumer operand | Ruling and basis | Write family → read family | Falsification |
|---|---|---|---|---|
| Grouped direct | Score M/N is tokens/query heads. The BF16 tile carries that order into K/N of value operand B, through the compiled MMA shared descriptor. | [SOURCE: smem] [MEASURED, exact-seed layout probe in Worked Example] The BF16 allocation is the descriptor's backing storage and stays live through the value MMA. | [MEASURED, same probe] Matrix `STSM` or vector `STS` by specialization → `UTCHMMA` direct shared-descriptor read of B. | Falsified if the descriptor does not resolve to the allocation written by the BF16 producer or if the value MMA consumes the probability from another source. Trace the probability value through the allocation to B. |
| Split producer's value MMA | Score M/N is query heads/tokens. The BF16 tile keeps that order as M/K of value operand A, whose dot-operand fragment has its own lane and warp ownership. | [SOURCE: smem] [MEASURED, exact-seed layout probe in Worked Example] The score accumulator distributes token columns across warps, and the value A fragment shares token coordinates across warps that partition value channels. The compiled path reloads the shared tile into A registers. | [MEASURED, same probe] Matrix `STSM` → matrix `LDSM` feeding register A of `HMMA`. | Falsified if the loaded A fragment does not feed the value MMA from the BF16 allocation. An RS candidate [ESTIMATE] requires a pure-view lane/warp bijection, BF16 register lifetime through MMA consumption, and a measured spill-free and numerically correct probe. |

- **Evidence scope** — The table rules on the inspected seed. Board-reference parity is **unverified** for both consumers. `arch_baseline.json` supplies board timing and has empty kernel and NCU fields. Keep the access instruction families in the probe report and link them to the probability buffer by compiler dataflow.

### M0 Gate (`M0-gate`)

- [ ] **Entry prerequisite** — Obtain a passing whole-machine launch smoke in the same lineage on the delivery tree. Exercise every real workload with the card inputs and preallocated destinations, covering every dispatch path and every delivered kernel. Synchronize completion and record workload and path coverage, with `PROBE PASS max_diff=n/a` for the launch-only check.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — Observe all originally failing cases completing on the delivered tree and confirm the expected stage sequence for direct and split paths. Against the measured seed launch-failure count in Worked Example, require zero failures [ESTIMATE, full-coverage contract]. Record synchronized completions and a split-specific check of scratch producer/consumer ownership. A compile-only success or a skipped stage leaves this line open. Record official B200 confirmation when the exact tree is graded.
- [ ] **Indirect-feed health** [VERIFY: ncu-direct] — On the matching representative grouped-direct specialization, check `stall_long_sb` against the local exact-seed band in Worked Example. This catches a large regression in the gather dependency chain while allowing normal cross-job variation. If the run cannot collect the scoped counter, verify the batched index issue order in the compiled dependency sequence and report it with the launch probe.
- [ ] **Topology and resource conformance** [VERIFY: correctness] — Verify direct writes to both destinations, the live split-record handoff, and the compiler resource checks in D0.5. Changing live Q or KV must change the corresponding results on the split path under the card judge. Repeated bit-identical failure diffs in the split path trigger a producer/merge handoff audit.
- [ ] **BF16 probability handoff** [VERIFY: correctness] — Require a delivery-tree layout probe to pass the D0.6 dataflow checks for grouped-direct and split independently. Attach the matched producer-to-consumer traces and a synchronized launch on each path. The traces must identify the BF16 writer, the shared allocation and its reader, and the value operand fed on each compiled exchange regime. A missing or contradictory trace leaves the corresponding ruling open and blocks the topology freeze.
- [ ] **Full correctness** [VERIFY: correctness] — Submit `M0-gate` on its own and require the unmodified whole-group card verdict to pass on every workload with integrity checks enabled. Record timing at the device-window baseline boundary. M0 closure is governed by coverage, correctness, and mechanism checks.

**Per-line ruling** — Record a clean PASS on one line with its job or probe evidence. DEFERRED requires measured reachability by the reference within the same resource envelope, measured non-response to local levers with a mechanism explanation, and a named later gate that can falsify the attribution. Correctness, launch coverage, and structural completion are rigid throughout. Use N/A only to remove a line found structurally inapplicable at runtime. Give every deferred line a final PASS or INFEASIBLE ruling at the last gate. INFEASIBLE follows §6. Keep M0 open when correctness passes but a required mechanism check misses.

## 4. Known dead ends

- The current run ended at iteration zero with EXHAUSTED before recording a student decision, KEEP, or REVERT [MEASURED, `run.log`]. The campaign results in Worked Example are launch-triage evidence. The official runtime error details do not identify a cause.

## 5. Global correctness / performance gate

| Signal | Criterion and failure routing |
|---|---|
| Numerical validity and integrity | Apply the frozen judge to both outputs for every workload. Use the card tolerances in Worked Example. Investigate numerical mismatches only after synchronized launches succeed. Check head grouping, masks, LSE units, empty-row handling, and split-record consistency. |
| Launch coverage | Whole-group smoke and correct completion are binary requirements. Treat a compile or resource failure, an asynchronous kernel fault, and a harness failure as distinct readings. If a path passes locally, report that evidence with its architecture and retain the official B200 question for the matching source. |
| Device-time progress | Use the complete group's geometric mean in the configured device window and the §0 `T_b` anchor. The machine-read `target_ms` is the run stop threshold. |
| Official B200 progress | Compare SOL with the §0 leader only for full-coverage sources. Local GB300 measurements establish development correctness and mechanism evidence. Use the exact source's official B200 workload results to confirm coverage before prioritizing speed tuning. |

## 6. Rules

- **Delivery** — Build substeps have local compile/probe self-checks and are NEUTRAL before the first whole-machine PASS. Submit the gate as a standalone acceptance row. After green, measure each delivery once, retain the time watermark within measurement noise, and record shared budgets and knobs for any multi-decision commit. Attribute a bundle's verdict to the bundle until separate evidence prices a member.
- **Build failure discipline** — Smoke each newly introduced high-risk runtime mechanism before mounting another. If the same multi-decision bundle fails the whole-machine run twice, unbundle before retrying. Any temporarily reduced mechanism requires the triggered placeholder/restoration ledger in POLICY §3.
- **Evidence** — Label observations [MEASURED] with the job, official trial, or artifact. Label hypotheses and derived performance or resource estimates [ESTIMATE] with their basis.
- **L0, sources, and integrity** — Read the supplied seed and allowed `prior/` materials, the frozen card and read-only harness, the milestone, `hw_kb/`, and the installed DSL source. Prior code reuse requires a permitting license. Oracle or equivalent upstream implementations and other branches are prohibited. Use public materials for mechanisms in your own words and GPU-certify any candidate KB mechanism. The harness rejects forbidden source access, edits to protected card files, and deliveries failing integrity checks.
- **INFEASIBLE** — Require a metric-by-metric reference comparison and an admissible blocked-reachability proof under POLICY. A measured reference result within the same resources cannot support INFEASIBLE. Only the driver's meta diagnosis `cause_class: INFEASIBLE` can end the run on that basis.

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

- **Frozen group** — [MEASURED, `eval/leaderboard/problem.json`] 48 workloads, `wl0`–`wl47`, with 32 query heads, 4 KV heads, head dimension 128, and page size 1. Batches are 1, 16, and 64. The card records every workload's full axes and page-ID data. Require 48/48 synchronized launch completions and 48/48 correctness [ESTIMATE, acceptance contract].
- **Correctness settings** — [MEASURED, frozen card and `eval/leaderboard.py`] For both outputs the absolute error bound is `0.01 + 0.01 × abs(ref)` with a required matched ratio of 0.99. Paired negative infinities are allowed. Use the card's dtype, shape, finite-value, and integrity checks unchanged.
- **Exact seed** — [MEASURED, SHA-256 and official submission 106717] `ee0dda1218fa6a81dac5e82fad0ef4339efc207ba389540edb9290b175662aa7`. Official B200 timed 45/48, with reported partial SOL 0.841698. The current run log records compilation of all 13 SM100 specializations at iteration zero. Compilation and the reported 3 runtime failures are distinct observations.

| First seed check | Batch / cache pages / KV index count [MEASURED, card] | Seed launch [ESTIMATE, derived from seed] | Official seed result [MEASURED, submission 106717] |
|---|---:|---|---|
| wl10 | 1 / 9317 / 72 | Grouped direct, token tile 128 | RUNTIME_ERROR |
| wl13 | 1 / 9332 / 87 | Grouped direct, token tile 128 | RUNTIME_ERROR |
| wl9 | 1 / 9347 / 102 | Same grouped-direct specialization | Timed control |
| wl19 | 64 / 35359 / 35343 | Large-batch split, token tile 128 | RUNTIME_ERROR |
| wl18 | 64 / 33183 / 33167 | Same large-batch split specialization | Timed control |

- **Split-tail control** — [MEASURED, wl19 card row offsets] The longest wl19 row has 3250 tokens. It needs 26 tiles at the seed's tile size [ESTIMATE, ceiling division], below the local 148 split cap. The total index count still selects the seed's tail-capable specialization. Verify the ordinary partial tile on wl19 and exercise active terminal continuation separately with a valid probe whose row exceeds the cap.
- **Split scratch budget** — [ESTIMATE, seed slot count × query heads × record stride × FP32 element size] The seed allocates 5,918,720 bytes of scratch on wl19 and at most 9,469,952 bytes over the frozen group. A larger compiled or runtime footprint triggers an allocation and residency check against §0 before claiming launch safety.
- **Recent trials** — [MEASURED, B200 campaign] Submission 107463 timed 39/48 and reported 0.728642 partial SOL, with runtime errors on wl2, wl3, wl9, wl10, wl17, wl18, wl26, wl28, and wl33. Recheck these when expanding smoke coverage. Its single-row per-head retry passed local smoke on the long direct cases but failed official coverage. Submission 107535, the large-batch 64-token split with cap-aligned merge, is pending in the campaign input. Use each exact source's results for attribution.
- **Indirect-feed check** — [MEASURED, GB300 exact seed job 1795811738] On the representative wl0 grouped-direct path, median `stall_long_sb` is 7.005 per issue-active. The [ESTIMATE] relaxed upper band is 8.76, from 1.25× the measured seed reading rounded up. Compare on the same card path and locked local runner. The B200 timing reference has no matching counter reading.

- **Exact-seed BF16 layout probe** — [MEASURED, Triton 3.6.0, `/tmp/rsi-bf16-handoff.gr6EyUsm/probe.log` and matching TTGIR/PTX/SASS] The exact seed synchronized all 48 card workloads on locked GB300 (SM103). The matrix launch specializations were also cross-compiled offline for SM100. The 32-token grouped-direct specialization is compile-only on both targets because the frozen group does not dispatch it. In the table, `T` is the token tile and `H` is the padded query-head tile of 16. Both compiler targets agree on the listed access instructions.

| Seed specialization [MEASURED, exact-seed probe] | BF16 writer layout | Value MMA probability operand layout | Shared write | Shared read |
|---|---|---|---|---|
| Grouped direct, `T=16` (wl0) or `T=32` (compile-only) | `[T,H]`, MMA v2 accumulator, warp grid `[2,2]` | B, `[T,H]` K/N, `nvmma_shared`, non-transposed, 32-byte swizzle | `STSM.16.M88.2` | `UTCHMMA`, shared descriptor B |
| Grouped direct, `T=64` (wl8) or `T=128` (wl9) | `[T,H]`, TCGen5 score TMEM load into a linear fragment, warps partition tokens | B, `[T,H]` K/N, `nvmma_shared`, non-transposed, 32-byte swizzle | `STS.128` | `UTCHMMA`, shared descriptor B |
| Single-row split, `T=32` (wl1) | `[H,T]`, MMA v2 accumulator, warp grid `[1,4]` | A, `[H,T]` M/K, MMA v2 dot operand `opIdx=0, kWidth=2`, loaded from swizzled shared layout `vec=8, perPhase=2, maxPhase=4, order=[1,0]` | `STSM.16.M88.2` | `LDSM.16.M88.4` → register A of `HMMA.16816.F32.BF16` |
| Short small-batch split, `T=32` (wl32) | `[H,T]`, MMA v2 accumulator, warp grid `[1,2]` | A, same operand and shared layout as the single-row split | `STSM.16.M88.4` | `LDSM.16.M88.4` → register A of `HMMA.16816.F32.BF16` |
| Long small-batch split, `T=128` (wl33 and wl41), and large-batch split, `T=128` (wl16) | `[H,T]`, MMA v2 accumulator, warp grid `[1,8]` for small batch and `[1,4]` for large batch | A, `[H,T]` M/K, MMA v2 dot operand `opIdx=0, kWidth=2`, loaded from swizzled shared layout `vec=8, perPhase=1, maxPhase=8, order=[1,0]` | `STSM.16.M88.4` | `LDSM.16.M88.4` → register A of `HMMA.16816.F32.BF16` |

| Seed dispatch path and scope [MEASURED, card] | Starting parameters [ESTIMATE, seed source] |
|---|---|
| Tiny direct, wl7 | Single row and at most 4 indices. Token tile is the next power of two of at least 1. Use 1 warp and 1 stage. |
| Grouped direct, wl0, wl2, wl4, wl6, wl8–wl13 | Remaining single-row cases up to 128 indices. Token tile is the next power of two of at least 16. Use 4 warps, 1 stage, and two value partitions of width 64. |
| Single-row split, wl1, wl3, wl5, wl14–wl15 | Above the grouped-direct cutoff. Token tile 32, 4 warps, 1 stage. |
| Small-batch short split, wl32, wl34, wl36 | Batch up to 16 and total indices below 256 × batch. Token tile 32, 2 warps, 1 stage. |
| Small-batch long split, wl33, wl35, wl37–wl47 | Remaining split cases with batch up to 16. Token tile 128, 8 warps, 1 stage. |
| Large-batch split, wl16–wl31 | Batch above 16. Token tile 128, 4 warps, 1 stage. |
| Split merge, all split workloads | Up to 32 records per merge tile with 4 warps and 1 stage. Each per-head scratch record has 136 FP32 elements, of which 128 hold the partial value, 2 hold the statistics, and 6 are padding. The slot count is the call's total KV index count divided down by its token tile, plus its batch size. |
