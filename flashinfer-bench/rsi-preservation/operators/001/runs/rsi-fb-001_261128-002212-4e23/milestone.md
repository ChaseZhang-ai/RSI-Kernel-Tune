# Fused Add + RMSNorm milestone

## 0. Problem statement and target

- **Operator** — Implement the card's destination-passing `run(hidden_states, residual, weight, output)` on the caller's CUDA stream for the full workload group in `eval/leaderboard/problem.json`.
- **References** — The frozen SOL-ExecBench `T_b` group device baseline is 0.0062792266902288955 ms [MEASURED, `arch_baseline.json`]. The configured stop is 22.33% of that baseline [ESTIMATE, configured threshold divided by `T_b`]. The timing basis is `cupti_kernel_span`. The in-tree FP32 PyTorch definition is the correctness reference. Use `gpu_entry.sh` and the unchanged card evaluator.
- **Hardware** — Grade on B200 SM100 and use GB300 SM103 for smoke, correctness and diagnostics. Apply the B200 limits in `prior/HARDWARE.md` to both targets, including concurrent CTA residency and allocation granularity. Size SM-dependent work from the queried SM count clamped by `FK_TARGET_SMS` when set. Rank candidates by official B200 SOL with full coverage.

target_ms: 0.0014023456
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Storage and access |
| --- | --- | --- |
| hidden_states, residual | [B, H] | BF16, read-only |
| weight | [H] | BF16, shared across rows, read-only |
| output | [B, H] | BF16, preallocated destination |

For each row, add the input matrices in FP32. Compute the row statistic as the mean of the squared sums across the full width. Add the card epsilon to the statistic before taking its reciprocal square root. Multiply each summed element by that scale and then by its corresponding weight in FP32. Round the result to BF16 for the destination. The Worked Example gives the card constants.

## 2. Decision DAG + phase order

- `M0 → D0.1 → M0-gate`. Complete the foundation check before M1. D0.1 is the sole delivery decision.
- **Reference evidence gap** — [MEASURED, `arch_baseline.json`] The frozen B200 `T_b` record has group device timing and empty `kernels` and `ncu` records. Launch count, launch geometry, access atoms, issue order, register live ranges, scratch, spills and stalls are unknown for `T_b`. Keep its timing as the performance anchor. Use the source-verified B200 coverage control and the candidate probes in the Worked Example for the topology checks.

## 3. Decision details

### D0.1 — Fused Triton route topology and launch qualification

- **Action** — Certify the existing single-launch DPS foundation with full-row FP32 statistics, disjoint output ownership and a stride-aware lowering for each route. [VERIFY: ncu-direct]
- **Purpose** — Preserve coverage while using SM-capped row replicas for underfilled calls and warp-local row parallelism for aligned streaming. Establish each route's schedule and resource budget before tuning.
- **Trigger condition** — Apply on every nonempty card call. Select the route using the batch regime and the participating tensors' actual strides and alignment, including the destination. Any vector access requires a contiguous span and naturally aligned addresses for every participating row. Requalify any alignment specialization or dispatch change using the focused replay in the Worked Example.
- **Cost** — Each stripe owner repeats the full-row statistic and its input reads [ESTIMATE, replicated full reduction]. A multi-warp stripe requires a CTA-local statistic exchange. Grouped streaming holds a row fragment across the reduction and can lower to shared layout exchanges under stride or alignment changes. The Worked Example gives measured live ranges, exchange budgets and B200 residency bounds.
- **Depends on** — none.

**Work and intermediate ownership** [ESTIMATE, existing architecture and card ABI]

| Route | Work ownership | Shared-resource ownership |
| --- | --- | --- |
| Striped row, warp-local statistic | One warp per CTA. Each replica writes its disjoint interleaved stripe subset and computes the whole-row statistic. The grid covers every stripe of every row exactly once. Cap replication with the effective SM count. | Statistic stays in lane registers through shuffles. Any packed-layout exchange stays within the warp. |
| Striped row, inter-warp statistic | The same stripe ownership applies, with cooperating warps in a CTA. The unreplicated case owns the whole row. | CTA-owned FP32 partials and in-place broadcast hand the current row's statistic to its store-owning lanes. |
| Grouped streaming | Each CTA owns a row group. The finite grid is the ceiling of batch divided by rows per group. Predicate input and output accesses to absent rows. | In the dense specialization each warp owns one statistic and its row's epilogue. Stride-specialized lowering can require shared operand or output layout exchange and can widen the statistic's exchange to the CTA. |

The destination is the sole inter-kernel ABI. [SYNC: none] [GATHER: none] [PHASE: none] apply to these affine, cooperative CTA routes. Statistic and layout exchanges serve the same CTA's cooperating lanes. The MMA consumption ledger is empty.

**Issue order and live-range contract** [MEASURED, exact-tree SM100/SM103 disassembly summarized in the Worked Example]

| Route | A · Feed and local partial | B · Statistic reduction | C · Scale | D · Pack and store |
| --- | --- | --- | --- | --- |
| Warp-local stripe | Synchronous BF16 inputs and owned weights issue before the statistic shuffles. FP32 partials and only the store-owned summed fragment carry forward. | Finish the statistic by shuffle while retaining the owned fragment, weights and address state. Retire all other input fragments when their partials are formed. | The row inverse RMS and weights consume the owned fragment. | Retire each FP32 result at BF16 packing. If the destination layout needs a remap, the packed values pass through the warp-local exchange before the store. |
| Inter-warp stripe | Issue inputs and start the FP32 statistic locally. | Shuffles precede partial publication and combine. The combine publishes the same row's sum before readers proceed. Weight issue can interleave with the shuffle segment. | Retain the owned fragment until it consumes the broadcast scale and the weights. | Pack and retire the FP32 values, then store the owned outputs. |
| Dense grouped stream | Predicated inputs and initial weight loads precede the shuffle. Fold each current row's stripe partials in registers. | Each warp finishes its row statistic while its summed row fragment remains live. | The row's scale feeds the epilogue. More independent weight loads issue during scale and pack. | Pack each result once and predicate stores on row validity. |
| Stride-specialized stream | Predicate the input loads and finish any input-layout exchange before its values are consumed. | Fold and shuffle current-row partials. Complete any CTA statistic publication before its readers consume the scale. An independently loaded weight may need its own layout exchange. | Keep the current-row fragment across the scale. Lowering can exchange normalized operands around the scale/pack boundary. | Retire each FP32 result at conversion and finish any packed destination exchange before the store. |

The reads are synchronous. Late independent weight issue can share the scale and pack segments with arithmetic. Static placement establishes ordering. Dynamic overlap cycles remain a profiling gap. Use the measured segment maxima as upper bounds on non-accumulator GPRs [ESTIMATE, total live lane GPRs include accumulators]. On a spill, check for redundant fragments crossing the statistic first, then shorten address and weight lifetimes and retire FP32 copies at packing. If zero spills still cannot be met within the route's B200 budget, return the failed route and segment to the teacher before M0 closure.

**CTA-local consumption ledger** [MEASURED, compiled paths summarized in the Worked Example]

| Producer → consumer | Shared write → read atoms | Ownership and lifetime |
| --- | --- | --- |
| Warp partials → statistic combine → scale consumers | Scalar `STS` → `LDS` for publication and broadcast | CTA-owned statistic region, reused in place after partials are consumed. Falsifier is an extra statistic region or a reader crossing the next overwrite. |
| Stripe pack → remapped store lanes | `STSM.16.M88.4` → `LDSM.16.MT88.4` in current stripe probes | Warp-local packed BF16 exchange. Falsifier is a full-row FP32 intermediate or exchange across CTAs. |
| Stride-specialized streaming operand loads → arithmetic lanes | `STS.128` → `LDSM.16.MT88.4`, or `STSM.16.MT88.4` → `LDS.128` | Current-group CTA layout exchange begins at operand publication and ends at the consuming layout read. A rendezvous orders cross-warp reads and region reuse. |
| Stride-specialized streaming epilogue → store lanes | `STS.128` → `LDSM.16.M88.4`, or `STSM.16.MT88.4` → `LDS.128` | CTA-owned epilogue remap. Bound concurrently live storage by the applicable compiled footprint. Extra retained FP32 copies or output beyond the valid row set falsify the contract. |

**Unpriced candidate** [ESTIMATE, bounded by the same B200 envelope] — If stress replay shows a grouped lowering outside its resource budget, evaluate the whole-row, stride-aware route observed in the coverage control using the actual strides and alignment. Requalify that candidate independently before any topology change. The official runtime error alone supplies no failure mechanism or reopen price.

#### M0-gate

1. [ ] **Whole-machine smoke certificate** [VERIFY: correctness] — Use the evaluated tree at the real workload shapes. Compile every dispatched specialization for SM100 and complete its launch on GB300 through the DPS entry point. Synchronize the caller stream. Record compilation, dispatch and synchronized launch outcomes for the dense, tail and focused cases in the Worked Example.
2. [ ] **Coverage and address correctness** [VERIFY: correctness] — Pass the unchanged card judge on the full workload group. Replay the failed workloads identified in the Worked Example and log pointer residues, dtype, shapes, per-tensor strides, actual dispatch and row-start alignment. Check input preservation, full output coverage and untouched padding. A failed launch, unsafe vector access or incorrect output falsifies this line. Use submission 107766's full official coverage as the control. Confirm any successor's coverage on official B200.
3. [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — A scoped activity trace must show exactly one kernel launch per nonempty call [ESTIMATE, fused topology], with the route's expected CTA grid and block derived from output ownership. Use the measured launch footprints in the Worked Example. Check the number of launches as well as the count of distinct kernels. A second launch, a grid that leaves a stripe unowned or duplicates an owner, or a block inconsistent with the selected route falsifies this line.
4. [ ] **Resource conformance** [VERIFY: ncu-direct] — Check scoped NCU launch/spill metrics where available and route-specific compiled metadata otherwise. Require zero spill loads and stores, and shared memory at or below the corresponding Worked Example bound [ESTIMATE, measured candidate footprints]. Include static and dynamic allocations and apply the strictest B200 residency limit. Log disassembly order and liveness as probe evidence. A spill, excess scratch or missing route evidence blocks closure.

| Gate ruling | Record |
| --- | --- |
| PASS | Record the result in one line with [MEASURED, job or official record] evidence. |
| DEFERRED | Require measured reference reachability in the same envelope, measured local non-response with mechanism attribution and a named receiving milestone and falsification test. Correctness and architecture are binary. Resolve every applicable line here, the final structural gate of this DAG. |
| INFEASIBLE | Supply a metric-by-metric reference comparison and apply §6. |
| N/A | Remove a line only when runtime evidence establishes structural inapplicability. |

## 4. Known dead ends

The official failures in the Worked Example provide concrete replay cases. The retained grader records give no root cause.

## 5. Global correctness / performance gate

- **Correctness** — Apply the card's SOL-ExecBench shape, dtype, finiteness, matched-fraction and integrity checks including fresh inputs. See the Worked Example for numerical defaults and use any workload-specific overrides.
- **Resources** — Use the strictest B200 residency bound from allocation-rounded registers, static and dynamic shared memory, threads, warps and CTAs. The hardware policy also bounds cluster width, TMEM and total live HBM allocations. The D0.1 topology needs neither TMEM nor an inter-kernel workspace. [Hardware policy](prior/HARDWARE.md)
- **Timing** — Report the full-group device geometric mean in the frozen card window against `T_b`. The configured §0 stop is separate from M0's correctness and topology checks. Candidate promotion uses valid official B200 SOL.

## 6. Rules

- Choose delivery granularity within the DAG. Build substeps use compile and probe evidence and are NEUTRAL before whole-machine green. Deliver `M0-gate` as its own acceptance row. Freeze the DPS signature and topology at M0 closure.
- Record one reading per evaluated delivery. Cite [MEASURED] readings by job or official record and give the basis of [ESTIMATE] bounds. Revert meaningful regressions outside declared companion-group intermediates. Join bundled IDs with `+` and record shared budgets and knobs.
- Mount launch-sensitive mechanisms one at a time with a smoke probe for each. If the same bundle FAILs twice in a row, unbundle it per POLICY §3. Track any temporary conservative form with `[PLACEHOLDER: D<x>.<y> → <real form>]` and clear it with `[RESTORED: D<x>.<y>]` before acceptance.
- Read the card, workspace kernel, documented permitted prior inputs, and applicable `hw_kb/` material. Reuse prior code only with license permission. Describe public mechanisms in your own words and certify them on GPU under the KB rules. Reject copied online code, kernel implementation bodies in the milestone, oracle or sealed reference source access, and edits to the protected harness.
- INFEASIBLE requires a metric-by-metric comparison with the reference under the same envelope. Submit any stop through meta's INFEASIBLE diagnosis and the driver's reachability and floor checks.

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

- **Card constants** — [ESTIMATE, fixed card settings] hidden width 2048, epsilon 1e-6 and BF16 storage. The evaluator default requires at least 0.99 of elements to satisfy `|error| ≤ 0.01 + 0.01 × |reference|`.
- **Official B200 records** — [MEASURED, submission 107766] 0.482329 SOL and 7/7 timed on tree `f60ffdc2ff`. Use it as the full-coverage control for the launch checks. [MEASURED, submission 107709] reported 0.475321 SOL and timed 6/7. Batch 1, `wl1`, UUID `1526086b-0c06-41a1-b7b9-47b5cfc830d7`, reported `RUNTIME_ERROR`. The grader record gives no alignment, launch or error detail. [MEASURED, latest completed submission 107781] reported 0.282006 SOL and timed 5/7. Replay batch 6, UUID `906efdc6-aa3b-4b4f-a291-3a2be509d354`, and batch 12383, UUID `5ede385e-9b04-4b49-903f-375a5180d815`, which also reported `RUNTIME_ERROR`. The confirmed full seed scored 0.615563 [MEASURED, 106232], and the leader scored 0.721444 [MEASURED, 104624]. Rank with official full-coverage B200 results.
- **Dense launch footprints** — [MEASURED, patch-time GB300 replay] Current tree `319439ed` and exact 107766 source, SHA-256 `b67d7ccf3fcb16ecf5cf39ffa12b43f2d4a7976207e4e412931fd95aa17d9805`. Each entry gives grid, then threads per CTA. The current starting stripe is 64 BF16 elements (128 bytes), and grouped streaming uses four rows and 256 columns per warp stripe. Use one stage and 148 effective SMs locally [ESTIMATE, current launch parameters and B200 cap]. Clamp any configured cap to the queried count and use the queried count when the override is absent. `T_b` values come from the frozen card [MEASURED].

| Card case | Batch [ESTIMATE, fixed workload] | B200 T_b device ms [MEASURED] | Current route, grid / block [MEASURED, GB300] | 107766 control, grid / block [MEASURED, GB300] |
| --- | ---: | ---: | --- | --- |
| wl0 | 6 | 0.003280 | Warp stripe, 48 / 32 | Sliced, 8 × 6 / 32 |
| wl1 | 1 | 0.003264 | Warp stripe, 8 / 32 | Sliced, 32 × 1 / 32 |
| wl2 | 34 | 0.0031995 | Inter-warp stripe, 136 / 64 | Sliced, 4 × 34 / 32 |
| wl3 | 79 | 0.003072 | Whole row, 79 / 128 | Stride-aware row, 79 / 128 |
| wl4 | 16254 | 0.0385445 | Dense stream, 4064 / 128 | Dense stream, 4064 / 128 |
| wl5 | 12383 | 0.0318875 | Dense stream, 3096 / 128 | Dense stream, 3096 / 128 |
| wl6 | 64 | 0.002976 | Inter-warp stripe, 128 / 128 | Stride-aware row, 64 / 128 |

- **Focused launch replay** — [ESTIMATE, diagnostic perturbations] On the three failing workload shapes, include independent one-element BF16 base offsets, one inner stride of 2 at a time for each tensor, and matrix row pitches of 2049 elements. Exercise all 16 independently aligned or offset base combinations at batch 1, and the all-offset dense case at the other focused shapes. Record base residues modulo 16 bytes and effective row-start alignment. These synthetic inputs probe launch/address sensitivity.
- **Local evidence** — [MEASURED, jobs 1795825769 and 1795826139] Current tree passed unchanged card checks on all seven GB300 workloads. NCU for `wl0` saw eight invocations of the same striped kernel, grid 48 and block 32, zero static/dynamic shared memory and zero spill sectors. [MEASURED, patch-time GB300 replay] Both exact trees passed 40 one-launch cases each, including all seven card shapes, the batch-1 alignment matrix and the focused pad, stride and all-offset cases. The replay synchronized a nondefault caller stream and checked finite output, card tolerance, input preservation and untouched output padding. It did not reproduce the official error on these trees. The failing submissions' exact runtime conditions remain unknown.
- **Compiled issue and live-set evidence** — [MEASURED, same patch-time replay, Triton 3.6.0 and nvdisasm 13.1.115] Cross-compiled all 58 distinct replay specializations for SM100 and inspected both SM100 and locally launched SM103 cubins. A starts at entry, B at the first statistic butterfly shuffle, C at the reciprocal square root and D at the first BF16 pack. A–D give maximum live lane GPRs by segment across the indicated builds and both architectures. The table counts CTA rendezvous separately from warp-local synchronization. All inspected binaries had zero stack and local bytes and zero spill instructions. The measured register allocation is an occupancy input only.

| Source and lowering | Dynamic shared bytes | CTA rendezvous | A | B | C | D | Max observed allocated registers per thread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current warp stripe, direct store | 0 | 0 | 66 | 27 | 28 | 21 | 70 |
| Current warp stripe, packed remap | 512 | 0 | 67 | 24 | 25 | 24 | 72 |
| Current inter-warp stripe, two warps | 8 | 2 | 38 | 22 | 21 | 14 | 40 |
| Current inter-warp stripe, four warps | 16 | 2 | 28 | 33 | 33 | 20 | 40 |
| Current dense stream | 0 | 0 | 76 | 76 | 76 | 80 | 84 |
| Current stream, all bases offset | 64 | 2 | 140 | 142 | 142 | 90 | 146 |
| Current stream, padded input and output pitch | 4096 | 7 | 94 | 90 | 96 | 95 | 102 |
| Current stream, hidden_states, weight or output inner stride | 8192 | 3 | 149 | 141 | 104 | 89 | 160 |
| Current stream, residual inner stride | 16384 | 10 | 105 | 120 | 113 | 99 | 126 |
| 107766 sliced, direct store | 0 | 0 | 62 | 33 | 35 | 33 | 70 |
| 107766 sliced, mixed-alignment exchanges | 512–1024 | 0 | 92 | 26 | 25 | 16 | 96 |
| 107766 dense stream | 0 | 0 | 82 | 81 | 84 | 83 | 90 |
| 107766 strided row, statistic only | 16 | 2 | 42 | 40 | 39 | 29 | 47 |
| 107766 strided row with output remap | 4096 | 4 | 33 | 33 | 34 | 28 | 39 |

- **Control schedule** — [MEASURED, 107766 source replay] The sliced builds issue input and owned-weight loads before the statistic shuffles. Mixed alignment can add a warp-local remap around scale or pack. The dense stream issues later weights through scale and pack, with no CTA barriers. The strided row publishes FP32 partials and the final sum in one region, each before the matching scalar read. For an output remap it then reuses that region for packed BF16, with vector shared stores and matrix shared loads between CTA rendezvous.
- **B200 resource accounting** — [MEASURED, compiled resource records] Nonzero-shared cubins report a 1024-byte shared field in addition to the separately recorded launch dynamic request. Charge the field conservatively alongside dynamic bytes and any launch overhead. [ESTIMATE, B200 policy and table] The largest current shared bound before extra launch overhead is 17408 B per CTA, below the 48 KiB default limit. The most register-heavy measured current route uses 160 registers per thread and 128 threads, or 20480 registers per CTA with 256-register warp rounding, giving an aggregate register ceiling of three such CTAs per SM. The largest shared route uses 126 registers per thread, rounded to 16384 per CTA, and up to 17408 B shared on this accounting, giving an aggregate ceiling of four such CTAs per SM. Check the actual allocation rounding, per-partition limits, and concurrent registers, shared memory, warps, threads and CTAs. B200 hardware ceilings apply to both builds. The card path uses no cluster, TMEM or workspace and remains subject to the card's full HBM budget.
