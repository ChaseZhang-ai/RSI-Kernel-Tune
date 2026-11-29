# Ragged causal grouped-query attention milestone

## 0. Problem statement and target

target_ms: 0.0001624965
target_window: device

- Scope and judge come from the frozen FlashInfer-track card in `eval/leaderboard/problem.json`. The timed result is the full workload group's geometric mean of one-call CUPTI kernel spans. The stop threshold comes from the run's `task.toml`.
- Official anchor [MEASURED, `arch_baseline.json`] is the B200 SOL-ExecBench scoring baseline T_b, 0.09606494 ms over the full group. The archive provides timing. For the M0 mechanism checks, the local architecture reference is the coverage tree `d5d79857af3e99eb5a3733dfbbcf87f91c33221b`, profiled by workload under the card's lock. The card's eager definition is the correctness reference.
- Official status [MEASURED, `prior/B200_CAMPAIGN.json`] records a public B200 leader of 0.95986 SOL and no confirmed full-coverage campaign score. A full-group B200 evaluation is required for a score comparison.
- Hardware envelope [ESTIMATE, limits from `prior/HARDWARE.md`] uses B200 SM100 for target compilation and GB300 SM103 for local launch evidence. Cap effective SM count at the smaller of `FK_TARGET_SMS` and the queried count, with the queried count as the default. The local override is 148. Per CTA, account for 48 KiB default shared memory or 227 KiB with opt-in, at most 1,024 threads and 255 registers per thread. Per SM, account for 228 KiB shared memory, 65,536 registers, 64 warps, 2,048 threads, 32 CTAs and 512 TMEM columns. Respect allocation granularity, the portable cluster limit of 8 CTAs, and the 180,000,000,000-byte total HBM budget including harness and native allocations.

## 1. Problem contract (Math Spec)

- Destination-passing interface `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` writes both outputs. Q, K and V are token-major BF16 tensors with head and feature axes. The I32 offset vectors partition Q and KV into corresponding sequences. Output has Q's shape and BF16 dtype. LSE has the Q token and head axes and FP32 dtype.
- Each Q head uses the KV head assigned by its contiguous head group. For query position i within a sequence of Q length Qn and KV length Kn, the visible key positions satisfy 0 ≤ j < Kn and j < i + 1 + Kn − Qn. Each visible logit is the Q–K inner product times `sm_scale`. Output is the softmax-weighted sum of visible V vectors, and LSE is the base-two logarithm of the sum of the natural exponentials of the visible logits.
- Follow the card's empty-sequence and fully masked-row semantics. A sequence with empty KV leaves the corresponding output at zero and LSE at negative infinity. With nonempty KV and a fully masked row, the definition produces a NaN attention vector and negative-infinity LSE. The official workload judge governs which inputs pass, including its nonfinite-value checks.

## 2. Decision DAG + phase order

- M0 → D0.1 → M0-gate. Admit the complete per-route architecture and its local evidence at this gate. Any later M1+ decision starts from the accepted M0 topology and requires its own DAG entry and closing gate.

## 3. Decision details

### M0 — Resource topology and first runnable version

#### D0.1 Establish the per-route resource-topology contract

- **Action** — Freeze a direct route for singleton and tiny attention, a packed short tensor route, and a packed streaming ragged route under the destination-passing ABI, using the matched route signatures in Worked Example.
- **Purpose** — Preserve coverage and identify resource or scheduling regressions at the dispatch route where they occur. The full-group timing anchor cannot resolve a route's launch geometry, operand path or live-set cost.
- **Trigger condition** — Close the missing M0 before any M1+ tuning. Select routes by input dimensions and batch cardinality. Use sequence offsets for masking and ownership within a batch.
- **Cost** — The direct route spends SIMT lanes and launches per head. Head packing shares KV within a tile. The short route pays a shared-memory layout exchange and the streaming route pays for KV rings, completion storage and tensor memory. Their budgets must permit at least the residency supported by the B200 limits in Worked Example.
- **Depends on** — Card ABI, B200 resource envelope and same-workload GB300 profiles of the coverage tree.

| Route | Algorithm and ownership contract | Orchestration ruling |
|---|---|---|
| Singleton and tiny SIMT | One CTA owns one query/head result. Scalar reductions use FP32 state. A singleton forwards its sole V and produces the score-derived LSE. Tiny attention reduces the visible keys in-place. No MMA-to-MMA intermediate, shared buffer or TMEM allocation. | [SYNC: none] [GATHER: none] [PHASE: none] |
| Short tensor | One CTA owns a tile of Q rows packed within a KV head group. Its resident Q tile consumes one bounded KV tile, with BF16 operands and FP32 score and output accumulators. The CTA owns both output writes, including padded and ragged-tail masking. | [SYNC: none] [GATHER: none] [PHASE: none] |
| Streaming ragged | A CTA owns a packed Q tile within a request and streams a full visible prefix and a masked boundary through distinct supply footprints. FP32 online row statistics and the unnormalized FP32 output remain local through the final normalization and store. The CTA cohort issues larger causal windows first within a request. | [SYNC: none] [GATHER: none] [PHASE: none] |

- [MEASURED, M0-GB300 compiled TTGIR/PTX and SASS] The tensor routes execute as CTA-local warp-cooperative kernels. Streaming completion barriers order asynchronous copies and MMAs within the CTA. There are no dedicated producer warps or paired consumer warpgroups. Batched offset reads select one contiguous sequence span per CTA, and KV rows within that span have affine addresses. There is no per-key index gather. Every route writes the two final outputs in a single launch, with no inter-kernel intermediate ABI.

| Intermediate or buffer and consumer | Producer orientation → consumer orientation | Path and falsification |
|---|---|---|
| Short scores through softmax → value MMA | Packed query rows × keys → packed query rows × reduction keys | [SOURCE: smem] BF16 probabilities change lane ownership between the warp MMA accumulator and its next A fragment. The measured path writes via STSM and reads via LDSM, then uses register fragments at issue. A register alias without reshuffle or an independently proven alternative layout would falsify the need for that exchange. |
| Streaming prefix and boundary scores through online softmax → value MMA | Packed query rows × keys → packed query rows × reduction keys | TMEM operand. Score TMEM is read into registers for softmax and BF16 conversion, then the packed probability tile is published in TMEM via STTM. TCGEN05 consumes that A tile from TMEM. A compiled operand path through smem or a second persistent probability face falsifies this contract. |
| Short Q and V → score and value MMA | Token-major input → warp operand fragments | [SOURCE: smem] The compiled Q and V paths use cooperative layout exchange. Matching compiler IR and matrix loads establish the staging path. A compiled direct global-to-fragment path would falsify the need for the corresponding face. |
| Streaming resident Q and staged K/V → score and value MMA | Token-major input → matrix descriptors | [SOURCE: smem] Measure CTA-local Q staging and staged KV descriptor reads in both loops. A missing descriptor path, or a ring that overwrites an operand before its completion, fails this contract. |
| Compiler layout and completion scratch → layout conversions and waits | CTA-local scratch → CTA-local consumers | [SOURCE: smem] Account for the compiler's exchange and completion words within the measured shared allocation. An additional persistent exchange face or unaccounted stage metadata falsifies the resource bill. |

| Shared-memory inventory | Owner and live range | Write → read [MEASURED, M0-GB300 compiled TTGIR/PTX and SASS] |
|---|---|---|
| Short Q and V, probability exchange, compiler layout scratch | CTA-owned. Q feeds score MMA, V feeds value MMA, and the probability face connects the two. K comes from global into register fragments. The layout scratch reuses the CTA allocation. | Q and V use vector STS → LDSM, with the V load transposed for its fragment layout. Probability uses STSM → LDSM. Individual scratch atoms remain [INFERRED] and use the wavefront backstop. |
| Streaming Q, K and V, completion words and layout scratch | CTA-owned. Q stays live across prefix and boundary. The prefix ring drains before the boundary reuses the budget. A stage remains live until its consuming MMA completes. Completion metadata belongs to the corresponding stage. | Q uses vector STS → TCGEN05 descriptor read. K and V use LDGSTS → TCGEN05 descriptor read. Completion words use mbarrier initialize/arrive → mbarrier wait. Individual scratch atoms remain [INFERRED] and use the wavefront backstop. |

| Segment | Issue/wait contract and paired live-set budget |
|---|---|
| Direct and short | Direct reductions keep only their own query/head state. Short score MMA finishes before row reductions and conversion, then the value MMA uses the published probability tile. At the conversion boundary one score tile is replaced by one probability tile. V may be staged early. The score's FP32 register fragment dies after conversion. There is no cross-tile warm-up in these routes. |
| Streaming startup and steady state | [MEASURED, M0-GB300 compiled TTGIR/PTX] Warm one K tile before its first score MMA. Issue V for that tile and the next K supply while score MMA is in flight. In steady state the score wait targets the current tile's score MMA, issued in the preceding scheduling beat. The current V copy and lookahead K copy reach their compiler-generated wait before score readback. While the current value MMA runs, issue the next tile's V supply and score MMA. Wait for the previous tile's value MMA before overwriting the probability slot or using its output accumulator. |
| Streaming boundary and drain | [MEASURED, M0-GB300 compiled TTGIR/PTX] Finish outstanding value work before recycling prefix storage for the masked region. At peak, the non-accumulator budget is one score-to-probability register fragment and row statistics, plus current address/mask state and one lookahead supply tile's address state. The permitted TMEM set is one score tile, one packed probability tile and one output accumulator tile. The FP32 score register copy dies when the BF16 probability is published. Apply the same dependency order to the masked tile and wait for the final value completion before the epilogue. |

- **Resource failure response** — For spills, first shorten address/mask lifetimes, then end the FP32 score live range at BF16 publication. If spills persist at the measured geometry, report the failed live-set contract to meta. Enforce both target resource ceilings and measured route caps. Compiler allocation counts and swizzle are observations. Stage depth is a starting value. Any later lever work needs a declared decision, with a joint supply/consumer experiment if stage and consumer granularity differ.
- **Verification** — [VERIFY: correctness] for ABI and ownership. [VERIFY: ncu-direct] for per-route launch, shared memory, spill and tensor-pipe activity. Use a scoped probe with compiled target metadata for TMEM and the operand/layout contracts. Static instruction-family transcriptions provide report evidence.

#### M0-gate — Closing checklist

1. **Whole-machine smoke certificate** — Obtain a passing smoke-probe verdict for the gate tree that lowers and synchronizes the actual launch for every card specialization, including the previously failed official workloads in Worked Example. Verify SM100 cross-compilation with the same dispatch signatures used on GB300.
2. **Correctness** [VERIFY: correctness] — Pass the unscoped card's full-group correctness and integrity checks for both destination tensors.
3. **Architecture conformance** [VERIFY: ncu-direct] — For each profiled workload in Worked Example, observe the listed CTA block/grid and one kernel launch, shared-memory allocation at or below its measured route cap, and zero local spill load/store sectors. Compiler metadata must show zero TMEM columns on direct and short routes and a positive streaming allocation at or below the listed cap. Require the target ceilings and residency budget in §0 and Worked Example. A mismatch falsifies the affected route until explained by a reproduced launch/resource probe.
4. **Mechanism-verification line** [VERIFY: ncu-direct] — Direct routes retain zero shared LSU wavefronts and zero tensor activity [MEASURED, M0-GB300]. Each tensor route must retain at least 75% [ESTIMATE, profile margin] of its own matched tensor-pipe activity. Shared LSU wavefronts must stay at or below 1.5× [ESTIMATE, template A.3.2 fallback] the matched sum in Worked Example as a volume backstop for compiler layout scratch. Require a fresh reading on the same workload and clock for each profiled row when default NCU covers only the first workload. Re-attribute a mechanism miss before closing the gate even when full-group correctness and timing are green.

Record M0-gate as a separate row. Capture the unscoped device result for the driver. M0 acceptance rests on the checklist.

## 4. Known dead ends

| Attempt | Evidence and next discriminating observation |
|---|---|
| Previous official B200 submission | [MEASURED, `prior/B200_CAMPAIGN.json`, submission 106719] Timed 17 of 21. The failed short, singleton and streaming cases are listed in Worked Example. The grader returned `RUNTIME_ERROR` with empty details. The coverage tree passes those cases under the local judge. The same source needs an official B200 result to establish that coverage there. |

## 5. Global correctness / performance gate

- The unchanged card judges every workload and both outputs. [MEASURED, card specification] Each tensor must meet the 0.99 matched ratio using `0.01 + 0.01 × abs(reference)`, with the card's shape, dtype and nonfinite checks. Matched negative infinities are allowed by the workload configuration.
- Full-group device geomean and window are as in §0. Treat workload-scoped NCU as evidence for the corresponding route and use the unscoped card for correctness and timing. Use official full-coverage B200 SOL for campaign ranking.
- If shared bank conflicts rise, check the swizzle/layout within the measured access family. If wavefront volume rises while bank conflicts stay clean, check scalarized exchange, repeated landing or redundant staging. If streaming tensor activity falls, check wait targets, slot lifetimes and launch waves. Barrier and long-scoreboard stalls are attribution evidence.

## 6. Rules

- Deliver decisions at any granularity, with a separate closing gate row. Before green, each sub-step compiles and passes a local contract probe and is recorded as NEUTRAL. Smoke-test each high-risk mechanism on its first mount before adding the next. If the same bundle fails twice in a row, unbundle and diagnose the failing member before retrying. Record any triggered conservative form with the placeholder tag and clear its restoration ledger before closure.
- After green, measure each delivery once and mark provenance. Keep the timing watermark within measurement noise. A declared companion group's intermediate performance is settled at its closing gate. Record shared budgets and knobs in the bundle ledger, join delivered decision IDs with `+`, and attribute a reverted bundle to the combination.
- Gate rulings are PASS with one measured evidence line, N/A only to remove a structurally inapplicable line, DEFERRED only with measured same-envelope reachability, measured local nonresponse with a mechanism explanation, and a named receiving gate with a falsification test, or INFEASIBLE after a metric-by-metric comparison disproves reachability. The last gate must settle any deferral as PASS or INFEASIBLE. Correctness and structural completion are rigid. A reference meeting a line in the same envelope rules out INFEASIBLE. Route a proven unreachable gate through the meta diagnosis.
- Label readings [MEASURED] and derived expectations [ESTIMATE], with the source or derivation. Freeze the signature and resource topology at M0 closure. Later declared levers carry their own resource and gate accounting.
- Allowed inputs are the card, the current workspace, licensed material under `prior/`, and certified hardware KB entries. Keep the original optimized oracle and forbidden reference-source paths sealed. Public sources may inform mechanisms in original words, with GPU certification per KB rules. Reject any delivered kernel body in the milestone, copied online code, or harness/integrity change.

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

- [MEASURED, card and `d5d79857`] Scope is wl0–wl20 with 32 query heads, 8 KV heads and feature dimension 128. Each tuple below is (batch, total Q, total KV). Grid tuples are NCU x × y. Singleton is (1, 1, 1). Tiny SIMT uses a single request with up to 35 Q tokens and 1–8 keys. The short tensor route covers the remaining cases through 128 Q and 128 KV tokens with positive KV. Streaming covers the larger ragged cases.
- [MEASURED, compiled route signatures] Short tensor tiles have 16 packed rows and 4 heads per KV group, with padded key tiles of 32, 64 and 128 on the card. Warp counts are respectively 2, 4 and 4 with 1 starting stage and warp MMA atoms of 16 × 8 × 16. Streaming uses 64 packed rows with 4 heads per group, 64-key prefix and 32-key boundary consumption tiles, and a CTA-local TCGEN05 path. It starts at 4 warps and 2 stages, with supply and consumer key granularity matched within each segment.
- [MEASURED, M0-GB300] The following replay used the frozen coverage source, GPU 0, 1500/3996 MHz lock, the card's scoped input generator and NCU with external clock control. Registers are reported allocations. Wavefronts are shared LSU loads plus stores per launch. The card's earlier unscoped judge passed all 21 workloads [MEASURED, job 1795797555], and the default NCU job covered wl0 [MEASURED, job 1795797663].

| Matched workload | Route | (batch, Q, KV) | CTA threads / grid | Shared bytes / TMEM columns | Registers per thread | Tensor active % | Shared LSU wavefronts |
|---|---|---:|---|---:|---:|---:|---:|
| wl1 (also wl7, wl13) | Singleton | (1, 1, 1) | 32 / 32 × 1 | 0 / 0 | 20 | 0 | 0 |
| wl0 (also wl6, wl12) | Tiny SIMT | (1, 7, 7) | 32 / 7 × 32 | 0 / 0 | 51 | 0 | 0 |
| wl10 (also wl11) | Short tensor | (1, 18, 18) | 64 / 5 × 8 | 12,288 / 0 | 70 | 0.32 | 18,400 |
| wl2 (also wl8, wl9, wl14, wl15) | Short tensor | (1, 35, 35) | 128 / 9 × 8 | 20,480 / 0 | 63 | 1.06 | 61,632 |
| wl17 (also wl18) | Short tensor | (1, 71, 71) | 128 / 18 × 8 | 36,864 / 0 | 126 | 4.19 | 208,512 |
| wl3 | Short tensor | (2, 81, 81) | 128 / 21 × 8 | 36,864 / 0 | 154 | 3.98 | 243,264 |
| wl20 | Short tensor | (5, 92, 92) | 128 / 26 × 8 | 36,864 / 0 | 154 | 4.75 | 289,600 |
| wl16 | Streaming ragged | (15, 982, 982) | 128 / 600 × 1 | 81,952 / 256 | 202 | 7.90 | 241,797 |
| wl4 | Streaming ragged | (25, 13,557, 13,557) | 128 / 6,960 × 1 | 81,952 / 256 | 186 | 36.81 | 3,091,702 |
| wl5 | Streaming ragged | (36, 12,845, 12,845) | 128 / 6,688 × 1 | 81,952 / 256 | 188 | 36.40 | 3,291,431 |
| wl19 | Streaming ragged | (10, 12,571, 12,571) | 128 / 6,360 × 1 | 81,952 / 256 | 202 | 35.40 | 2,873,539 |

- [MEASURED, M0-GB300] Each profiled route launched once per call, with zero local load and store spill sectors. The eager card reference on matched wl1, wl0 and wl3 produced 29, 31 and 57 launches respectively in the same scoped profiler setup. Its wl4 trace reached the 512-launch capture limit. It serves as the numerical comparator and the coverage tree supplies the resource signature.
- [ESTIMATE, B200 hardware limits and observed long-route allocation] The 81,952-byte streaming footprint requires shared-memory opt-in. Two such CTAs total 163,904 shared bytes and 512 TMEM columns, which makes TMEM the two-CTA ceiling. For M0 on SM100 require the occupancy calculation with allocation rounding to admit at least two CTAs for each starting route. The current student's SM100 cross-compile reported all 11 specializations compiled and a streaming peak of 202 registers/thread, 81,952 shared bytes and 256 TMEM columns [MEASURED, student iteration 0]. Recheck actual metadata at the gate.
- [MEASURED, submission 106719 mapped through card UUIDs] The failed workloads were wl5 and wl19 (streaming ragged), wl7 (singleton), and wl10 (short tensor). Include them in the smoke and full-group check. B200 coverage and speed still require official evaluation of the exact candidate source.
