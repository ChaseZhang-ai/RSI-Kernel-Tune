# Ragged causal grouped-query attention milestone

## 0. Problem statement and target

target_ms: 0.000109712
target_window: device

- Deliver the frozen SOL-ExecBench ragged causal grouped-query attention card. The eager card definition is the correctness judge. The official architecture reference is the board's B200 scoring baseline `T_b`, with a **0.09891694713202798 ms** group geomean [MEASURED, `arch_baseline.json`]. The configured stop threshold above is from `task/task.toml` and `student/governor_ledger.jsonl` [ESTIMATE, configured threshold]. Both refer to the device window specified by the card.
- Enforce the B200 envelope in `prior/HARDWARE.md` on both targets, including the effective limit for concurrent CTAs, allocation granularity and allocator headroom. Size any SM-scaled grid, split or workspace by the queried SM count capped by `FK_TARGET_SMS` when set. Use GB300 for launch, correctness and diagnostic profiling, and official B200 full-workload SOL for ranking.

## 1. Problem contract (Math Spec)

- `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` writes both destinations. The card uses token-major BF16 Q, K, V and output, I32 request offsets and per-query-head FP32 LSE. Contiguous groups of query heads share the corresponding KV head.
- Within a request, query row \(i\) can see keys \(j\) with \(0 \le j < L_{kv}\) and \(j \le i + L_{kv} - L_q\). Apply `sm_scale` to each visible QK dot product. Output is the softmax-weighted sum of V. LSE is the base-two logarithm of the sum of the natural exponentials of the scaled visible scores.
- Empty KV leaves zero output and negative-infinite LSE. A fully masked row within a nonempty KV request has NaN output and negative-infinite LSE. Empty Q writes no elements.

## 2. Decision DAG + phase order

| Phase | Goal and decisions | Closing gate |
|---|---|---|
| M0 | D0.1 establishes the resource topology and runnable contract together so route selection, scratch ownership and runtime prerequisites describe the same binary. | M0-gate |

- **Open reference gap** — The official B200 reference is timing-only. Its `kernels` and `ncu` fields are empty in `arch_baseline.json`. Reference launch grids and blocks, route selection, SMEM/TMEM, register and spill bills, operand-exchange and wait schedules, segment liveness, and tensor and stall counters are unknown. Use matched candidate evidence for the topology checks and the reference for device time and workload coverage. Establish workload-matched B200 reference signatures before claiming topology parity.

## 3. Decision details

### M0 — Runnable dispatch and resource topology

#### D0.1 Certify the fused dispatch resource topology [VERIFY: correctness] [VERIFY: ncu-direct]

- **Action** — Certify each existing dispatch route's CTA ownership, operand exchange, workspace and resource lifetimes using a matched launch and its SM100 lowering.
- **Purpose** — Establish one fused compute launch per nonempty call with both final outputs, CTA-local intermediates and no operator workspace. Separate specialization, launch and numerical failures before any tuning so the strongest incomplete official candidate has a concrete path to full coverage.
- **Trigger condition** — Audit the current delivery before M0 closes. Replay the strongest incomplete submission's sole failing workload first and then the latest completed submission's three failures in the order in Worked Example. Identify the failing export by source hash and use exact card inputs. Record actual shape, request offsets, strides, dtype, alignment, architecture, opt-in shared-memory prerequisites, route, compiler/runtime versions, launch dimensions and synchronized errors or output verdicts. Distinguish SM100 lowering, first synchronized launch, both-output comparison and the card's warm timed replay. Use the official B200 evaluator for the SM100 runtime verdict. Use descriptor-ineligible packed cases as controls for failures that follow descriptor eligibility [ESTIMATE, matched-route diagnostic]. A reproducible paired discrepancy falsifies the affected route or prerequisite and gives the next coverage repair its scope.
- **Cost** — Scalar routes spend warp reductions and registers. Shared-exchange tensor routes spend operand, probability and layout scratch. Larger packed routes add async shared stages and TMEM. Descriptor routes add a TMA ring, barriers and warp partitions. Charge padding, compiler-reserved space and stack, all concurrently resident TMEM allocations and any launch scratch to the matching route. The verification runs outside the measured call.
- **Depends on** — Frozen card ABI and B200 resource envelope.

**Dispatch and intermediate consumption ledger** [MEASURED, candidate launch, lowering and binary artifacts in Worked Example]

- Dispatch by general properties in this order for nonempty Q: supported and aligned descriptor route for long inputs, singleton, tiny one-request, other short one-request, then packed ragged. Empty Q bypasses launch [MEASURED, delivered entry contract]. Ragged routes resolve request bounds on CTA entry and use affine spans within the selected request [GATHER: none]. The descriptor route has one softmax consumer group [PHASE: none].
- QK and PV tensor instructions take BF16 operands and use FP32 accumulation. Scalar reductions use FP32 arithmetic, and LSE remains FP32 across routes. The SM100 tensor paths lower to HMMA or TCGEN05 from BF16. Packed INT4 storage, native INT4 arithmetic and NVFP4 arithmetic are absent from the measured binaries [MEASURED, matched SM100 PTX and disassembly].

| Route and consumer | Ownership and intermediate ruling | Shared inventory and write → read atoms |
|---|---|---|
| Singleton and tiny | One query head for a row. Warp reductions form the score and, for the multi-key branch, normalization and weighted V. MMA-to-MMA consumption is absent. | No shared exchange on the sampled launches. |
| Short single-sequence and short packed, PV | Separate query-row tiles per head on single-sequence and per KV group on packed. QK accumulates FP32 scores in registers with query rows on M and keys on N. PV uses BF16 probabilities with the same query rows on M and keys on its reduction axis. Different lane assignments require the observed shared exchange [SOURCE: smem]. Packed carries FP32 C in registers. | Q and K use vector STS → LDSM. V uses vector STS → transposing LDSM. Probability uses STSM → LDSM. Scalar STS → LDS supports row reductions. STSM → vector LDS supports output reorder. |
| Larger packed, full-prefix and masked PV | One request tile and KV group. Both PV consumers take BF16 A from TMEM after FP32 QK score readback and softmax. Query rows including heads remain on M and keys become the PV reduction axis. Keep FP32 C in TMEM with register readback for rescale and output. | Q stays shared and uses vector STS → TCGEN05 descriptor. K and V use LDGSTS → TCGEN05 descriptors. Charge async completion and reuse of reduction and output layout scratch. Output reorder uses vector STS → LDSM. Where emitted, LSE reorder uses STSM → LDSM. |
| Descriptor-backed, stream and drain PV | One request tile and KV group with supply, matrix and softmax roles. Stream and drain consume BF16 A directly from TMEM in the same row/key orientation as larger packed. Keep separate FP32 QK score and PV C allocations in TMEM. | Rank-specific TMA bulk writes Q and K/V → TCGEN05 shared descriptors. Include Q completion, K/V ready and free slots, score/probability/output completion and partition arguments. Shared scalar or vector STS → LDS handles predicate and argument exchange. |

**Issue order and segmented resource accounting** [MEASURED, delivered source schedule and compiled route artifacts in Worked Example]

| Route | Wait targets, coexisting state and release points |
|---|---|
| Singleton and tiny | Reduce the current row's QK before using its score. The one-visible-key branch needs only reduction state and its V face. The multi-key branch retains current-row score and normalizer through the V reduction. No inter-tile state persists. |
| Short single-sequence and short packed | Current QK feeds normalization, BF16 packing and current PV. Pre-conversion score state dies at normalization and packing. Retain row state, current operands and the carried C where applicable. Short packed completes its prior PV before rescaling C for the current update. |
| Larger packed | Prime K before first QK. Prefix lookahead may stage the next K while the current QK is in flight. Current QK completes before score consumption. Retire prior PV before rescaling C and reusing the probability slot. Preserve only current and lookahead stages, current row state and addressing, and the current score-to-probability working set. Drain prior async reads before boundary-stage reuse and retire final PV before readback. |
| Descriptor-backed [SYNC: mbarrier-pipeline] | Prime Q and initial K/V slots. The matrix role waits for the current K/V tile and previous score readback before writing current scores. It consumes the previous tile's probability and V in steady state and the final tile's probability and V in the drain. Softmax waits for current scores, signals readback, and can update row statistics while prior PV is in flight. It waits for that prior PV before rescaling C or reusing the probability slot. Supply reuses a slot only after the previous occupant's PV finishes. The epilogue waits for final PV. Count score or probability conversion state, row statistics and C readback only through their consuming segments. |

- The compiled register and frame bill in Worked Example gives a conservative upper bound on per-thread working words in each row when accumulator words are also charged [ESTIMATE, general registers plus frame bytes divided by word size]. Charge separately allocated SMEM and TMEM in their own budgets. Establish tighter non-accumulator peaks only from matched segment liveness evidence. On unexpected local-memory traffic, shorten the first unnecessary address, mask or conversion lifetime before proposing a topology change. An unmatched operand path, incorrect wait target, resource overrun or failed synchronized output replay falsifies conformance.

#### M0 Gate — M0-gate

1. **Entry prerequisite** [VERIFY: correctness] — Obtain a passing whole-machine smoke certificate on the gate tree. Lower and synchronize each delivered route on exact card inputs and exercise the descriptor-ineligible packed cases separately. Attach the matched SM100 compile report and distinct SM103 launch report. Record any actual SM100 runtime verdict separately.
2. **Correctness** [VERIFY: correctness] — Both outputs and all integrity checks pass on the unchanged full card. Every workload must have positive finite device timing, matching reference coverage [MEASURED, `arch_baseline.json`]. Report the device group time on the standalone gate row. Official B200 coverage is established by the exact export's B200 result.
3. **Architecture conformance** [VERIFY: ncu-direct] — Match the per-route launch count, grid, CTA geometry, shared footprint and scratch inventory in Worked Example at the measured starting configuration. Verify TMEM and aggregate B200 resource ceilings against the SM100 bill. Record compiler allocations as evidence. A work-to-CTA or resource mismatch requires attribution before closing.
4. **Mechanism-verification line** [VERIFY: correctness] — Require the route-matched launch probe verdict and the operand handoff check for the matching SM100 lowering. Verify that scalar rows take the warp reduction route, short tensor rows use the shared probability exchange, and larger tensor rows use TMEM A, including the descriptor stream and drain. A failed launch, output or exchange check keeps this line open.
5. **Mechanism-verification line** [VERIFY: ncu-direct] — On matching local scopes, require zero tensor activity on scalar routes and positive activity on tensor routes [ESTIMATE, the scalar paths issue no MMA and the tensor paths issue MMA on the nonempty scopes]. Record `stall_barrier` on the descriptor routes to attribute a possible broken ready/free or prior-tile handoff. The timing-only reference supplies no stall band. Use the synchronized handoff probe for acceptance.

**Four-state ruling**

- **PASS** — Record the measured job or probe and result on one line.
- **DEFERRED** — Require measured reference reachability in the same resource envelope, measured local non-response with a mechanism explanation, and a named later gate with a falsification test. Correctness and topology conformance are rigid. Resolve deferred lines by the last structural gate.
- **INFEASIBLE** — Apply the metric-by-metric comparison and counter-proof in §6.
- **N/A** — Remove a line only when runtime evidence establishes structural inapplicability.

## 4. Known dead ends

- The official runtime-error details supplied for the prioritized records are empty. Local correctness and SM100 compile-only coverage leave the official launch failure open. Avoid repeating prior tiny head-pair trials and the already pending one-visible-key export as new hypotheses. See the submission and specialization records in Worked Example.

## 5. Global correctness / performance gate

- Use the frozen card tolerances, workload group, integrity checks and `window.toml` device timing protocol. Use the B200 reference and configured stop threshold in §0. Compare official SOL only for results tied to their exact sources and require full coverage for promotion.
- Attribute high shared-memory traffic with bank conflicts to the layout and with clean bank-conflict counters to extra staging, repeated stores or scalarization. Look at route-matched local load/store sectors for spill attribution and at descriptor handoffs when tensor activity disappears.

## 6. Rules

- Choose delivery granularity within the DAG and file the gate on its own row. Before first green, deliver with compilation and local GPU probe self-checks and record NEUTRAL. Smoke-test each newly mounted high-risk mechanism separately. If the same bundle fails whole-machine twice in a row, unbundle and use the triggered placeholder and restoration ledger in POLICY §3.
- After green, attach one whole-machine reading per code delivery. A notes-only gate row can reuse the same tree's KEEP reading. Record shared budgets and joined IDs for multi-decision deliveries and settle companion-group performance at the closing gate. Freeze the signature and resource topology on M0 acceptance. Stage and layout-mode values in Worked Example are measured starting values.
- Mark observed values [MEASURED] with their job, artifact or baseline, and derived bounds [ESTIMATE] with their basis. Read supplied card and workspace sources, licensed prior material and certified hardware KB. Keep hidden optimized source sealed, reject copied online code and preserve the card and official integrity checks.
- For INFEASIBLE, provide a metric-by-metric reference comparison and reachability counter-proof in the diagnosis. The driver stops on an INFEASIBLE diagnosis with BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, template A.6 margin].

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

- The frozen definition uses 32 query heads, 4 KV heads and head dimension 128 [MEASURED, `eval/leaderboard/problem.json`]. The judge uses the frozen per-workload tolerance configuration, nonfinite handling and integrity checks in `eval/leaderboard.py`.
- Official replay order [MEASURED, `prior/B200_CAMPAIGN.json`, live official feedback and card UUIDs]. Submission **107416**, the strongest incomplete result at **0.857106 SOL**, timed **14/15**, with sole `RUNTIME_ERROR` on **wl0** (`ebf7188b-4b31-4746-b57b-fa25b53f5e3e`). Next replay the three runtime errors from the latest completed **107675**, **0.726489 SOL**, **12/15** timed, in order **wl5** (`5c51d2e8-4c3e-42db-8f9c-73c09ab81e29`), **wl10** (`53aaac2c-44a8-478e-ad97-96cb90372730`), and **wl14** (`b3445888-8668-4721-9359-9da119ab9f34`). Submission **107727** is the pending one-visible-key trial from the measured KEEP. The public leader is **0.965848 SOL** and this campaign has no verified full B200 result.
- Local controls replayed the exact SHA-256-matched exports for the two completed submissions [MEASURED, `/tmp/rsi-d01-coverage.8fHKyON6/{107416,107675}/{sm103.log,sm100.log,sm*.resources}`]. All four reported failures synchronized and passed the two-output judge on GB300, and all four compiled for SM100. On those SM100 builds, 107416 wl0 chose the one-warp tiny route with three compiler stages and no shared memory. 107675 wl10 chose the two-warp head-pair route with one compiler stage and 2,048 dynamic shared bytes. The two 107675 descriptor failures compiled with the same geometry and dynamic shared/TMEM bills as their KEEP counterparts below. wl5 used a 48-byte stack frame versus 64 bytes on KEEP. These controls leave the first failing stage on the official evaluator unresolved.
- Candidate KEEP `0748180b0cccf87af63a10f4ba63a3e8ec05c79b`, source SHA-256 `f6b4b0ac5a28650562da7228bf41f68e30f98d0955ea6c6fd51e1be34f556a60`, passed the local full group at **0.0086 ms** device geomean [MEASURED, `student/status.jsonl` and `run.log`]. The tiny memcheck returned PROBE PASS [MEASURED, `run.log` and `notes/probe_tiny_memcheck.py`]. The route replay synchronized and compared both outputs with the card checker on **15** official inputs and **2** value-identical strided-Q variants on GB300. The same signatures produced SM100 binaries with Triton **3.6.0** [MEASURED, `/tmp/rsi-d01-coverage.8fHKyON6/{sm103.log,sm100.log,sm*.resources,sm*.ptx,sm*.sass}`]. This probe's contiguous tiny SM100 build used **46** registers/thread. The earlier delivery ledger recorded **60** on its build [MEASURED, `student/status.jsonl`]. Both are compiler observations. Official SM100 launch and correctness for this export await its B200 result.
- For the prioritized official inputs, harvested Q/output strides are `(4096,128,1)`, K/V `(512,128,1)`, LSE `(32,1)` and offsets `(1,)`. All tensor bases have zero residue mod 16 in the local replay. wl0 and wl10 use offset vectors `[0,6]`. Use the full wl5 and wl14 offset vectors recorded in the probe and the card artifacts [MEASURED, `sm103.log`]. The descriptor route also requires contiguous input and output tensors, positive KV, a Blackwell runtime and at least 161 KiB of opt-in shared-memory capability as checked by the delivered entry point [MEASURED, delivered source and matching launch probe]. Record any mismatch against these prerequisites on official replay.

**Route/resource replay** [MEASURED, the synchronized GB300 and compile-only SM100 logs above]. Shared figures give cubin-reported extra allocation plus Triton dynamic bytes. The stack figure is per thread, and all rows compiled with one CTA per cluster and zero global and profiler scratch.

| Workloads | Requests / Q / KV | Route and starting query × key tile | Warps / compiler stages | Grid | Extra + dynamic shared B/CTA | TMEM columns/CTA | SM100 registers / stack B per thread | B200 resident CTA upper bound [ESTIMATE] |
|---|---:|---|---:|---|---:|---:|---:|---:|
| wl1, wl7, wl11 | 1 / 1 / 1 | Singleton | 1 / 3 | 32 | 0 + 0 | 0 | 20 / 0 | 32 |
| wl0, wl6, wl10 | 1 / 6 / 6 | Tiny, 1 × 8 per head | 1 / 1 | 6 × 32 | 0 + 0 | 0 | 46 / 0 | 32 |
| wl2, wl8, wl9, wl12, wl13 | 1 / 34 / 34 | Single-sequence, 16 × 64 per head | 4 / 1 | 3 × 32 | 1,024 + 20,480 | 0 | 64 / 0 | 8 |
| wl3 | 3 / 172 / 172 | Short packed, 2 × 64 per KV group | 4 / 1 | 87 × 4 | 1,024 + 22,528 | 0 | 146 / 0 | 3 |
| wl14, strided Q | 15 / 969 / 969 | Larger packed, 8 × 64 per KV group | 4 / 3 | 134 × 4 | 1,024 + 115,712 | 256 | 240 / 0 | 2 |
| wl5, strided Q | 27 / 12,251 / 12,251 | Larger packed, 16 × 64 per KV group | 4 / 3 | 791 × 4 | 1,024 + 132,096 | 256 | 255 / 136 | 1 |
| wl14 | 15 / 969 / 969 | Descriptor, 16 × 64 per KV group | 8 / 3 | 296 | 1,024 + 98,620 | 256 | 255 / 0 | 1 |
| wl4 and wl5 | 33 / 16,294 / 16,294 and 27 / 12,251 / 12,251 | Descriptor, 16 × 128 per KV group | 8 / 3 | 4,196 and 3,164 | 1,024 + 164,156 | 512 | 255 / 64 | 1 |

- The descriptor specializations use a two-slot K/V ring, four softmax warps and a logical supply warp and matrix warp in the compiled CTA [MEASURED, delivered schedule and matching cubins]. The residency column is the minimum of the B200 CTA, warp, thread, rounded-register, shared and TMEM ceilings [ESTIMATE, SM100 bill and `prior/HARDWARE.md`]. Apply any tighter effective limit. Charge all buffers against the 48 KiB default/static and 227 KiB opt-in CTA ceilings and 228 KiB shared per SM. Apply the 512-column TMEM ceiling, 65,536 registers per SM, 255 registers per thread, 64 warps, 2,048 threads and 32 CTAs per SM, 1,024 threads per CTA, the portable eight-CTA cluster bound and 180,000,000,000-byte HBM budget, including allocator headroom [ESTIMATE, hardware envelope]. The local scheduling cap is 148 SMs [ESTIMATE, B200 envelope and replay setting].

**Scoped GB300 mechanism observations** [MEASURED, `/tmp/rsi-d01-coverage.8fHKyON6/{ncu.csv,ncu.log}`]. Medians of three launches per scope. NCU reported zero application static shared bytes on every scope and the dynamic values in the resource table. The extra cubin shared allocation is charged separately for the B200 budget.

| Scope | Tensor % | Barrier stalls per active issue | Local load / store sectors |
|---|---:|---:|---:|
| wl0, wl1 and wl10 | 0 | 0 | 0 / 0 |
| wl2 | 1.30 | 0.50 | 0 / 0 |
| wl3 | 3.36 | 0.47 | 0 / 0 |
| wl4 | 24.36 | 2.01 | 7,393,792 / 6,103,944 |
| wl5 | 24.02 | 2.00 | 5,102,720 / 4,228,368 |
| wl14 | 5.16 | 4.86 | 0 / 0 |
| wl14, strided Q | 7.08 | 0.45 | 0 / 0 |
| wl5, strided Q | 16.30 | 0.53 | 5,281,408 / 1,457,984 |
