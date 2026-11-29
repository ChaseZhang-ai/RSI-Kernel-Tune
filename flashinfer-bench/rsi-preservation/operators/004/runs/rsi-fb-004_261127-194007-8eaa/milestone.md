# 004_gemm_n128_k2048 milestone

## 0. Problem statement and target

- **Operator and judge** — The card defines FP16 GEMM with destination-passing entry `run(A, B, C)` and a `torch.matmul(A, B.T)` correctness reference. Use the inputs, complete workload group, and integrity checks in `eval/leaderboard/problem.json` and the timed call boundary in `window.toml`.
- **Timing reference** — [MEASURED, arch_baseline.json] The configured official B200 baseline `T_b` is 0.01047755330038524 ms for the group's CUPTI kernel-span device geomean. Its kernel and NCU fields are empty. Architecture evidence below comes from compiling and running the current student source. The definition reference provides the numerical judge.
- **Target** — [ESTIMATE, arch_baseline.json and student/governor_ledger.jsonl] The configured device target is approximately `T_b / 12.5464`.

target_ms: 0.0008351028
target_window: device

- **Hardware** — [ESTIMATE, supplied B200 hardware policy] Budget SM100 at 148 SMs. Apply 48 KiB default/static shared memory per CTA, 227 KiB per CTA with opt-in, and 228 KiB per SM. Include padding, scratch, and concurrent CTAs. Apply the 65,536-register SM ceiling, 255 registers per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs per SM, and 1,024 threads per CTA. Budget at most 512 TMEM columns per SM with allocation granularity, portable clusters of at most 8 CTAs, and 180,000,000,000 HBM bytes including harness allocations and headroom. Apply the same ceilings on local SM103.
- **Portability** — Derive device architecture at runtime. Use the queried SM count for SM-sized scheduling resources and clamp it with `FK_TARGET_SMS` when set. The M0 grids below are derived from output tiles. Use SM103 for local validation and cross-check SM100 lowering for export. Official full-card B200 SOL determines performance ranking.

## 1. Problem contract (Math Spec)

- **Inputs** — `A[M,K]` and `B[N,K]` are FP16 in the card's layout.
- **Output** — Write the caller-owned FP16 `C[M,N]` on the active stream. For each in-bounds element, `C[m,n] = sum_k A[m,k] * B[n,k]` within the card tolerance. Preserve both inputs. An empty output needs no launch.

## 2. Decision DAG + phase order

| Phase | Order | Deliverable |
| --- | --- | --- |
| M0 | D0.1 → M0-gate | Record and verify the topology of the first runnable dispatch. Close the standalone gate before any M1 decision. |

## 3. Decision details

### D0.1 Routed contraction and resource-topology contract [VERIFY: correctness]

- **Action** — Record the current green tree's destination ABI and output-tile ownership. Select the first matching row-extent preset in Worked Example. Each nonempty call uses one nonpersistent kernel. Each CTA owns its final output fragment across the full K contraction. Use the route-specific operand and retirement contracts below.
- **Purpose** — Expose independent work for short rows, use warp MMA with CTA-local K splits for intermediate rows, and reuse staged inputs across tensor-core work for sustained rows.
- **Trigger condition** — Before M1, verify every dispatch preset on the current source and check every real card view. Include the prior official failure views and the descriptor tail in Worked Example. Obtain same-tree lowering and completed-launch evidence where it is missing.
- **Cost** — Use FP32 reduction and accumulation with final conversion to FP16. The short path allocates only reduction scratch. The intermediate path pays for CTA-local operand staging and reduction scratch. The sustained path pays for shared operand rings, completion state, and TMEM residency. There is no global split workspace or cross-kernel intermediate ABI.
- **Depends on** — None.

**Intermediate consumption-path ledger** — None. The intermediate route completes its register-resident MMA partials in a CTA reduction. The sustained route drains its TMEM accumulator to the epilogue. Neither produces an operand for a subsequent MMA. The table accounts for shared storage used by original inputs, synchronization, and the terminal reduction or store. An additional MMA operand handoff or global intermediate falsifies this ledger.

**Shared-memory access and lifetime ledger** [MEASURED, current-source SM100 TTGIR/PTX and SASS audit]

| Dispatch | Buffer and consumer | Write atom | Read atom | Ownership and lifetime |
| --- | --- | --- | --- | --- |
| Empty | None | — | — | No CTA or intermediate. |
| Short | FP32 warp partials and reduction result | Scalar `STS` | Scalar `LDS` | CTA reduction scratch, live from the first cross-warp publication through the final reload. |
| Intermediate | A and B operand tiles | Global vector load followed by `STS.128` | `LDSM.16.M88.4` into warp MMA fragments | CTA-owned per-split supply, live through the corresponding operand fragment reads. |
| Intermediate | FP32 split partials and final destination-layout scratch | Scalar `STS`, including halfword stores for packed output where present | Scalar `LDS`, including halfword loads for packed output where present | Transient CTA scratch after the last contraction tile. The FP32 exchange feeds the split sum. The packed exchange feeds the destination store. |
| Sustained | A and B operand rings | `UTMALDG.2D` TMA bulk writes | `UTCHMMA` reads the shared descriptors directly | Private to the output CTA. B's transpose is a descriptor view. Retain each slot until the consumer MMA retires. |
| Sustained | TMA readiness and MMA retirement state | `SYNCS.EXCH.64`, transaction arrival, and `UTCBAR` completion | `SYNCS.PHASECHK.TRANS64.TRYWAIT` | CTA-local barrier words, live from prologue through the final drain. |
| Sustained | TMEM allocation handoff and compiler synchronization scratch | Shared result of the TMEM allocation and scalar `STS` bookkeeping | Scalar `LDS` | CTA-local control state within the launch allocation. The TMEM base is published before use and held through readback. |
| Sustained | FP16 destination-layout scratch | `STS.128` | `LDSM.16.M88.4` | CTA epilogue exchange after the operand rings retire. It consumes converted output fragments and feeds the masked global store. |

**Issue and retirement with paired live sets** [MEASURED, current-source SM100 lowering and live-register audit]

| Dispatch segment | Issue and wait relation | Simultaneously live state |
| --- | --- | --- |
| Short, feed and warp reduction | Load original inputs, form FP32 products and sum within the warp before publishing the partial. The global load dependencies and warp shuffles feed the current reduction. | Operand and address fragments, row predicate and FP32 running sums. Expire operand and product fragments when their local partial is formed. |
| Short, CTA reduction and store | Cross the CTA rendezvous after publishing partials. Finish the cross-warp sum and reload the result after publication, then convert and store. | Warp partial or final sum with exchange addresses, followed by output address, mask and converted value. |
| Intermediate, supply and contraction | Start with the current K tile for each split. Stage original operands through registers to shared memory. The consumer rendezvous follows the current tile's stores in the same beat. Read matrix fragments, issue the synchronous warp MMA, and retire the shared reads before overwriting their storage. There is no preceding-beat asynchronous prewarm in this route. | FP32 split accumulators, current load or MMA fragments, and address and predicate state. An operand fragment ends at its final warp MMA use. |
| Intermediate, reduction and store | After the final split MMA, publish FP32 partials, rendezvous before reading the exchange, and sum over splits. Convert and complete any final layout exchange before the masked store. | Split sums and reduction scratch, then output fragments and store addresses. The reduction ends the split live ranges and conversion ends each upstream FP32 result live range. |
| Sustained, prologue and steady supply | Prewarm the tile count in Worked Example. Each consumer waits for A and B for its current MMA tile, issued by the prologue or an earlier beat. Issue this tile's asynchronous MMA, then wait for the preceding MMA's retirement before overwriting its operand slot. Refill with the future tile named in Worked Example while the current MMA may execute. Suppress refills past K. | A/B rings, readiness and retirement phases, accumulator in TMEM, and temporary copy coordinates and descriptors. Permit current and retiring MMA descriptor state at the handoff, then release the retiring state. |
| Sustained, drain and store | Wait for the final MMA before TMEM readback. Release operand storage and barriers. Read back, convert, exchange the packed output layout, and store only valid rows. | A readback fragment with output addresses and predicates, then the FP16 layout scratch and store fragments. Conversion ends each readback fragment's FP32 live range. |

- **Schedule adjudication** — [SYNC: none] Both MMA routes use a uniform CTA with compiler-managed synchronization. The sustained route uses elected TMA issue and CTA-local transaction barriers without a dedicated producer warpgroup. [GATHER: none] All input addresses are affine. [PHASE: none] There are no alternating consumer warpgroups.
- **Live-set budget** — Use the segment caps in Worked Example as conservative upper bounds on non-accumulator state. The reported GPR peaks include the live register accumulators and FP32 readback where present. Within a segment, keep only the states in the table. If spilling occurs, shorten address and predicate lifetimes first, then shorten epilogue fragment lifetimes. Continued spilling or a stage reused before retirement falsifies conformance.
- **Levers** — The launch stage counts and realized prewarm below are starting values. The topology freezes the arrival and retirement dependencies. Check the same dependencies and SM100 resource limits for any later declared depth tuning.

### M0 Gate — M0-gate

1. **Entry prerequisite** [VERIFY: correctness] — Require a same-tree launch-only smoke PASS on the active stream for every real card view [MEASURED, GPU job]. Synchronize after each view to localize a launch failure. Include the ragged descriptor-tail view.
2. **Correctness and integrity** [VERIFY: correctness] — Submit the gate as a standalone row. Require the unchanged card judge and integrity checks on all views [MEASURED, gate job].
3. **Mechanism-verification line** [VERIFY: correctness] — Require a same-tree scoped probe PASS for each Worked Example preset. Match the route and grid/block geometry, verify exactly one kernel launch for each nonempty call, and check the scoped compiled operands and wait targets against the ledger. [ESTIMATE, SIMT versus warp MMA and descriptor-fed MMA] If scoped NCU is available, expect `tensor_pct = 0` for the short route and `tensor_pct > 0` for both MMA routes. The compile-and-launch probe must observe HMMA in the intermediate route and the earlier-tile TMA supply and descriptor-fed MMA in the sustained route. The configured reference supplies the timing anchor in §0 only. A wrong dispatch, added intermediate launch, operand read before arrival, or slot reuse before retirement fails the line independently of timing.
4. **Resource conformance** [VERIFY: correctness] — Verify launch shared-memory opt-in where needed, resident CTA resources within §0, and zero compiler spill or local spill traffic [ESTIMATE, the declared resident-fragment contract]. Match the CTA-local scratch and TMEM inventory and bound the coexisting fragments by the named segments. Captured lowering and SASS are evidence for the scoped probe. Routine Triton timing jobs do not supply an instruction census.

**Gate rulings** — PASS records the measured reading and job in one line. N/A removes a runtime-discovered structurally inapplicable line. DEFERRED requires measured reference reachability in the same resource envelope, measured local nonresponse, and a named receiving gate with a falsification test. The final gate settles deferred lines as PASS or INFEASIBLE. Correctness and topology completion are binary. INFEASIBLE follows §6.

## 4. Known dead ends

- [MEASURED, prior/B200_CAMPAIGN.json] The latest completed official comparison reported runtime errors on two short views, with the staged predecessor missing a tall view. Grader details were empty. See Worked Example for the exact view and source mapping. These are coverage priorities for the current source. The pending lookahead source has a separate hash.

## 5. Global correctness / performance gate

- **Correctness** — [ESTIMATE, SOL defaults in eval/leaderboard.py] Use the shipped per-view tolerance, with a default matched fraction of 0.99 and the bound `1e-2 + 1e-2 * abs(reference)`. Preserve the card's input and integrity checks.
- **Performance** — Record the complete-group device geomean against the same-window official `T_b` in §0. M0 timing is diagnostic. Rank sources by official B200 SOL with full timed workload coverage and the unchanged scoring protocol.

## 6. Rules

- **Delivery** — Build decisions have compile and scoped GPU self-checks before the standalone M0 gate. After green, use per-commit evidence and existing KEEP/REVERT tolerances. A bundled verdict covers the declared decision IDs together.
- **Recovery** — Smoke each newly mounted high-risk mechanism. If the same bundle FAILs twice in a row, unbundle it. Record a necessary temporary form with `[PLACEHOLDER: D<x>.<y> → <real form>]` and clear it with `[RESTORED: D<x>.<y>]` before closing the gate.
- **Sources and disclosure** — Use the card, current tree, measured artifacts, certified hardware KB, and public technical material. Reuse prior code only where its licence permits it. Preserve the harness. The milestone specifies decisions and parameters. Public code copying and kernel bodies in the milestone are forbidden.
- **Evidence and freeze** — Label readings [MEASURED] with their sources and estimates [ESTIMATE] with their derivations. Freeze the topology when M0 closes. M1+ uses declared levers inside that contract.
- **INFEASIBLE** — Give the metric-by-metric comparison and the reachability counter-proof. [ESTIMATE, policy threshold] The ruling requires `cause_class: INFEASIBLE`, BLOCKED reachability, and `floor_opt > target × 1.20`.

### B. Tightness rules for performance metric lines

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

[MEASURED, eval/leaderboard/problem.json] The group has 25 workloads with `N=128` and `K=2048`. [MEASURED, B300 job 1795813179 and student/status.jsonl] The current source at commit `50af8d7babf7e64b421103ab40896219221c865f` passed the full group on B300. [MEASURED, B300 probe job 1795812726] The descriptor tail probe returned zero maximum difference for the same row remainder as `wl19`. These are local correctness observations.

[MEASURED, current-source Triton 3.6.0 SM100/SM103 compile and SM100 cubin audit] The eight presets compile on both targets with the same dynamic shared-memory and TMEM allocations. Shared bytes below are compiler launch metadata. The SM100 cubins report zero stack/local bytes. [ESTIMATE, B200 ceilings and conservative register allocation rounding] Resident blocks are upper bounds using the strictest of the register, warp, thread, shared, and TMEM limits. Round register allocation by warp and include shared-memory allocator overhead in the residency check.

| Dispatch range | Tile / splits | Warps / starting stages | Dynamic shared bytes / TMEM columns | Resident CTAs/SM upper bound |
| --- | --- | --- | --- | --- |
| `M=1` | 1 row × 1 col | 4 / 1 | 16 / 0 | 16 |
| `2 ≤ M ≤ 8` | 2 rows × 1 col | 4 / 1 | 32 / 0 | 16 |
| `9 ≤ M ≤ 64` | 8 × 8 × 64 / 8 | 8 / 1 | 16,384 / 0 | 6 |
| `65 ≤ M ≤ 256` | 16 × 8 × 64 / 8 | 8 / 1 | 24,576 / 0 | 4 |
| `257 ≤ M ≤ 512` | 16 × 16 × 64 / 8 | 8 / 1 | 32,768 / 0 | 4 |
| `513 ≤ M ≤ 2047` | 16 × 32 × 64 / 4 | 4 / 1 | 24,576 / 0 | 6 |
| `2048 ≤ M ≤ 9216` | 64 × 128 × 128 / 1 | 4 / 3 | 147,504 / 128 | 1 |
| `M > 9216` | 128 × 128 × 128 / 1 | 4 / 3 | 196,656 / 128 | 1 |

- **Geometry** — [ESTIMATE, CTA ownership and measured preset values] The short grid is `(N, ceil(M/row_tile))`. The intermediate grid is `(N / BN, ceil(M/BM))`. The sustained grid is `(ceil(M/BM),)`. The split count is internal to its CTA. The compiler uses 32 threads per warp.
- **Sustained schedule** — [MEASURED, SM100 TTGIR/PTX and SASS] Both presets prewarm tiles 0 and 1. After MMA 0, issue the copy for tile 2. In steady state at MMA tile `t`, wait for that tile's previously issued copy, issue MMA `t`, wait for MMA `t−1`, and refill its ring slot for tile `t+2` where in bounds. A/B use three slots each, with three readiness and two MMA-retirement barrier words. The two launch allocations require shared-memory opt-in. The split presets issue four or eight synchronous K tiles per split depending on the split count.
- **Segmented bound readings** — [MEASURED, SM100 cubins, `nvdisasm` live range counts] Entries are peak live GPRs per thread / peak live uniform GPRs. Peaks are reported independently per segment. Short cuts are first shared store and first FP16 conversion. Intermediate cuts are end of the final MMA and first FP16 pack. Sustained cuts are first TMEM read, first epilogue matrix reload, and first destination store. These are static live-range readings for this source, separate from launch register allocation.

| Preset in dispatch order | Feed and contraction | Reduction or readback/pack | Layout/store or exchange | Store tail |
| --- | --- | --- | --- | --- |
| Short, 1 row | 24 / 11 | 8 / 6 | 4 / 2 | — |
| Short, 2 rows | 27 / 9 | 10 / 5 | 8 / 6 | — |
| Intermediate, 8 × 8 | 34 / 9 | 13 / 6 | 11 / 6 | — |
| Intermediate, 16 × 8 | 53 / 7 | 20 / 6 | 12 / 6 | — |
| Intermediate, 16 × 16 | 62 / 9 | 28 / 6 | 14 / 6 | — |
| Intermediate, 16 × 32 | 74 / 8 | 42 / 7 | 22 / 7 | — |
| Sustained, 64 × 128 | 39 / 47 | 70 / 9 | 46 / 8 | 45 / 32 |
| Sustained, 128 × 128 | 71 / 47 | 133 / 9 | 86 / 8 | 71 / 32 |

- **Official coverage context** — [MEASURED, prior/B200_CAMPAIGN.json and card view map] Submission 107457 on source `670cfc765d77d2d909edd92f19bfebf55b4f457c0033e42297538ee2da73464f` timed 23 of 25 workloads and reported runtime errors on `wl1` (`M=1`) and `wl13` (`M=4`). Submission 107430 on source `2da948b553f63006009e383e4338e6092f64640ca9486845f37a94a5dfe36a54` timed 24 of 25 and missed `wl19` (`M=14915`, 67 valid rows in its last current-route tile). Inspect those views first on the current source. Submission 107489 is recorded as pending, with a different source hash and deeper staged presets. The archive records the B200 leader at 0.894803 SOL and has no confirmed full-coverage campaign score.
