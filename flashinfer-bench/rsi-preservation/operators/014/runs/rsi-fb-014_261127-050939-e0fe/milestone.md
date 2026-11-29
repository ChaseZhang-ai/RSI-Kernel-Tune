# rsi-fb-014 milestone

## 0. Problem statement and target

target_ms: 0.6686991868373053
target_window: device

- Implement batched grouped-query causal prefill over a paged KV cache in Triton. The frozen destination-passing entry point and workload group are in `eval/leaderboard/problem.json`.
- [MEASURED] The architecture timing anchor is the SOL-ExecBench B200 scoring baseline `T_b` at 0.8024390242047663 ms, the group geometric mean in the CUPTI kernel-span window. The configured 1.20× equivalence ratio gives the stop threshold above. The eager definition is the correctness oracle. `arch_baseline.json` and `student/governor_ledger.jsonl` record the timing anchor and stop threshold.
- The architecture timing anchor has no NCU signature or kernel inventory in the supplied record. The initial topology comes from the shipped starter. The M0 mechanism line uses a launch-and-layout probe with predicates derived from that topology.
- Develop on GB300 and grade on B200. Use the driver-locked clocks and runtime compilation for the actual device. Query capability and SM count for any resource-sensitive launch choice. Verify an SM100 build and B200 execution for official coverage. If a GPU job confirms that an SM103 feature cannot lower or run on SM100, use the compatible same-contract Triton route on SM100 and verify both routes.

## 1. Problem contract (Math Spec)

- Frozen entry point `run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)`. Write both destinations in place. Q, K, V and output are BF16, the offset arrays and page IDs are INT32, and the scale and LSE are FP32.
- For a request with query length \(L_q\) and KV length \(L_k\), query position \(i\) sees the first \(c=\min(L_k,\max(0,i+1+L_k-L_q))\) KV tokens of that request. Resolve each token's physical page from the request's `kv_indices` segment. Query head \(h\) maps to KV head \(\lfloor h/(H_q/H_{kv})\rfloor\).
- For each visible key \(j\), let \(s_j=\mathrm{sm\_scale}\,\langle Q_{i,h},K_{j,\lfloor h/(H_q/H_{kv})\rfloor}\rangle\). The output is the softmax-weighted sum of the corresponding V vectors. LSE is \(\ln(\sum_j e^{s_j})/\ln 2\). A row with no visible key writes zero and negative infinity in the respective destinations. Empty query intervals own no output.

## 2. Decision DAG + phase order

**Phase order** — M0 only.

**M0 construction order** — D0.1 → M0-gate. D0.1 is eligible at iteration zero. Inspect and verify the shipped `kernel.py` in the student checkout. Record the decision after its build self-check even if the seed satisfies the decision without a source change. Keep the smoke and mechanism job evidence with the delivery. Submit the gate in a separate row.

## 3. Decision details

### M0 — Foundation and first runnable delivery

#### D0.1 Verify the seeded paged-attention foundation

- **Action** — Bring up the shipped Triton dispatch with the frozen DPS contract, request-local causal ownership, base-two LSE, and the short and long routes in the topology below. [VERIFY: correctness]
- **Purpose** — Give the first evaluation a complete, launchable producer–consumer path with disjoint output ownership, including queries whose visible prefix is empty.
- **Trigger condition** — Select this decision on the fresh lineage. Dispatch uses input extents according to the Worked Example. Request boundaries and physical pages come from the input tensors.
- **Cost** — The short path pays indirect page reads. The long path pays a gather launch and per-call BF16 scratch for both packed operands, reused across query tiles. Tiled attention carries FP32 row statistics and a resident FP32 output accumulator.
- **Depends on** — None.

**Algorithm and launch topology**

| Route | Ownership and data flow | Numerical contract |
| --- | --- | --- |
| Single query | A CTA owns one query head and reduces over the visible page list. | FP32 score, weight, and value reductions. |
| Short KV | A CTA owns one eligible query position for a KV group and serves that group's query heads. A disjoint region of the grid writes the empty prefixes. | Direct FP32 reductions for tiny prefixes. Otherwise stream KV tiles with BF16 matrix operands and FP32 online maximum, normalization sum, and output accumulator. |
| Long KV | Gather K and V into head-major packed scratch, then assign each attention CTA a request-local query tile and a KV group. The query tile stays resident while packed K/V stream across the visible interval. | BF16 matrix operands and FP32 online maximum, normalization sum, and output accumulator. Convert the transient weights to BF16 for the value dot and write FP32 LSE. |

- [GATHER: serial] A page ID determines the K/V load address in its own gather tile. ID loads are batched within the tile. Independent tiles and CTAs provide concurrency while each tile waits for its own IDs. The long path resolves all pages in the separate gather launch, so the attention kernel reads by packed ordinal.
- [SYNC: none] The dense handoff is ordered by the same CUDA stream. The Triton source assigns no separate producer warp role. [PHASE: none] Each CTA advances one consumer phase.
- Intermediate consumption-path ledger. There is no direct MMA accumulator-to-MMA operand alias. The score tile and the value dot's probability operand both use query rows by key columns. Reduction, exponentiation and conversion produce a transient operand for each value dot. Its compiler-managed lowering is part of the Triton build and carries no dedicated operator-managed shared exchange buffer or pinned instruction operand source.
- Shared-memory and live-set contract. Triton owns operand staging and layout temporaries for the selected dots. The score segment carries resident Q, the current K/V tile, row statistics and the output accumulator. The value segment carries the V tile and converted weights alongside the resident state. Release the FP32 weight tile after its reduction and conversion. Only the resident query, row statistics and output accumulator persist across KV tiles. Lower and launch the native tile layout at the Worked Example values. Capture compiler resource readings for diagnosis if the tile exceeds the device envelope.

**Cross-kernel intermediate ledger**

| Intermediate | Producer and layout | Allocation and initialization | Consumer and ordering |
| --- | --- | --- | --- |
| Packed K and packed V, BF16 | Gather writes both in KV-head × logical page ordinal × head dimension order with global stores. | The host allocates both for the call. The gather fills every valid element before any consumer reads it. | Dense attention reads by packed ordinal through Triton descriptors on the producer's stream. |

**Build self-check** — Exercise the current entry point with the frozen card's inputs and allocated DPS outputs. Use the helpers in `eval/leaderboard.py` to load each workload view, generate inputs and allocate outputs. Synchronize after each call. In separate targeted checks, capture the custom-kernel launch order for each route and check the actual gather output against indexed K/V on the long-route example. Repair any failing path within the contract and repeat the affected smoke before delivery.

#### M0-gate — Mandatory Gate

- [ ] **Whole-machine smoke prerequisite** — A passing GPU probe on the delivered kernel confirms successful lowering and launch completion at real card shapes for the single-query kernel, short-KV kernel and the packed gather plus dense-attention pair. Record the probe job ID. The smoke only checks launch completion.
- [ ] **Correctness** [VERIFY: correctness] — The frozen card reports PASS on both outputs on every group member using §5. Submit `M0-gate` alone for the driver to run the full evaluation.
- [ ] **Mechanism-verification line** — [VERIFY: correctness] On the delivered kernel, trace the route examples in the Worked Example. The custom launches per call must match the listed topology, including gather before attention on the long route. A GPU check of the gather kernel on the long-route inputs must show exact agreement for packed K and V with the card's page IDs, with zero mismatched elements [ESTIMATE, the gather copies BF16 values unchanged]. This probes the indirect data path in place of a `stall_long_sb` band because the architecture reference has no such reading. A launch-order mismatch or a packed value mismatch falsifies the topology line.
- [ ] **Data-flow continuity** [VERIFY: correctness] — For a visible page on the long route, change only its V data using fresh probe inputs and repeat the full call. At least one corresponding finite output must change [ESTIMATE, a nonzero value perturbation with positive aggregate softmax weight], and the finite LSE values must remain equal because Q and K are fixed. Use a perturbation large enough to survive the destination dtype rounding.
- [ ] **Device-window coverage** [VERIFY: correctness] — Record a finite positive device-time reading for every workload with the unchanged card. The M0 reading establishes the first runnable measurement. The global stopping threshold belongs to §5.

**Gate ruling** — A clean PASS takes one `PASS: <mechanism> [MEASURED, job N] <result>` line per check. A DEFERRED line requires all three findings: the reference meets the line within the same measured resource envelope, measured local levers leave it unresponsive with a mechanism explanation, and a named later gate owns a planned lever that can falsify the explanation. M0 has no receiving phase. For INFEASIBLE, apply §6. Use N/A only to remove a line found structurally inapplicable at runtime. Correctness and structural completion are binary. A passing end-to-end time with a missing mechanism keeps the gate open for attribution.

## 4. Known dead ends

The student trajectory is empty. The recorded iteration-zero exhaustion preceded evaluation.

## 5. Global correctness / performance gate

- Use the frozen SOL-ExecBench judge on each workload and both outputs. The card requires a matched fraction of at least 0.99 under \(|y-y_{ref}|\le 0.01+0.01|y_{ref}|\), with its shape, dtype and sanity checks. Matching negative infinities are accepted. These are card configuration values from `eval/leaderboard/problem.json` and `eval/leaderboard.py`.
- The run target is a PASS with a complete device-window geometric mean at or below 0.6686991868373053 ms, derived from the [MEASURED] B200 baseline of 0.8024390242047663 ms and the ledger ratio. Record the timer source with the reading. A missing or nonpositive sample leaves group coverage incomplete and calls for timing or launch diagnosis. Use official B200 results for comparison with public scores.

## 6. Rules

- Only the phase decisions authorize deliveries. Choose commit granularity within a phase, name each ID joined by `+` for a bundle and state its shared resource costs. Submit the gate as its own row. Before first green, record build sub-steps as NEUTRAL and use GPU probes for local checks. After green, attach the whole-machine reading or the driver-reused reading to each delivery. Use `[MEASURED, job N]` for observations and `[ESTIMATE]` with a derivation for expectations. Source the fixed interface and starting parameters from the card and the starter.
- Mount new launch-sensitive mechanisms singly and smoke after each mount. If the same bundle fails twice, unbundle before retrying. For a triggered temporary conservative form, record `[PLACEHOLDER: <decision id> → <required form>]` at delivery and `[RESTORED: <decision id>]` when the required form is restored. Clear the placeholder ledger before the gate. Attribute a failed bundle to its composite ID until an unbundled reading identifies a member.
- Read the current workspace's `kernel.py`, the frozen evaluator and card, this milestone, the configured architecture KB and the explicitly supplied `prior/` materials. Follow the student harness's repository and network access rules. Oracle files, sealed payloads, other branches and equivalent external kernel implementations are forbidden. The prior manifest marks the seed license unknown. Work from the already-shipped `kernel.py` and require a permitting license for any imported code. Do not copy online code into the milestone, the KB or probes. An L0 violation voids the iteration.
- INFEASIBLE requires a metric-by-metric reference comparison and a reachability lower bound. The driver stops through a meta diagnosis of INFEASIBLE only when reachability is BLOCKED and the lower bound exceeds the target by its configured factor. The current diagnosis is OPEN.

**Performance metric tightness** (template §B)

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

- Card constants from `eval/leaderboard/problem.json` are 32 query heads, 4 KV heads, 128 head elements, one token per page, and 30 group members. Each KV head serves 8 query heads. Local development uses GB300 SM103 with 152 SMs. Official scoring uses B200 SM100 with 148 SMs. The local card uses 1500 MHz graphics and 3996 MHz memory clocks.
- Starting values from the shipped `kernel.py` (source parameters). First select the single-query path for one request with one query and more than 2 and at most 64 pages. It uses one CTA per query head and 4 warps. Otherwise select short KV below 256 total page indices. Its streamed KV tile is 32 keys, the query-head axis pads to 16 for the dot, and the direct reduction covers prefixes of up to 2 keys. The empty-row region uses 4 rows per CTA and 8 warps for fewer than 512 queries, and 8 rows per CTA and 4 warps otherwise. For the long route, the gather tile covers 16 keys per KV head with 4 warps. The attention tile uses 128 query-head rows, corresponding to 16 query tokens per KV group, and 64 keys with a full head-dimension reduction and 4 warps. The compiler stage count starts at 2.

| Frozen workload | Card extents | Expected launch trace [ESTIMATE, shipped dispatch] |
| --- | --- | --- |
| `wl0` | One query, 33 page indices | One single-query kernel with one CTA per query head. |
| `wl27` | Five queries, one page index | One short-KV kernel. The first four queries have empty visible prefixes. |
| `wl11` | 7,938 queries, 16,403 page indices | One gather and one dense-attention launch, in that order. |

- [MEASURED, local preflight job 1795756279] The representative `wl0` captured the starter's single-query launch with a 32-CTA grid and 128 threads per CTA. This is a launch cross-check for that route. The full correctness gate remains pending.
- [MEASURED, B200 collection child 106083] The supplied prior's record flags missing timing activity on `wl8` and `wl25`. Include both in the smoke and confirm their current per-workload timing and correctness in the full group result. This prior record is coverage evidence. The latency target comes from the run's architecture timing anchor.
