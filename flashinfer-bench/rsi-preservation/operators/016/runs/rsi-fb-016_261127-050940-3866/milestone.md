# Ragged causal grouped-query attention milestone

## 0. Problem statement and target

| Item | Contract and evidence |
|---|---|
| Operator and scope | Ragged causal grouped-query attention prefill with preallocated output and LSE. The frozen group and concrete dimensions are in Worked Example. |
| Architecture timing reference | SOL-ExecBench scoring baseline T_b, B200 device-window group geometric mean 0.09891694713202798 ms [MEASURED, `arch_baseline.json`, archived board reading]. The archive has no reference NCU signature or job ID. |
| Correctness reference | The eager definition in `eval/leaderboard/problem.json`, exercised by `eval/bench.py`. The harness's optional NCU entry is `eval/ncu_run.py`. |
| Starting source | `kernel.py` matches the supplied Apache-2.0 source in `prior/submission.py`. Use its dispatch families as the M0 starting architecture and keep its attribution. The board archive measures T_b. Seed-source readings inform construction and are identified separately. |
| Hardware | Develop on GB300 (SM103, 152 SMs) and cross-check runtime-compiled source on B200 (SM100, 148 SMs) [ESTIMATE, run hardware specification]. Local preflight recorded 1500 MHz graphics and 3996 MHz memory [MEASURED, job 1795756279]. Query the actual device for capability and resources before selecting a hardware-specific route. |
| Equivalence | [ESTIMATE, configured threshold derived from the measured T_b] Divide the reference device time by the run's equivalence ratio of 1.20, as recorded in `student/governor_ledger.jsonl`. The machine values below are the run's stop threshold and window. |

target_ms: 0.08243078927668998
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Logical shape and type |
|---|---|
| `q` | `[total_q, query_heads, head_dim]`, BF16, token/head/channel order |
| `k`, `v` | `[total_kv, kv_heads, head_dim]`, BF16, token/head/channel order |
| `qo_indptr`, `kv_indptr` | `[batch_size + 1]`, int32 cumulative token offsets with each terminal offset equal to the corresponding total |
| `sm_scale` | Scalar FP32 logit scale |
| `output`, `lse` | Preallocated `[total_q, query_heads, head_dim]` BF16 and `[total_q, query_heads]` FP32 |

- The destination-passing interface is `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)`. Inputs are read-only. Each result is written in query-token and query-head order.
- Within a request, let `Lq` and `Lk` be the respective offset differences. Query head `h` reads KV head `floor(h / (query_heads / kv_heads))`. Local query row `i` sees local key rows `0 ≤ j < min(Lk, i + 1 + Lk - Lq)`.
- Over the visible rows, the logit is `s_j = sm_scale · dot(q_i, k_j)`. The output is the normalized exponential-weighted sum of the matching value vectors. LSE is `log(sum_j exp(s_j)) / ln(2)`. The eager reference uses FP32 attention arithmetic and casts the output to BF16.
- An empty KV request retains zero output and negative-infinite LSE. The eager definition yields NaN output and negative-infinite LSE for an all-masked row of a nonempty KV request. Apply the frozen comparator as written. The timed group has aligned Q and KV offsets by request. A request with no query rows contributes no writes.

## 2. Decision DAG + phase order

| Phase | Goal | Construction order |
|---|---|---|
| M0 | Deliver a runnable, destination-passing operator across the frozen group using the existing fused direct, packed and Blackwell routes. | D0.1 interface and dispatch → D0.2 direct and packed tiles and D0.3 Blackwell topology. Both converge at the separate M0-gate. |

The timed T_b archive supplies the performance anchor. Job 1795756279 sampled the seed's tiny-input route on locked GB300. It supplies a launch cross-check for that route. Use compiler metadata and GPU probe observations for the other launch paths. Longer-path NCU counters remain advisory until comparable readings exist.

## 3. Decision details

### D0.1 Fused interface and dispatch

- Action: Reuse the supplied Triton entry point and preserve its fused per-call dispatch, with direct single-request paths for short shapes, a packed ragged route, and a Blackwell specialized route for eligible long contiguous inputs. [VERIFY: correctness]
- Purpose: Keep grouping, causal alignment and the destination-passing contract common across paths, with one GPU kernel per nonempty call and no inter-kernel intermediate ABI.
- Trigger condition: Every call. Select by shape, supported layout and actual device/toolchain support using the starting regimes in Worked Example. Use the packed route when the specialized route is ineligible or unavailable.
- Cost: Multiple JIT variants and routing checks. Preserve device-side ragged bounds and avoid host synchronization for reading offsets. Keep base-two score units internally with the supplied scale converted once, FP32 score and normalization state, and the final output types from §1.
- Depends on: None.

### D0.2 Direct and packed work ownership

- Action: Retain the seed's direct short-shape reductions and its query-stationary packed attention for general ragged work, using the tile and warp values in Worked Example. [VERIFY: ncu-direct]
- Purpose: Map short inputs to inexpensive per-head work and reuse each streamed K/V tile across the query rows and heads sharing its KV group on the packed route.
- Trigger condition: The dispatch selects a short path or the general packed route. The sole-visible-key specialization writes V and the scaled score directly under its dispatch predicate.
- Cost: The packed binary carries Q and the running FP32 maximum, denominator and output accumulator across the key loop. A request's contiguous K/V span is selected from offsets once per CTA. Each trip consumes its current K/V tile, retires the FP32 score fragment after forming probabilities and uses BF16 dot operands with FP32 accumulation. At the DSL level the cooperative warps have no explicit cross-role supply or exchange. The compiler owns matrix-operand staging and register allocation. [SYNC: none] [GATHER: none] [PHASE: none]
- Depends on: ⇐ D0.1.

### D0.3 Blackwell producer, matrix and softmax topology

- Action: Retain the seed's query-stationary Gluon path with a TMA K/V ring, distinct matrix and softmax roles, and on-chip tensor-memory exchange for scores, BF16 probabilities and the FP32 output numerator. [VERIFY: correctness]
- Purpose: Let the producer fill available K/V slots while matrix and softmax roles consume earlier work, and confine live score and probability tiles to the CTA.
- Trigger condition: Long contiguous inputs on a device/compiler that supports the route. Assemble or alter first-use high-risk mechanisms under the smoke sequence in §6.
- Cost: One persistent shared Q tile per CTA plus the K/V ring and barrier state. The FP32 score tile dies as softmax publishes the BF16 probability tile. Keep only one tile's scores or probabilities in that role's register working set at a time, plus row statistics and indexing state. Temporarily read the prior output numerator for rescaling only after its MMA completes. See the ledger and starting storage budget below. [SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none]
- Depends on: ⇐ D0.1.

**M0 intermediate consumption-path and storage ledger**

| Path | Ownership, lifetime and access family | Basis and falsification |
|---|---|---|
| Direct reductions | The singleton and tiny forms keep dot or reduction state in compiler-managed registers. | [ESTIMATE, seed source] Observe the scalar reduction launch on the tiny route. |
| Direct dense and packed probability → value MMA | Scores are in query-row × key-column order and the value dot consumes probabilities in that same order. The BF16 probability tile is a compiler-managed `tl.dot` operand. [INFERRED] | [ESTIMATE, seed source] The source does not fix a physical RF/shared landing. Report compiled operand evidence if available. No explicit probability exchange buffer is requested. |
| Long Q and K → score MMA | The producer writes Q once and K per ring slot with TMA. The matrix role reads Q and K through shared-memory descriptors, with K viewed in contracted-head-dimension × key-column order. [SOURCE: smem] | [ESTIMATE, seed source] Check that the compiled route has an on-chip Q tile and K ring and that a multi-tile probe reaches slot reuse. |
| Long V → value MMA | The producer writes V per ring slot with TMA. The matrix role reads the previous slot through a shared-memory descriptor. A slot is reusable after the corresponding value MMA retires. [SOURCE: smem] | [ESTIMATE, seed source] A wraparound probe with distinct V per tile must match the definition. |
| Long probability → value MMA | The score and resulting probability tiles have query-row × key-column orientation. The softmax role exchanges them through tensor memory, with BF16 probabilities consumed as the A operand in the value MMA. The score tile and output numerator remain FP32. | [ESTIMATE, seed source] The long path uses tensor memory for the exchange. Verify the compiled allocation and MMA route in the probe. An ordinary shared or global probability buffer would contradict this path. |
| Long barrier state | The producer owns slot-ready publication, the matrix side publishes reuse after value consumption, and the softmax side acknowledges score reads and publishes probabilities. State stays CTA-local. | [ESTIMATE, seed source] A block requiring more key tiles than slots must complete and match the definition. |

**Long-path issue and live-set contract** [ESTIMATE, seed source]

| Segment | Handoff and allowed simultaneous state |
|---|---|
| Prologue | Prime the resident Q and the first K/V tile. Score MMA begins once they are ready. The first probability publication is for that first score tile. |
| Steady state | Wait for current K/V readiness and release of the previous score tile before overwriting the score buffer. Current score MMA is issued before waiting for the prior iteration's probabilities and issuing its value MMA. The producer can work ahead in free ring slots. Softmax consumes the current scores and tracks FP32 row statistics while waiting for the prior value result only where the updated scale reaches that result. |
| Drain | Consume the final published probability tile and wait for its value MMA before normalization and store. No second pending probability fragment survives the conversion. If compiled resources show unexpected local-memory traffic, check duplicate score/probability live ranges and unnecessary numerator reloads before revising topology. |

### M0-gate

- [ ] Entry checkpoint — obtain a passing whole-machine smoke certificate for the candidate tree. Lower and launch the actual `run` path on every frozen workload, synchronize to catch asynchronous errors and record completion and the selected routes. Exercise the packed compatibility route explicitly when all long frozen inputs choose Gluon. The smoke checks executable launches.
- [ ] Correctness [VERIFY: correctness] — run the frozen `eval/bench.py --mode all` judge at the gate. Both outputs pass on every group member under §5.
- [ ] Mechanism-verification line [VERIFY: ncu-direct] — confirm one fused GPU kernel per nonempty call [ESTIMATE, single-launch dispatch in the seed] and observed block/grid geometry consistent with the selected route in Worked Example. Use a warmed GPU launch trace and compiled launch metadata when the gate has no NCU digest. The archived tiny launch provides a same-route cross-check [MEASURED, job 1795756279]. The predicate catches missing activity and unintended extra device kernels even if the timed aggregate is low.
- [ ] Long-path mechanism-verification line [VERIFY: correctness] — in a GPU probe, verify that the compiled long route uses the expected TMA/Blackwell matrix and tensor-memory path and that it completes and matches both definition outputs after ring wraparound and a causal tail. Record the compile and execution readings and the probe verdict. Use `stall_barrier` [VERIFY: ncu-direct] for attribution when available. There is no comparable reference stall band in the archive, so the compiled-path and wraparound probe provide the gate evidence for the handoff.
- [ ] Timing readback — record the full-group device geometric mean and activity coverage. M0 closes on smoke, correctness and mechanism evidence. The absolute stop target is in §0.

**Gate rulings**

| State | Rule |
|---|---|
| PASS | Record one line with the observed value or verdict and [MEASURED, job …] evidence. |
| DEFERRED | Requires all three conditions: the reference reaches the line in the same or a tighter resource envelope, measured in-scope attempts fail to move it with an attributed reason, and a named later mechanism owns it. Recheck at the receiving gate as a falsification test. Correctness and structural completion are rigid. M0 is the last planned phase here, so it has no receiving gate. |
| INFEASIBLE | Give a metric-by-metric reference comparison and the reachability counter-proof required in §6. Resolve applicable lines by the last gate. |
| N/A | Remove a preset line only when runtime evidence establishes structural inapplicability. |

A favorable aggregate time cannot close a failed mechanism line. Attribute the unexpected reading before closing the gate. When collected, use tensor activity, DRAM activity, shared traffic and spills for diagnosis. Check swizzle or access layout when bank conflicts are high. When wavefront volume is high with clean conflict counts, check scalarized access or redundant staging.

## 4. Known dead ends

| Evidence | Ruling |
|---|---|
| `run.log`, iteration 0 | The missing milestone prevented a student evaluation. There are no student correctness, timing or rejected decision records. |
| `prior/baseline-b200.json`, B200 collection child 106085 [MEASURED, archived seed run] | The seed archive records missing timing activity for workloads listed in Worked Example. Treat this as an unresolved measurement or launch coverage observation. Establish smoke, per-workload correctness and device activity on the candidate tree. |

## 5. Global correctness / performance gate

- Apply `eval/leaderboard.py` to the unchanged frozen card. Its configured defaults are an absolute bound of `1e-2 + 1e-2 × abs(reference)` and a matched ratio of at least `0.99` for each output on each check [ESTIMATE, specified evaluator thresholds]. Preserve the card's matching-negative-infinity rule for LSE and its other sanity checks.
- Report complete per-workload correctness and accepted device activity using the archived `cupti_kernel_span` window basis. Compare the group geometric mean with §0 on the same timed boundary. Retain end-to-end latency as a separate diagnostic. Local readings are comparative evidence. Use complete B200 results for the official score.
- On launch failure, localize the actual dispatch path and the most recently mounted mechanism. On numeric failure, check request bounds and tail masks, head grouping, scale, output normalization and the LSE base against the frozen definition. On missing timing activity, check the completed launch and the CUPTI capture for each affected workload before attributing the observation to device speed.

## 6. Rules

- Deliver decisions in DAG order with flexible commit granularity. Build sub-steps compile and use local probes, with NEUTRAL driver records before first whole-machine correctness PASS. Submit M0-gate in its own row. After green, measure each delivery once or reuse the same tree's KEEP reading for a standalone gate row. Bundle IDs with `+` and record their shared resource budgets. Attribute a reverted bundle at bundle granularity.
- Cover first-use high-risk mechanisms with one whole-machine smoke per mount. If the same multi-decision bundle fails whole-machine twice in a row, unbundle and use a temporary conservative form to isolate the failing mechanism. Record placeholders and restore them individually under the driver's measured-delivery rules. The gate requires the placeholder ledger to be clear.
- Freeze the entry signature and resource topology at M0 closure. Treat stage and layout mode settings as starting values. A later tuning decision belongs in the DAG. Keep the judge, window and workload group fixed.
- Mark reference and GPU readings [MEASURED] with their source or job. Mark source-derived construction values and analytic expectations [ESTIMATE] with their basis.
- Allowed sources include the frozen card/evaluator, the workspace seed, licensed `prior/` sources and the allowed architecture-specific hardware KB. Public material may inform mechanisms in original wording. The oracle's optimized source and unapproved private source trees are barred. Reject copied online code in milestones, probes and KB entries, kernel implementation bodies in the milestone, and code reuse without license permission.
- If reachability is argued INFEASIBLE, compare the failed metrics with the reference under the same resources and provide a [MEASURED] or derived hardware bound. The driver stops only through meta's INFEASIBLE diagnosis with BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, driver stop rule].

**Tightness rules for performance metric lines**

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

Frozen card values [ESTIMATE, static specification from `eval/leaderboard/problem.json` and its offset tensors]. The head counts are 32 Q heads and 4 KV heads, so each group has 8 Q heads. The head dimension is 128. Q and KV total lengths coincide and the two offset arrays match within each timed input.

| Workloads | Batch | Total Q | Total KV |
|---|---:|---:|---:|
| wl0, wl6, wl10 | 1 | 6 | 6 |
| wl1, wl7, wl11 | 1 | 1 | 1 |
| wl2, wl8, wl9, wl12, wl13 | 1 | 34 | 34 |
| wl3 | 3 | 172 | 172 |
| wl4 | 33 | 16294 | 16294 |
| wl5 | 27 | 12251 | 12251 |
| wl14 | 15 | 969 | 969 |

Starting tile and dispatch values [ESTIMATE, read from `prior/submission.py`]. `MT` counts query tokens and `BN` counts key tokens.

| Route | Entry predicate and geometry |
|---|---|
| One key | Batch = total Q = total KV = 1. One program per Q head with one warp. |
| Tiny | Batch = 1, total Q ≤ 64, 1 ≤ total KV ≤ 8 after the singleton case. One program per query row and Q head with one warp. Key extent is total KV rounded up to a power of two. |
| Single-sequence matrix | Batch = 1, total Q ≤ 64 and 1 ≤ total KV ≤ 64 after the previous cases. One program per 16 query rows per Q head, four warps and one starting stage. Key extent is total KV rounded up to a power of two with a minimum of 16. |
| Packed Triton | Other inputs and compatible long-route coverage. Four warps, `BN=64`, `MT=2/8/16` for total Q below 512, from 512 to below 4096, and at least 4096 respectively. Starting stage count is 1 below 512 and 3 otherwise. The grid has separate query-tile and KV-head axes. Packed MMA rows per tile are `MT × 8`. |
| Blackwell Gluon | Total Q ≥ 512, nonempty KV and contiguous Q/K/V/output/LSE with supported lowering. `MT=16`, `BN=64` below 4096 and 128 otherwise, starting with 2 ring stages. The grid flattens query tiles and KV heads onto a single axis. The seed assigns four softmax warps plus one TMA warp and one matrix warp. The score and probability tiles have `128 × BN` elements and the numerator tile has `128 × 128` elements. |

For the ragged grids the starting query-tile upper bound is `floor((total_q + (MT - 1) × batch_size) / MT)` [ESTIMATE, seed launch expression]. Offset-based ownership clips inactive tile indices. The compact long-path shared payload is `2 × head_dim × (MT × group_size + 2 × stages × BN)` bytes [ESTIMATE, BF16 Q and K/V payloads]. At the seed values this is 96 KiB or 160 KiB per CTA, before barrier state and padding. Verify the compiled footprint against the queried device limit.

The seed preflight observed `block_size=(32,1,1)` and `grid_size=(6,32,1)` on the tiny route [MEASURED, job 1795756279]. The older B200 collection archive reported missing activity on wl1 and wl3 [MEASURED, collection child 106085]. Cover both in the full-group activity report.
