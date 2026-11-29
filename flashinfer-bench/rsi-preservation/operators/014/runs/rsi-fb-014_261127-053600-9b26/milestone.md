# rsi-fb-014 milestone

## 0. Problem statement and target

target_ms: 0.0000687179
target_window: device

- **Operator** — Batched causal grouped-query attention prefill over a paged KV cache, with destination-passing attention output and base-2 log-sum-exp.
- **Scope** — The complete official workload group in `eval/leaderboard/problem.json`. The fixed axes and workload shapes are listed in Worked Example.
- **Correctness reference** — The card's definition reference, evaluated by `gpu_entry.sh` through `eval/bench.py` and `eval/leaderboard.py`.
- **Timing reference** — [MEASURED, archive `arch_baseline.json`, job ID unavailable] The official B200 board scoring baseline has a device-window geometric mean of 0.8024390242047663 ms. The window is the card's cold-L2, single-call CUPTI kernel span over the official group. The eager definition supplies the correctness oracle.
- **Target provenance** — The governor policy row in `student/governor_ledger.jsonl` supplies the stop threshold for that same group and window. The reference-relative speedup is the archived reference time divided by the configured threshold. The first baseline run will establish a student reading.
- **Hardware** — NVIDIA B200 SM100/SM100a is the submission target. Local locked-clock GB300 SM103 runs certify behavior and give directional measurements. [ESTIMATE, B200 profile in `agent/student.md`] Peak HBM bandwidth is 8 TB/s. Use B200 throughput for any compute estimates and treat local softmax timings as directional.
- **Resource limits** — [ESTIMATE, B200 planning ceilings from `prior/HARDWARE.md`] Use 48 KiB default and 227 KiB opt-in shared memory per CTA and 228 KiB per SM. Stay within 65,536 registers per SM, 255 per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs per SM, 1,024 threads per CTA, and 512 TMEM columns per SM. The HBM budget is 180,000,000,000 bytes including the harness and native allocations. Bound any SM-count-derived resources by the queried count clamped by `FK_TARGET_SMS` when set (148 in the local target configuration).

## 1. Problem contract (Math Spec)

| Tensor | Logical axes | Dtype |
|---|---|---|
| `q` | total queries, query heads, head dimension | BF16 |
| `k_cache`, `v_cache` | physical pages, page size, KV heads, head dimension | BF16 |
| `qo_indptr`, `kv_indptr` | request boundaries | int32 |
| `kv_indices` | logical KV page slots mapped to physical page IDs | int32 |
| `sm_scale` | scalar | FP32 |
| `output` | total queries, query heads, head dimension | BF16 |
| `lse` | total queries, query heads | FP32 |

- **Request and head ownership** — Adjacent indptr entries delimit each request's queries and KV pages. For local query index $i$ and request lengths $Q_b$ and $K_b$, the visible KV prefix length is $p=\max(0,\min(K_b,i+1+K_b-Q_b))$. Query head $h$ uses KV head $\lfloor h/(H_q/H_{kv})\rfloor$. The logical prefix follows the order established by `kv_indices`.
- **Outputs** — For the visible prefix, logits $s_j$ are the scaled query-key inner products. The attention output is $\sum_j \mathrm{softmax}(s)_j V_j$, rounded to BF16. The FP32 `lse` is $\log_2\left(\sum_j \exp(s_j)\right)$. A query with an empty visible prefix produces zero output and negative-infinite LSE. Empty query intervals have no destination rows.
- **Interface** — `run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)` writes the two supplied destinations on the caller's stream. The card owns shapes, dtypes and allocation of destinations.

## 2. Decision DAG + phase order

- **M0** — D0.1 → D0.2 → M0-gate. Establish a runnable, branch-complete baseline from the staged starting tree.
- **Evidence basis** — The archived board reference contains timing and an empty NCU record. Use a launch probe for the M0 mechanism check. The M0 architecture comes from the staged `kernel.py`, which matches the supplied `prior/submission.py` byte for byte. Start from the preloaded file.

## 3. Decision details

### D0.1 Certify the staged Triton baseline

- **Action:** Bring up the preloaded Triton entry point with its single-query, direct paged, and packed paged dispatch paths, then certify their launch contracts on the real card inputs. [VERIFY: correctness]
- **Purpose:** Establish the first full-coverage implementation that the driver can judge, including sparse workloads whose archived B200 attempts lacked timing activity.
- **Trigger condition:** The run has no completed M0 decision or current-tree smoke certificate.
- **Cost:** One launch-only probe over the card workloads. Direct paths keep the requested query rows and their statistics CTA-local. The packed path pays for a separate page gather and two contiguous BF16 buffers, then reuses the gathered data across query tiles. Check the resource account in Worked Example.
- **Depends on:** None.

| M0 contract | Decision |
|---|---|
| Algorithm and intermediate interface | Retain direct indexed KV reads for short contexts and the single-query specialization. The packed path uses a gather launch followed by attention on the same stream. The gather writes separate K and V buffers indexed by KV head, logical KV slot, then head dimension. Attention owns the final output and LSE stores. Query rows and running normalization state stay CTA-local while KV tiles stream. |
| Precision and intermediate consumption | Keep the staged BF16 operand and FP32 accumulation/statistics choices. In the tensor-core paths, each score tile supplies same-orientation weights (query/head rows by KV columns) to the weighted-value product. Retain compiler-managed, CTA-local operand conversion and staging. The staged source declares no explicit probability exchange buffer or inter-CTA score/statistic workspace. Record the realized operand feed from available compiler output. A separate probability materialization or a missing packed K/V handoff falsifies the source-level contract. |
| Issue sequence and live state | Gathered K/V is complete before the packed attention launch consumes it. Within each attention CTA the current KV tile feeds the score and weighted-value products. Row statistics and output accumulators survive across tiles. Score temporaries yield to converted weights, and address and payload temporaries stay tile-local. Preserve compiler-owned descriptor staging at the source starting depth. Record the actual operand staging, resource metadata, and any spill evidence available from the local build. |
| Orchestration | [SYNC: none] The source declares no dedicated cross-role handoff. The packed path's cross-kernel dependency is same-stream launch order. [PHASE: none] The source declares no separately scheduled consumer warpgroups. |
| Indirect feed | [GATHER: prefetched] The tile-batched paths load a tile's page IDs before issuing that tile's dependent K/V reads. In this issue order, the explicit gather precedes the dense descriptor consumer, with no separate empty-buffer wait in the indexed gather. [GATHER: serial] Scalar page reads on the smallest prefix paths precede their dependent payload reads. Independent query-head or group CTAs supply parallelism. |

- **Build self-check** — Request a driver probe with `PROBE_REQUEST: notes/m0_smoke.py`. Load the frozen workload views and inputs through the card helpers, allocate the DPS destinations, and invoke the workspace's `run` on the current GPU. Synchronize after each call. Exercise every official shape serially and release its tensors before moving to the next. Record launch activity by name and order for each dispatch path and the archived missing-activity cases using GPU kernel activity with input construction and compilation outside the capture. Check the compiled resource metadata where exposed against the B200 limits. Verify that the same source can be exported for SM100 while using SM103 for the local job. On launch-only success report `PROBE PASS max_diff=n/a` and cite the job in the D0.1 record. If a shape fails compilation, launch, or coverage, name the workload and failing launch and isolate it through the driver's probe workflow.
- **Delivery** — Record D0.1 after its build self-check. If the preloaded tree already satisfies the contract, record the certified starting tree and probe evidence. Submit M0-gate as a separate acceptance row.

### D0.2 Record the staged score-to-value operand ledger

- **Action:** Attach the realized operand path for each weighted-value MMA in D0.1 to its same-tree build evidence. [VERIFY: none]
- **Purpose:** Identify the actual staging and operand ownership behind each value MMA so that source-level CTA locality can be checked against the compiled kernel.
- **Trigger condition:** D0.1 has a passing launch probe and its score-to-value operand ledger is missing.
- **Cost:** Binary inspection and a ledger record. Account for the observed CTA-local weight scratch and tensor-memory lifetime under the existing B200 limits.
- **Depends on:** ⇐ D0.1.

- **Candidate contract** [ESTIMATE, based on the staged lowering] — Preserve the observed weight paths and check both the score producer's M/N ownership and the value consumer's A-operand mapping on a subsequent build.

| Value MMA consumer | Score accumulator ownership | Required A-operand ownership | Weight residency ruling and basis | Shared-memory write family | Shared-memory read family | Falsification check |
|---|---|---|---|---|---|---|
| Direct paged tensor-core branch (`_sparse`) | M = query-head rows for the CTA's query, N = logical KV slots | M = the same query-head rows, K = those KV slots | [MEASURED, job 1795758732, SM100 compile artifact] The BF16 weights cross a CTA-local shared tile between the score fragment and HMMA A layouts. The shared store and reload establish the redistribution even though the axes agree. The tile lives from weight conversion through the A-fragment reload. | [MEASURED, job 1795758732, SM100 SASS] Matrix store `STSM` | [MEASURED, job 1795758732, SM100 SASS] Matrix load `LDSM` into the registers consumed by `HMMA` | Trace the shared tile and the reloaded A registers into the value MMA. A verified same-thread register bijection with fragments live through MMA retirement, a different exchange instruction family, or a different backing allocation overturns the recorded path for the inspected build. |
| Packed paged attention (`_dense`) | M = query-position and head rows within the KV group, N = logical KV slots | M = the same query-position and head rows, K = those KV slots | [MEASURED, job 1795758732, SM100 compile artifact] The score MMA writes FP32 scores to TMEM. Softmax reads them into registers, and converted BF16 weights occupy a CTA-local TMEM A tile until the value MMA retires. `LDTM`, `STTM`, and the TMEM A operand of `UTCHMMA` identify the handoff. | N/A for the score-to-value operand | N/A for the score-to-value operand | Trace the weight TMEM store to the value MMA's A address. An A operand sourced from a shared-memory descriptor or a register fragment overturns the TMEM ruling. |

- **Scalar paths** — The single-query specialization and the direct path's scalar prefix and empty-row branches have no MMA-to-MMA score consumer.
- **Build self-check** — Cite a passing same-tree launch probe. In its compiled artifacts trace each score layout through the BF16 conversion to the value MMA A operand, and record the backing allocation and both access families for every shared weight exchange. Use the SASS trace as probe report evidence and check the SM100 export separately from the GB300 launch.
- **`T_b` evidence gap** — `arch_baseline.json` supplies official B200 timing with an empty NCU record. The board baseline's operand residency, SASS access families, and shared-memory wavefront counts are unknown. The ledger's readings describe the staged implementation.

### M0-gate

- [ ] **Whole-machine smoke certificate** — A passing D0.1 probe on the delivered tree shows every delivered kernel lowers and completes at its real card shapes. Numerical comparison belongs to the full gate.
- [ ] **Correctness and continuity** [VERIFY: correctness] — Both destinations pass the frozen card judge on the complete workload group. In the packed regime, the attention consumer must produce the reference outputs from the gathered inputs.
- [ ] **Mechanism-verification line** — The certified launch trace shows one attention launch per nonempty direct call and a gather followed by one attention launch per packed call [ESTIMATE, source launch topology in Worked Example]. Count observed kernels inside the entry call and require the expected sequence, with positive activity on the historically missed cases. This probe substitutes for the unavailable reference launch profile.
- [ ] **Architecture conformance** — The same probe observes the selected launch regimes and checks compiled resource bounds where exposed. Apply the B200 limits and the packed-workspace accounting in Worked Example.
- [ ] **Gate reading** — Record the card's complete device-window geomean and coverage against the archived reference. M0 closes on smoke, correctness, and architecture/mechanism acceptance. The global stop threshold is in §0.

**NCU analysis (advisory)**

- [VERIFY: ncu-direct] Collect `stall_long_sb` on the indexed paths if an NCU reading becomes available. The reference archive has no stall signature for a comparative band. Adjudicate M0 feed realization from the observed launch sequence and the build evidence above.

## 4. Known dead ends

- The current student trajectory has no evaluated deliveries.
- [MEASURED, archived B200 submission in `prior/baseline-b200.json`] The preloaded implementation has incomplete official timing coverage. The archived collection identifies missing activity on the two cases identified in Worked Example. The archive establishes a coverage symptom and leaves the cause open.

## 5. Global correctness / performance gate

- **Correctness** — Keep the card judge and its workload tolerances. [ESTIMATE, frozen judge thresholds from `eval/leaderboard.py` and the problem card] The finite-element criterion is `abs(actual - ref) <= 0.01 + 0.01 * abs(ref)`, with required matched fraction 0.99 per output and matched negative infinities allowed. The card also checks dtype, shape and output sanity.
- **Performance** — Require complete positive device-window readings and the same timing basis as the archived board reference. Compare the geometric mean with §0's configured threshold. A missing activity reading is a coverage failure. Report the official SOL comparison only after full B200 evaluation.

## 6. Rules

- **Delivery and evidence** — Record IDs and shared budgets on bundled deliveries. During the build phase use compile/launch probes for intermediate checks and record driver NEUTRAL rows when applicable. After correctness is green, measure each changed delivery and keep the performance watermark within noise. Gate rows are separate from delivery rows and can carry an existing same-tree evaluation. Label facts with `[MEASURED, job N]` or their archive provenance and proportional predictions with `[ESTIMATE]` and their derivation.
- **Build failure handling** — Smoke each newly mounted launch-sensitive mechanism separately. If the same multi-decision bundle fails whole-machine twice in a row, unbundle it and isolate the failing mechanism before retrying. Track any temporary failure response with the driver placeholder ledger and clear it before the gate. Freeze the signature and source-level topology at M0 closure.
- **Gate rulings** — PASS is one line with the observed metric and measured job. DEFERRED requires measured reference reachability in the same resource envelope, measured local non-response with a mechanism explanation, and a named receiving milestone with a falsifiable lever. The receiver issues a final ruling if its hypothesized lever fails, and the final gate resolves all pending rulings. A runtime-structural N/A removes the line. INFEASIBLE requires a metric-by-metric reference comparison and a reachability counter-proof under the policy, and stops the loop only through the teacher's diagnosis. A performance reading with a mechanism miss requires attribution before closure.
- **L0 and runner integrity** — Read the workspace source on the current branch, allowed card infrastructure, the milestone, and hardware KB/DSL sources permitted by the student harness. The reference implementation sources listed in `loop.toml`, other branches, and equivalent outside-workspace implementations are off limits. The preloaded kernel is the starting tree. `prior/SOURCES.json` does not establish a license for additional source reuse. The harness enforces source-access and protected-harness violations through its agent policy and tree checks. Keep the input coverage, correctness judge, and timing protocol intact.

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

- **Fixed card axes** [ESTIMATE, configured values in `eval/leaderboard/problem.json`] — 32 query heads, 4 KV heads, 8 query heads per KV head, dimension 128, one token per page. In the shape table, $B$ is request count (`len_indptr - 1`), $Q$ is the total query count, $K$ is the number of listed pages, and $P$ is physical cache capacity in pages.
- **Starting dispatch and tiles** [ESTIMATE, staged `kernel.py` source] — The single-query path handles $B=Q=1$ and $2<K\le64$ with 4 warps and a next-power-of-two key extent. The remaining $K<256$ cases use the direct sparse path with key tile 32 and the staged warp/empty-row tile settings (8 warps and 4 rows for $Q<512$, 4 warps and 8 rows otherwise). The packed path uses 16 keys per gather tile, an attention tile of 128 query-head rows by 64 KV rows, 4 warps and a starting stage depth of 2. Stage depth is a starting lever value.
- **Resource accounting** [ESTIMATE, starting tiles and BF16 element width] — A packed attention CTA with one Q tile and two full K/V stage pairs has a 96 KiB operand staging estimate, before compiler padding and exchange space. If the compiler allocates that staging in shared memory, it requires opt-in and the raw staging limits residency to at most two CTAs per SM. Check actual metadata against the CTA and aggregate SM caps. For $K=16{,}403$, the temporary K/V pair uses $2 H_{kv} K D \times 2 = 33{,}593{,}344$ bytes. The separate gather reads and writes that payload before attention rereads it. A resource overage or a missing launch falsifies the starting configuration. Directional GB300 timing leaves dense-path and softmax rankings open pending official B200 evaluation.
- **Launch check** [ESTIMATE, staged entry point] — Expect one kernel on wl0, wl27, wl8 and wl25, and two ordered kernels on wl11. Use wl0/wl27/wl11 for the single-query/direct/packed paths and retain the direct cases wl8 and wl25 in the activity capture.
- **Official comparison** [MEASURED, `prior/baseline-b200.json`] — The archived public leader is June at SOL 0.995919 (submission 104794). The preloaded standalone submission timed 27 of 30 workloads and has no verified SOL. The archived collection identifies wl8 and wl25 as missing timing activity. A complete B200 result is needed for a head-to-head score.

| Workload [ESTIMATE, frozen card axes] | B | Q | K | P |
|---|---:|---:|---:|---:|
| wl0 | 1 | 1 | 33 | 50 |
| wl1 | 28 | 12383 | 1 | 85 |
| wl2 | 1 | 16 | 2 | 86 |
| wl3 | 3 | 80 | 4 | 15898 |
| wl4 | 28 | 15783 | 25 | 62875 |
| wl5 | 35 | 9145 | 39 | 114143 |
| wl6 | 63 | 13108 | 94 | 139067 |
| wl7 | 63 | 8342 | 88 | 181724 |
| wl8 | 1 | 178 | 2 | 61699 |
| wl9 | 42 | 15910 | 55 | 224323 |
| wl10 | 1 | 16384 | 2 | 27915 |
| wl11 | 18 | 7938 | 16403 | 291614 |
| wl12 | 1 | 42 | 2 | 15898 |
| wl13 | 51 | 16189 | 57 | 274149 |
| wl14 | 1 | 398 | 2 | 16732 |
| wl15 | 2 | 14 | 2 | 184865 |
| wl16 | 22 | 5404 | 28 | 224501 |
| wl17 | 1 | 2 | 2 | 15615 |
| wl18 | 61 | 9823 | 133 | 403995 |
| wl19 | 4 | 126 | 11 | 138584 |
| wl20 | 26 | 4061 | 47 | 401913 |
| wl21 | 63 | 9277 | 117 | 514213 |
| wl22 | 8 | 10143 | 37 | 553157 |
| wl23 | 27 | 15344 | 48 | 556622 |
| wl24 | 1 | 1210 | 1 | 176707 |
| wl25 | 1 | 1200 | 3 | 444449 |
| wl26 | 63 | 14263 | 142 | 626709 |
| wl27 | 1 | 5 | 1 | 683 |
| wl28 | 62 | 11763 | 148 | 612942 |
| wl29 | 1 | 13 | 2 | 62875 |
