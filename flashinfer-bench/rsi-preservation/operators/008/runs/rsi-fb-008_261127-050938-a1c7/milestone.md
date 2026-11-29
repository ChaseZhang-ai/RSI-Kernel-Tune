# rsi-fb-008 milestone

## 0. Problem statement and target

target_ms: 0.03905690638957065
target_window: device

- **Operator** — Destination-passing FP16 GEMM, `run(A, B, C)`. The frozen input and output contract and workload group are in `eval/leaderboard/problem.json`.
- **Reference and target** — The SOL-ExecBench board scoring baseline `T_b` is **0.04686828766748478 ms** [MEASURED, `arch_baseline.json`], the B200 geomean over the complete frozen group. The configured threshold is the baseline divided by **1.20** [ESTIMATE, derivation from the baseline and `student/governor_ledger.jsonl`]. The definition's eager matmul supplies correctness values. The timed device window is the single-call CUPTI kernel span with the card's cold-L2 preparation. It includes a partial-reduction launch whenever the operator dispatches one.
- **Hardware envelope** — [ESTIMATE, runtime run specification] Local GB300 is SM103 with 152 SMs. Official B200 is SM100 with 148 SMs. The local evaluation clock contract is 1500 MHz graphics and 3996 MHz memory [MEASURED, job 1795756218]. Read compute capability, SM count, and opt-in per-CTA shared-memory capacity from the active device. Check the JIT's launch metadata against that capacity. Use native FP16 Blackwell tensor MMA with FP32 accumulation on the descriptor route and retain a portable Triton route. Peak throughput and bandwidth have no measured envelope in the run inputs.
- **Available evidence** — `arch_baseline.json` has board timings and an empty NCU/kernel record. The local job-env NCU preflight profiled the seeded kernel on the representative workload [MEASURED, job 1795756218]. This is local launch and profiler evidence. The board reference supplies the timing anchor.

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Dtype | Contract |
|---|---|---|---|
| A | `(M, K)` | FP16 | Read-only, K is the reduction axis |
| B | `(N, K)` | FP16 | Read-only, rows index output columns |
| C | `(M, N)` | FP16 | Caller-owned destination, written on the current stream |

- For every valid output coordinate, `C[m,n] = sum over k of A[m,k] × B[n,k]`. The card expects every logical output element to be written and compares it to the frozen `A @ B.T` definition.
- Use the actual tensor strides on the stride-capable route. Empty row extent is a no-op under the supplied entry point.
- Equivalence is the frozen suite's elementwise and integrity verdict in `eval/leaderboard.py`. See §5 for the recorded tolerance.

## 2. Decision DAG + phase order

- **M0** — Execute `D0.1`, obtain a passing smoke certificate on the delivery tree, then submit `M0-gate` as a separate acceptance row. Dispatch, ownership, and precision are decided together because they determine which launches exist and how they write the destination. The card, target device query, and installed Triton toolchain are prerequisites.
- **Reference observability** — The board baseline has no comparable NCU signature. The seeded tree's representative NCU reading in Worked Example is an advisory comparison for local builds. The hard mechanism check uses an analytic launch-count expectation and GPU launch records.

## 3. Decision details

### D0.1 Establish the runnable Triton dispatch and output contract [VERIFY: correctness]

- **Action** — Qualify the existing `kernel.py` through its public entry point, using the native descriptor path only when its layout, target and toolchain prerequisites hold, with the in-tree stride-capable Triton GEMM as the compatible route where the native descriptor path is unavailable.
- **Purpose** — Establish a runnable destination-passing foundation across the complete frozen group with testable launch ownership and no dependence on a device-specific binary.
- **Trigger condition** — Start at iteration zero with the supplied seed, frozen card, and no smoke or correctness record. Apply the seed's shape regimes from Worked Example. Route layouts outside the descriptor contract, or a device/toolchain without the required native path, through the stride-capable path. Check capability and API availability before dispatch. Keep the compatible entry importable when a native API is absent. Diagnose a failing launch on a supported path in that path.
- **Cost** — The native path spends per-CTA shared memory on operand rings and an output exchange tile, and TMEM on FP32 accumulators. Split-K also allocates padded FP32 partial planes and launches a reducer. The compatible path uses stride and boundary handling in the kernel. Record compiled resource use and any toolchain error with the route and device target.
- **Depends on** — Frozen card and destination signature, in-tree starter, queried device limits, and Triton/Gluon lowering for the selected target. No upstream decision.

**Algorithm and resource topology** [ESTIMATE, source-derived contract from the supplied starter]

- **Data flow and precision** — A CTA owns each assigned output tile and K partition. The native MMA route streams FP16 A and B through shared memory while the FP32 accumulator resides in TMEM. The single-row vector and strided routes keep FP32 partial sums in registers. Direct routes convert to FP16 on the final write. A split route stays FP32 until the reducer writes C.
- **Inter-kernel intermediate ledger** — Split MMA writes every consumed logical element of each split-major padded row-major FP32 plane in device memory. The launcher allocates the planes, the producer overwrites them without zeroing, and the reducer reads the logical rows after the producer on the same stream. Reserve padded rows separately per split so an edge tile cannot overwrite the next plane. A missing producer write, a plane overlap, or a reduction launch on a direct route falsifies this contract.
- **MMA-to-MMA intermediate consumption ledger** — None. The FP32 tile feeds the epilogue or the terminal reduction. Neither feeds another MMA as an operand.
- **Shared-memory inventory** — The two operand rings each have one face per supply stage. The producer fills them by TMA and the MMA consumer reads through shared-memory descriptors. A CTA-local readiness/reuse barrier pair protects each ring slot and each accumulator slot. The epilogue has one temporary exchange face, written from a register fragment in the destination dtype and read by the TMA store. Instruction-level lowering of the epilogue write is unmeasured. No shared-memory round trip is needed between MMAs.
- **Issue order and live set** — [SYNC: mbarrier-pipeline] Producer and MMA consumer hand off stage slots, with the producer eligible to fill later slots while the current tile's MMA is in flight. The prologue has a free ring and must publish the first operand stage before its consumer proceeds. The MMA waits on the stage for its current K slice, and the producer waits to reuse a slot until the previous use retires. The epilogue waits on the completed output tile in its assigned accumulator slot. Reuse of that slot waits until the epilogue has read its prior tile, and reuse of the exchange face waits until the previous store has consumed it. Live operands are confined to the operand rings, and live output tiles to the TMEM slots. Limit the epilogue working set to one output fragment per drain, plus address and synchronization state. On the direct route, the FP16 conversion ends the FP32 register fragment's lifetime. A spilling epilogue calls for checking excess fragment lifetimes and duplicated conversions before changing the topology.
- **Role and indexing rulings** — [PHASE: none] One MMA consumer role per CTA. [GATHER: none] Affine input addressing. Keep the seed's grouped or ungrouped walk from Worked Example. The persistent worker cap uses the queried SM count and the number of splits. Stage depth and layout swizzle are starting settings within the existing supply granularity and layout family. This patch adds no sweep.

#### M0 Gate

- [ ] **Smoke prerequisite** — Obtain a driver-recorded `PROBE PASS max_diff=n/a` on the delivery tree through `PROBE_REQUEST`. Exercise `run` at every frozen shape, synchronize after each call, and cover every delivery kernel. Also smoke the compatible route on a real card shape with a supported strided view. Record the device and route at failure. Numeric comparison belongs to the gate.
- [ ] **Architecture conformance** — [VERIFY: correctness] Preserve the destination signature, full output coverage, bounds and stride handling, and same-stream split handoff. Cross-check the delivered source against SM100 lowering, including the compatible route if native lowering is unavailable. A compile check records compatibility evidence. Runtime smoke certifies launches on the device that actually ran them.
- [ ] **Mechanism-verification line** — [VERIFY: correctness] In a GPU probe, filter actual device launches to one warmed, synchronized `run` call per route. Require one GEMM or vector kernel for a direct route and exactly two ordered kernels for split-K, the FP32 producer followed by its reducer [ESTIMATE, derived from the output ownership contract]. Confirm the native route's compiled block and grid are consistent with its roles and work partition, and that the compiled shared-memory footprint fits the queried CTA limit. A successful call with the wrong launch topology fails this check. The board has no kernel-count baseline. The local reference point for the seeded direct route is in Worked Example.
- [ ] **Correctness and reading** — Require full-card PASS from the frozen judge, then record the full-group device geomean, workload coverage and ratio to `T_b` from the separate `M0-gate` record. M0 closes on correctness and mechanism conformance. §0 is the global performance target.

**NCU analysis (advisory)**

- [VERIFY: ncu-direct] For the native path, record `stall_barrier`, `tensor_pct`, spill and the launch footprint through the card's NCU task when available. The successful preflight's representative sample is in Worked Example. If tensor activity falls and barrier stalls rise, inspect whether the producer issues the next stage before the consumer waits and whether waits target the correct ring generation. Reference board NCU is unavailable, so the local stall reading is diagnostic.
- If the split route fails while direct routes pass, inspect plane pitch, tail ownership, complete producer writes, and producer-to-reducer ordering.

**Gate four-state ruling**

| State | Record and disposition |
|---|---|
| PASS | Record one line per passing item with the measured job or certified probe. |
| N/A | Remove a line only if runtime evidence shows that it is structurally inapplicable. |
| DEFERRED | Require an envelope-matched reference that meets the line, measured local nonresponse with a mechanism explanation, and a named later gate with a falsification test. Correctness and structural completion stay at M0. |
| INFEASIBLE | Supply the metric-by-metric reference comparison and reachability counter-proof under §6. Resolve every deferred line at the last structural gate. |

## 4. Known dead ends

- The student stopped before its first build decision because the milestone was missing. There are no student trajectory verdicts or measured kernel dead ends in this run.

## 5. Global correctness / performance gate

- **Correctness** — Every workload must pass the frozen SOL evaluator and its integrity checks. [ESTIMATE, frozen evaluator configuration in `eval/leaderboard.py` and `eval/leaderboard/problem.json`] The configured per-element bound is `abs(C - ref) <= 0.01 + 0.01 × abs(ref)` with matched ratio at least `0.99`. The evaluator also checks output sanity. Use its verdict directly.
- **Performance** — Use the frozen, synchronized device measurement across the complete group and compare its geomean to §0. Apply the card's timing protocol and record the window basis. Local GB300 results serve comparative development. Official B200 results establish board coverage and score. A missing timing activity is an incomplete reading and has its own status.

## 6. Rules

- **Delivery** — Freeze the destination signature and resource topology once accepted. Substeps have no acceptance gate. During build, record compile/probe evidence with NEUTRAL and submit the gate as its own row. Mount newly introduced launch-risk mechanisms one at a time with a smoke after each mount. After green, use the driver's per-commit measurement and retain its job provenance. If delivering multiple decisions in a later bundle, join their IDs with `+` and record the common resource budgets and knobs. A reverted bundle is attributed to its composite ID.
- **Failure handling** — If the same bundle fails whole-machine twice in a row, unbundle it before resubmission. If this requires a temporary conservative substitution, record it in the placeholder ledger and restore the prescribed contract before gate closure. Record intermediate performance exceptions only for declared companion groups.
- **Evidence** — Use [MEASURED] for readings with their source and [ESTIMATE] for analytical expectations with their derivation. Leave timing, correctness, and mechanism verdicts pending until their respective readings exist.
- **Source boundary** — Read the current workspace's `kernel.py`, frozen evaluation inputs, this milestone and the approved hardware KB/toolchain references. Exclude oracle/reference kernel source, other branches and external implementations. The starter is already present in place. The supplied prior's license is unverified in `prior/SOURCES.json`; copying source requires verified permission. The harness rejects implementation-body disclosure or disallowed source access.
- **INFEASIBLE** — After measured attempts, compare each relevant metric with the reference and document the hardware floor. A measured reference meeting a line at the same resource envelope defeats an infeasibility ruling for that line. Only the meta diagnosis can stop the run as INFEASIBLE, with reachability BLOCKED and the required floor counter-proof. The current diagnosis is OPEN.

Performance metric lines may appear in early milestones in a relaxed form as health checks, but
**the comment must state what exactly is being caught and what is let through**; the tightened
version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
INFEASIBLE.

Performance relaxation during the rebuild phase is distinguished by companion group, not applied
across the board: **intermediate commits inside a companion group** (declared in the ledger) are
expected to regress (let through, not refined; the performance account is settled at the group's
end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can
be estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
this step before freezing, rather than letting it through and freezing.
**Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
implementation" cannot be told apart from "the concept is useless at this shape", so no forced
judgment — just A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid /
binary throughout, with no relaxed version and no deferral.

## Worked Example

- **Frozen shape group** [ESTIMATE, fixed card axes in `eval/leaderboard/problem.json`] — `N=4096`, `K=14336`, 43 workloads. The `M` values are 256 through 8 in decrements of 8, plus 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379 and 15.
- **Seed dispatch parameters** [ESTIMATE, read from in-tree `kernel.py`] — The table applies to descriptor-compatible FP16 layouts and current native toolchain support. For the compatible strided route, the seed tile is `32 × 64 × 64` with four warps and three starting stages. For the single-row vector route, the seed covers two output columns and 2048 reduction elements per chunk with four warps. Native MMA uses four epilogue warps, one producer warp and one MMA warp as logical roles. The compiled block can include padding.

| M | Native tile (output M × N × reduction K) | Supply stages (start) | K splits | MMA orientation | Row grouping | TMEM slots | Epilogue width |
|---|---:|---:|---:|---|---:|---:|---:|
| 1 | vector route | — | — | — | — | — | — |
| 2–16 | 16 × 64 × 256 | 5 | 2 | swapped | 1 | 1 | 64 |
| 17–32 | 32 × 64 × 256 | 4 | 2 | swapped | 1 | 1 | 64 |
| 33–64 | 32 × 64 × 256 | 4 | 1 | swapped | 4 | 1 | 64 |
| 65–128 | 128 × 64 × 128 | 4 | 2 | swapped | 1 | 1 | 64 |
| 129–256 | 64 × 128 × 128 | 4 | 1 | natural | 1 | 1 | 128 |
| >256 | 128 × 256 × 64 | 4 | 1 | natural | 4 | 2 | 64 |

- **Representative local footprint** [MEASURED, job 1795756218, launch 0] — At `wl0`, `M=256`, the seeded native route had 128 CTAs, 256 threads per block, 213084 bytes of dynamic shared memory, zero local spill sectors, `tensor_pct=58.67%` and `stall_barrier=8.91` in the NCU metric's reported units. The grid follows from `ceil(M/64) × ceil(N/128) = 128` [ESTIMATE, tile and worker-cap accounting]. This sample carries neither numeric correctness nor full-card timing.
