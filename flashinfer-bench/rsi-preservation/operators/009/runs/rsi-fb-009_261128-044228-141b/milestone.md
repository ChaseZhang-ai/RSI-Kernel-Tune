# rsi-fb-009 milestone

## 0. Problem statement and target

- Dense FP16 GEMM with a destination-passing output. The frozen inputs and workload group are in `eval/leaderboard/problem.json` and enumerated in the Worked Example.
- [MEASURED, official B200] Architecture reference `T_b` is `0.020025820182257865 ms` device-time geomean over the full card (`arch_baseline.json`, `cupti_kernel_span`). The card measures the candidate via `eval/bench.py`. The eager `torch.matmul(A, B.T)` definition is the correctness golden. `eval/ncu_run.py` is the profiler entry point, and this run has NCU collection disabled (`loop.toml`).
- [MEASURED, official B200] The stop threshold below is the geomean of the frozen card's `t_sol_ms` values in the same device window. The official objective is full coverage and SOL `1.000000`, the public leader in `prior/B200_CAMPAIGN.json`.

target_ms: 0.0086476865
target_window: device

- Hardware policy (`prior/HARDWARE.md` and run constraints) targets NVIDIA B200 SM100/SM100a with a 148-SM scheduling budget. Use `2.25e15` dense FP16 FLOP/s (diagnosis) and `8 TB/s` HBM (`agent/student.md`) as B200 specification ceilings. GB300 SM103 is for correctness, compatibility and diagnostics. Model each operation and datatype at the smaller of verified local and B200 capacity, with B200 normalized to 1.0.
- B200 resource ceilings from the run hardware policy. Use 48 KiB static/default shared memory per CTA, 227 KiB total per CTA with opt-in, and 228 KiB per SM. Use at most 255 registers per thread and 65,536 32-bit registers per SM. Enforce 1,024 threads per CTA and 64 warps, 2,048 threads and 32 CTAs per SM. Limit clusters to 8 CTAs unless explicit SM100 support and opt-in permit up to 16. Cap TMEM at 512 columns per SM, including concurrent allocations rounded to the target granularity. Cap HBM at 180,000,000,000 bytes, including native allocations, allocator and harness workspace, and runtime headroom.
- Derive the device architecture at runtime. For persistent grids, split counts and per-SM workspace, use the queried SM count clamped by `FK_TARGET_SMS` when set. The local setting is 148 under the run hardware policy. Include concurrent CTAs and use the strictest effective residency limit after allocation rounding.

## 1. Problem contract (Math Spec)

| Tensor | Role | Shape | Dtype | Layout |
|---|---|---|---|---|
| `A` | Input | `[M, K]` | FP16 | Rows indexed by output row, then reduction coordinate |
| `B` | Input | `[N, K]` | FP16 | Rows indexed by output column, then reduction coordinate |
| `C` | Output | `[M, N]` | FP16 | Preallocated destination, indexed by output row and column |

`run(A, B, C)` writes the full destination. Each `C[m,n]` is the FP16 output of the dot product of row `m` of `A` and row `n` of `B` over the full reduction dimension. Preserve input contents and honor the card's tensor strides and alignment.

## 2. Decision DAG + phase order

- **M0** → deliver the coverage-safe dispatch foundation with `D0.1`, then file the separate `M0-gate` row. The dispatch contract assigns supported inputs to a legal single-launch path with the existing destination ABI and precision. There is no cross-kernel workspace or MMA-to-MMA operand intermediate for this decision.
- `arch_baseline.json` has no reference NCU signature. Verify dispatch with a synchronized probe and the exported candidate's SM100 compiler resource metadata.

## 3. Decision details

### D0.1 Coverage-safe dispatch

- **Action** — Use the retained seed as the coverage control and change one dispatch predicate or branch target per candidate, with synchronized replays and an SM100 launch-resource check for the changed branch. [VERIFY: correctness]
- **Purpose** — Isolate launch and coverage failures while preserving the single-launch FP16 destination contract and the seed's FP32 accumulation. Record the observed kernel and grid, rather than inferring execution from the dispatch predicate.
- **Trigger condition** — The latest completed B200 trial and strongest incomplete trial have runtime errors on the replay cases in the Worked Example. Replay all listed cases through the public entry with the frozen input construction. Cover the first launch and the card's shifted timing buffers, synchronizing after each call. Capture dtype, strides, pointer alignment, stream, compiled target, selected kernel, and launch geometry. Where exact trial artifacts are available through permitted inputs, replay them against the control. Record an unavailable artifact or an unreproduced failure explicitly. [ESTIMATE] A partial row tile in the descriptor raster regime is a candidate for dispatch to a masked, stride-aware kernel, since that path can predicate the tail directly. Test it with the persistent scheduling policy held fixed. The matched case must use the new route and a full-tile control in the same regime must retain its original route. A local replay that succeeds on both paths leaves official runtime behavior open.
- **Cost** — An eligibility check adds host dispatch work and the alternate path can change tensor-core utilization and resources. Record the actual SM100 compile target, block size, register count and spills, static and dynamic shared memory, TMEM where used, and effective CTA residency for each changed specialization. Account for the reported allocation granularity and the budgets in §0. Reject a candidate that fails SM100 compilation, exceeds a resource ceiling, selects a different route outside its declared predicate, fails synchronization, or fails the card's output checks. Official B200 coverage and score determine promotion.
- **Depends on** — None. Inputs are the frozen card and the retained seed.

Dispatch ruling scope [SYNC: none] [GATHER: none] [PHASE: none]. This decision introduces only host-side branch selection over affine GEMM paths and keeps the selected kernel's internal handoff and consumer schedule fixed.

### M0-gate

- [ ] Whole-machine smoke prerequisite — a passing GPU probe on the delivery tree must lower and complete each delivered kernel at the actual card shapes. Synchronize each launch and record the job and workload outcomes. The smoke certificate covers launch completion.
- [ ] Correctness [VERIFY: correctness] — the frozen card's full workload group passes its numeric and integrity checks. The required coverage is the cardinality of the frozen group in the Worked Example.
- [ ] Mechanism-verification line [VERIFY: correctness] — require a GPU probe verdict that confirms the actual selected kernel completes for every named replay, with the declared route change on the affected inputs and zero route changes on controls outside the predicate. [ESTIMATE] One matching route per input and zero route mismatches follow from the single-launch dispatch contract. Attach the changed branch's SM100 compilation and resource report showing it fits §0. The frozen architecture baseline provides the workload scope and no launch signature. The synchronized probe tests branch selection directly.

**Gate ruling.** `PASS` records one line with `[MEASURED, job N]` evidence. Use `N/A` only to remove a line that proves structurally inapplicable at runtime. `DEFERRED` requires measured reference reachability within the same resource envelope, measured nonresponse of this phase's levers with a mechanism explanation, and a named later gate with a falsifiable receiving mechanism. Correctness and structural completion are rigid. `INFEASIBLE` follows §6. Close every line at the final gate, and resolve any missed mechanism check before closing the milestone.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| None recorded | | | |

## 5. Global correctness / performance gate

- The frozen `eval/bench.py --mode correctness` uses the full SOL-ExecBench group and the definition reference. Tolerances from `eval/leaderboard.py` are absolute `1e-2`, relative `1e-2`, and required matched ratio `0.99` per output, with the card's finite-value and integrity checks. The elementwise bound is `atol + rtol × |reference|`.
- Require a complete official B200 evaluation for promotion. Compare its SOL and coverage with the retained seed, and use the same-window device geomean against §0 for the driver stop threshold. Local timings are diagnostic. M0 closes on coverage, dispatch conformance and launch-resource evidence.

## 6. Rules

- Deliver substeps independently or together when dependencies permit. File the closing gate as its own row. In the build phase record compile and probe self-checks on NEUTRAL rows. After green record each delivered tree's eval, using the same tree's prior reading for an unchanged gate row when available.
- Mount high-risk launch mechanisms one at a time, with smoke after each. If the same bundle fails twice in a row, unbundle it. Any temporary conservative delivery uses the `[PLACEHOLDER: …]` ledger and must be cleared with `[RESTORED: …]` before gate closure.
- Record the shared budgets and knobs of any bundle, join decision IDs with `+`, and attribute a revert to the whole bundle. After green retain improvements within the official B200 measurement discipline and settle a declared companion group's performance at its closing gate.
- Cite the source with `[MEASURED]` for observations and `[ESTIMATE]` with its basis for predictions. Distinguish frozen card and hardware specifications from job evidence. Freeze the destination ABI and resource topology when M0 closes.
- Read the current card and `kernel.py`, the supplied `prior/` inputs and `hw_kb/`. Use the retained source in place as the control. Check `prior/SOURCES.json` before copying any prior code. The student's restricted reads are original oracle source and private reference trees listed in `loop.toml`. Reject copied implementation bodies, code copied from public pages into the milestone, KB or probes, trial-specific checks, and changes to the frozen judge or evaluator.
- Before claiming `INFEASIBLE`, compare each missed metric with the measured reference and give the reachability counterproof required by POLICY. The driver accepts a stop through meta diagnosis only when reachability is BLOCKED and the optimistic floor exceeds 1.20 times the target under POLICY §3.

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

Frozen card `eval/leaderboard/problem.json` specifies 25 FP16 cases with `N=5120` and `K=2048`.

| Workload | M | Workload | M | Workload | M | Workload | M | Workload | M |
|---|---:|---|---:|---|---:|---|---:|---|---:|
| wl0 | 6 | wl5 | 16 | wl10 | 63 | wl15 | 5 | wl20 | 32 |
| wl1 | 1 | wl6 | 172 | wl11 | 2 | wl16 | 25 | wl21 | 12853 |
| wl2 | 34 | wl7 | 16294 | wl12 | 93 | wl17 | 8 | wl22 | 11006 |
| wl3 | 17 | wl8 | 12251 | wl13 | 4 | wl18 | 492 | wl23 | 8828 |
| wl4 | 952 | wl9 | 64 | wl14 | 289 | wl19 | 14915 | wl24 | 128 |

[MEASURED, official B200] `prior/B200_CAMPAIGN.json` identifies submission **106595** as the control with SOL `0.395232` and `25/25` timed. Submission **107858** is the latest completed trial with SOL `0.350364` and `23/25` timed. Submission **107791** is the strongest incomplete trial with SOL `0.387096` and `24/25` timed.

| Trial | Synchronized replay | Frozen UUID | Official outcome |
|---|---|---|---|
| 107858 | `wl0`, `M=6` | `b0a78c88-11ee-4f4e-a818-184c13c6f2e5` | `RUNTIME_ERROR` |
| 107858 | `wl19`, `M=14915` | `bc2ff685-f855-40e2-9890-991117e88b29` | `RUNTIME_ERROR` |
| 107791 | `wl10`, `M=63` | `c7b9632f-de06-427b-b979-9ada3a011fa0` | `RUNTIME_ERROR` |

- The seed's contiguous aligned paths for these cases are short-row pointer GEMM, persistent GEMM and descriptor raster GEMM, respectively (`prior/submission.py`). Control replays on GB300 must use the B200 scheduling cap. Apply that cap equally in probe copies if the seed needs a probe-only adjustment to honor `FK_TARGET_SMS`.
- Both failures in 107858 fall outside its new `M=33–64` pointer route. That trial also changed the persistent grid cap. Treat the failure cause as open. For an isolated partial-tile dispatch candidate, `wl10` exercises the changed route and `wl9` (`M=64`) checks the full-tile control. `wl0` and `wl19` check the other two seed routes. Complete the full smoke and correctness gate after these targeted replays.
