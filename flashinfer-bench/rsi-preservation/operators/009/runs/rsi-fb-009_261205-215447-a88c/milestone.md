# rsi-fb-009 milestone

## 0. Problem statement and target

- Operator — dense FP16 projection with variable row count and fixed input and output widths. Each card workload runs the destination-passing entry `kernel.py:run(A, B, C)`.
- Correctness reference — the eager matmul in `eval/leaderboard/problem.json`, judged by the SOL-ExecBench tolerances in `eval/leaderboard.py`.
- Scoring and timing reference — the board's T_b, [MEASURED] 0.020025820182257865 ms geometric mean on the card workloads, using the CUPTI kernel-span device window (`arch_baseline.json`, `loop.toml`, `window.toml`). The governor threshold is about 43.18% of T_b [ESTIMATE, ratio of the configured threshold to the measured baseline].
- Hardware — B200, SM100, Triton mode (`arch_baseline.json`, `loop.toml`). Read the active SM count and launch resource limits from the job device. This run has no measured peak or NCU resource signature.
- Global stop condition — the configured device-window threshold from the run governor and task configuration.

target_ms: 0.0086476865
target_window: device

## 1. Problem contract (Math Spec)

- Inputs — `A[M,K]` and `B[N,K]`, FP16, with the reduction axis last. The board supplies contiguous row-major inputs. Preserve the seed's stride-aware path for tensors outside the fast-path layout or alignment requirements.
- Output — preallocated FP16 `C[M,N]` in row-major order on the board. Write into the supplied destination.
- Definition — for each valid row and column, `C[m,n] = sum over k of A[m,k] * B[n,k]`, with final conversion to the output dtype. For an empty row dimension there are no output elements.

## 2. Decision DAG + phase order

- M0 — D0.1 is the root. Deliver or certify the seeded dispatch and writeback architecture, then submit the separate `M0-gate`.
- Architecture evidence — the existing workspace `kernel.py` matches `prior/kernel.py` byte for byte. Its contract and launch parameters below are source-derived. The archived B200 results in `prior/EVIDENCE.md` describe earlier submissions.
- Measurement limits — `arch_baseline.json` supplies T_b latency only. Its NCU fields are empty and the NCU preflight failed. Use GPU activity records and functional probes to check the source-derived architecture predicates. The current lineage has yet to produce student timings or correctness.

## 3. Decision details

### D0.1 Seeded row-count dispatch with direct destination writeback

- Action — preserve a single compute launch per nonempty call, selecting a row-specialized FP32 reduction, stride-aware pointer GEMM, descriptor raster GEMM, or persistent tensor-core GEMM according to the seed dispatch.
- Purpose — keep the small-row cases parallel across output columns, reuse the weight tile across rows where the descriptor route applies, and amortize large-row scheduling across resident CTAs.
- Trigger condition — initial build of the board entry. Dispatch by row count after checking contiguity and base alignment. See the Worked Example for the seed's ranges and launch geometry.
- Cost — several compiled specializations. The persistent route reserves shared memory for operand and store staging, plus tensor memory for FP32 accumulator slots. Accumulator and operand residency scale with the tile, and operand storage scales with the number of live stages.
- Depends on — none (M0 root).

[VERIFY: correctness] Use GPU launch activity for dispatch and direct-write conformance, and exact-data probes for the persistent handoff, coverage and destination writes. Certify the admitted seed in place where it already satisfies the contract.

| Route | Consumption path and live resources |
|---|---|
| Row-specialized reduction | Each CTA reduces a strip of output columns over the full reduction axis and reuses the loaded weight strip across the small row set. FP32 partials stay CTA-local through the final FP16 write. |
| Pointer and descriptor raster | Each CTA owns one output tile, consumes paired input tiles over the reduction axis, retains a tile-local FP32 sum, and converts once on writeback. The pointer route carries explicit strides. The raster groups row tiles and uses the seed's operand orientation and matching epilogue orientation. Tail rows stay outside valid output stores. Staging and register allocation for the dot are compiler-managed. |
| Persistent input supply [SOURCE: smem] | The load role lands the row tile of each FP16 input in its own shared staging ring. The MMA role consumes matching operand slices only when ready and releases each stage after consumption. One stage covers one K slice of the consumer. Logical operand payload is `S * (BM + BN) * BK * sizeof(FP16)` bytes for `S` live stages, plus barrier storage and layout padding [ESTIMATE, tile inventory]. |
| Persistent epilogue [SOURCE: smem] | The FP32 accumulation remains in tensor memory across K slices. The store role drains the completed slot in column partitions through a shared FP16 output tile into C and releases the slot for reuse. Logical output staging is `BM * PART * sizeof(FP16)` bytes [ESTIMATE, tile inventory]. Alternating accumulator slots allow the next tile to accumulate while the preceding tile drains. Keep the register allocation compiler-managed and bounded by supported launch resources. |

- [SYNC: mbarrier-pipeline] on the persistent route. Operand stages and accumulator slots each have producer-ready and consumer-release ownership across reuse. Other routes have no explicit split supply roles.
- [GATHER: none] Operand addresses are affine functions of tile coordinates and strides.
- [PHASE: none] The persistent route has one MMA consumer role per CTA. The epilogue drains its completed tiles.
- The workspace seed uses shape-selected initial staging depths. The topology fixes the producer/consumer ownership and granularity. Keep stage depth and compiler allocation settings out of gate equalities.

### M0 Gate

1. **Whole-machine smoke certificate** — use the lineage's GPU smoke path to lower and synchronize the admitted entry at every real card shape. Record a passing launch certificate before submitting the gate row. The smoke checks launch completion.
2. **Correctness** [VERIFY: correctness] — the unmodified board suite passes every card workload and confirms the destination-passing contract.
3. **Mechanism-verification line** [VERIFY: correctness] — on the warmed single entry call for each nonempty card workload, record CUPTI/CUDA kernel activities and compare the observed route and grid with the Worked Example mapping. Require one compute activity and zero separate reduction, conversion or copy kernels [ESTIMATE, a CTA owns the full K reduction of each output tile and writes C directly]. On a representative irregular tail, prefill C with a sentinel and check that all valid entries are overwritten within the board tolerance. A correct output with an extra kernel or the wrong launch geometry fails this line.
4. **Persistent handoff mechanism-verification line** [VERIFY: correctness] — substitute for the unavailable `stall_barrier` profile. Run the production persistent path with exactly representable data that distinguishes successive K slices and output tiles, on a real shape whose grid reuses both rings. Check zero output mismatches after repeated wraps and at the final drain [ESTIMATE, each stage and slot should transfer ownership once per use]. Include the launch record to confirm the persistent route ran. This tests handoff and output ownership.
5. Record the same-window device geomean and compare it with the measured T_b for context. Close M0 on correctness and mechanism evidence. Apply the absolute threshold only as the governor's global stop condition.

## 4. Known dead ends

- Current trajectory — none. Iteration zero stopped at decision selection with an empty status ledger.
- Tooling — the NCU helper build failed at `Python.h` in preflight. Treat missing counter data as unavailable.

## 5. Global correctness / performance gate

- Correctness — use the board's per-workload verdict, including tensor sanity and any workload overrides. The evaluator's default SOL contract is `max_atol = max_rtol = 0.01` with matched ratio at least `0.99` [ESTIMATE label for gate constants, sourced exactly from `SOL_TOLERANCE_DEFAULTS` in `eval/leaderboard.py`].
- Performance — compare the device-window geometric mean over the entire group against §0 using the card's timing path and basis. Record the window and basis with every latency used for comparison. Missing workload results fail the full-group health check.
- If a mechanism line misses, use its launch or probe evidence to localize the failure before closing the gate.

## 6. Rules

- Free delivery granularity within M0. Build checkpoints record compilation and applicable GPU probe evidence. Submit the gate as its own row and run the full evaluation there. After green, measure each changed tree once and retain only improvements within the driver's noise policy. Reuse the reading for an unchanged tree. In a bundled record join decision IDs with `+` and identify shared tile, memory and synchronization budgets. Attribute the result to the bundle and unbundle before retrying an unchanged failure.
- For newly mounted launch-sensitive mechanisms, smoke each separately. If the same bundle fails whole-machine twice in a row, unbundle it and isolate the failure. Any temporary conservative delivery under that trigger requires a `[PLACEHOLDER: …]` ledger entry and a matching `[RESTORED: …]` before gate closure. Freeze the interface and topology after M0.
- Use [MEASURED] for observed GPU or board values with their source and [ESTIMATE] for derived budgets, expected signatures and source-derived settings awaiting certification.
- Gate rulings — **PASS** records the evidence. **DEFERRED** requires a measured reference at the same or worse resource envelope that meets the line, measured local non-response with a mechanism explanation, and a named receiving milestone with a falsification check. The last structural gate must close each deferred line or rule it INFEASIBLE. **INFEASIBLE** requires a metric-by-metric reference comparison and the governor's reachability counter-proof before stopping via meta diagnosis. A reference that meets the line in the same resource envelope rules out that finding. **N/A** is reserved for structurally inapplicable lines. Correctness and required structural predicates are binary and stay with their owning phase.
- Performance hygiene — any relaxed early health check must describe the failure it catches and the variation it admits. Put the tightened line in its owning phase. Govern a declared companion group's intermediate performance at its closing gate. Refine an independent regression beyond noise before freezing, and use A/B measurement when the direction of a proposed gain is uncertain.
- Provenance — permitted inputs are the workspace kernel and evaluation contract, this run's supplied evidence, the admitted `prior/` tree, and the authorized hardware KB. The existing workspace seed is the starting tree. Reuse source code only with verified license permission. Keep oracle bodies, sealed reference internals and unauthorized branches outside the student path. Public material may inform independently written explanations. Copied public or unauthorized code and attempts to bypass the frozen harness are rejectable under the run rules.

## Worked Example

- [MEASURED, board configuration in `eval/leaderboard/problem.json`] `N=5120`, `K=2048`, with 25 scored workloads. The representative `wl0` has `M=6`, `wl14` has `M=289`, and `wl7` has `M=16294`.
- [ESTIMATE, source-derived launch parameters from the admitted seed] Read the dispatch table top-down. Tile values are `BM×BN×BK` where applicable. The fast-path alignment check is 16 bytes for each tensor.

| Predicate | Route | Tile or output strip | Starting launch settings |
|---|---|---|---|
| Empty M | No launch | — | — |
| Noncontiguous or misaligned tensor | Pointer | 32×128×64 | 4 warps, 3 stages |
| M ≤ 2 | Row-specialized reduction | 4 columns, full K | 8 warps for M=1, 4 for M=2 |
| M ≤ 8 | Pointer | 16×16×128 | 2 warps, 4 stages |
| M ≤ 16 | Descriptor raster | 16×32×256 | 2 warps, 3 stages |
| M ≤ 32 | Descriptor raster | 32×32×256 | 4 warps, 3 stages |
| M ≤ 64 | Descriptor raster | 64×64×128 | 4 warps, 4 stages |
| M ≤ 128 | Descriptor raster | 128×64×128 | 4 warps, 4 stages |
| M ≤ 192 | Descriptor raster | 64×64×128 | 4 warps, 3 stages |
| M ≤ 384 or 768 < M ≤ 1024 | Persistent | 128×128×64 | 5 operand stages, 64-column store partition |
| M ≤ 768 | Persistent | 128×256×64 | 4 operand stages, 128-column store partition |
| Remaining M | Persistent | 128×256×64 | 4 operand stages, 32-column store partition |

- [ESTIMATE, source-derived topology] The descriptor raster and persistent routes group 4 row tiles. Persistent CTAs have 4 default epilogue warps with a single warp each for load and MMA, and 2 FP32 tensor-memory slots. The row-specialized grid has `N / strip_width` CTAs. The pointer grid has dimensions `(N / BN, ceil(M / BM))`. The raster flattens these dimensions into one grid. The persistent grid is capped at the active SM count and strides across remaining output tiles.
- [ESTIMATE, derived from the table] On aligned `wl0`, expect one pointer-GEMM launch with grid `(320, 1)`. On `wl7`, the persistent path has 2,560 logical tiles and 32 K slices per tile. Use its observed SM-capped launch to check repeated ring reuse and the partial final M tile.
