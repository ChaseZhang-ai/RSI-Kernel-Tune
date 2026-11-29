# rsi-fb-011 milestone

## 0. Problem statement and target

- Operator — dense, destination-passing FP16 GEMM with row-major inputs and a transposed mathematical view of the weight matrix. The fixed workload set is in the Worked Example and `eval/leaderboard/problem.json`.
- Correctness reference — the card's eager `torch.matmul(A, B.T)`. Run the card's correctness and device-timing entry points through `gpu_entry.sh`. `window.toml` defines the boundaries of the reference and student calls.
- Timed reference — [MEASURED, archived B200 `arch_baseline.json`] official SOL-ExecBench scoring baseline `T_b` at `0.07118616651002772 ms`, the geometric mean of the card's per-workload device spans (`cupti_kernel_span`). The explicit target in `task.toml` is approximately `T_b / 1.8` [ESTIMATE, ratio from the archived baseline and configured target].
- Campaign objective — official B200 SOL `1.0`, the public leader in `prior/B200_CAMPAIGN.json`. The RSI device-time threshold is a separate run setting. Rank and promote by full-coverage official B200 results. Use GB300 for compatibility, correctness, and diagnostics.

target_ms: 0.0395617509
target_window: device

### Hardware envelope

Use `prior/HARDWARE.md` as the B200 hardware contract on both machines. [ESTIMATE, B200 specification and run policy] Target SM100/SM100a, with 148 SMs and 2.25 PFLOP/s peak dense FP16. Use SM103 for local execution and cross-compile the export for SM100. The precision path is FP16 with FP32 accumulation throughout M0.

- [ESTIMATE, B200 specification] Budget 48 KiB default shared memory, 227 KiB opt-in per CTA, and 228 KiB per SM. Count padding, synchronization storage, and concurrent CTAs. TMEM is limited to 512 columns per SM, including allocation rounding and simultaneous CTAs.
- [ESTIMATE, B200 specification and run policy] Budget 65,536 registers, 64 warps, 2,048 threads and 32 CTAs per SM, with at most 255 registers per thread and 1,024 threads per CTA. Use the strictest residency bound from compiled resources. The portable cluster ceiling is 8 CTAs. These paths use independent CTAs.
- [ESTIMATE, B200 specification and run policy] Keep allocations within 180,000,000,000 HBM bytes, including the harness, and leave runtime headroom. Cap persistent scheduling by `FK_TARGET_SMS` clamped to the queried SM count, using the queried count when the override is absent. Use B200-normalized resource and throughput budgets.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype | Layout |
|---|---|---|---|
| `A` | `[M, K]` | FP16 | Row-major, strides `(K, 1)` |
| `B` | `[N, K]` | FP16 | Row-major, strides `(K, 1)` |
| `C` | `[M, N]` | FP16 | Row-major, strides `(N, 1)`, caller-provided |

`run(A, B, C)` overwrites `C`. For every output row `m` and column `n`, `C[m,n]` is the FP16 result of the sum over `k` of `A[m,k] × B[n,k]`. Each call uses its current inputs and output addresses. The card defines the numerical and integrity checks.

## 2. Decision DAG + phase order

- **M0 — Restore the verified seed.** Establish the destination and reduction contract, its row-count dispatch, and the persistent topology in one phase. The exact-tile routes take precedence over the broader small-matrix dispatch. Close with the standalone `M0-gate` after the whole-card smoke certificate.
- **Edges** — `D0.1 → {D0.2, D0.3, D0.4}`, `D0.3 → {D0.5, D0.6}`. The gate follows all deliveries. The §3 dependency fields are authoritative.
- **Architecture evidence** — [MEASURED, official B200 #107615] `0.405368` SOL and complete workload coverage. The recorded SHA-256 in `prior/B200_CAMPAIGN.json` matches the staged `kernel.py` and `prior/submission.py`. Use the staged seed directly for the M0 delivery. [MEASURED, official B200 #107868] `0.391982` SOL with complete coverage supports retaining #107615 as the foundation.
- **Mechanism reference** — the scoring-baseline archive has device timings and no per-kernel NCU signature. This run has `ncu_available = false` in `loop.toml`. Use compiler and job-probe evidence for M0 topology and dispatch. The D0.6 historical compile reading is in the Worked Example.

## 3. Decision details

### M0 — Seed architecture and runnable delivery

#### D0.1 Destination and reduction ownership [VERIFY: correctness]

- **Action** — Use the caller's output directly, with one CTA owning the complete reduction for each output tile and with FP32 accumulation before the final FP16 write.
- **Purpose** — Preserve the card interface and establish one precision and buffer-ownership contract for every route.
- **Trigger condition** — Every card invocation, including fresh destination addresses on warm calls.
- **Cost** — Each owner traverses the full reduction dimension. No global split-reduction workspace is required [ESTIMATE, seed data flow].
- **Depends on** — none.

#### D0.2 Single-row vector reduction [VERIFY: correctness]

- **Action** — Use a direct vector reduction over the reduction dimension for the single-row regime, with each CTA owning a group of independent output columns.
- **Purpose** — Avoid matrix-tile padding when there is only one output row to compute.
- **Trigger condition** — The input has one row and meets the card layout contract.
- **Cost** — FP32 elementwise products and reduction state, with repeated activation reads across column groups [ESTIMATE, seed data flow].
- **Depends on** — ⇐ D0.1.

#### D0.3 Partial-tile small GEMMs [VERIFY: correctness]

- **Action** — Use the seed's masked pointer-load MMA for the lowest multi-row regime and its weight-first descriptor-fed MMA for the next regime, masking the logical row tail at the output.
- **Purpose** — Keep small problems on one direct launch and handle partial rows without changing the output layout.
- **Trigger condition** — The row count is within a small-GEMM regime in the Worked Example and has no exact-tile specialization. The masked pointer path zero-fills inactive input rows. The descriptor path uses padded row tiles with descriptor boundary handling.
- **Cost** — Padded MMA work on partial tiles and descriptor setup on the weight-first route. Each route holds one FP32 accumulator tile through the reduction [ESTIMATE, seed data flow].
- **Depends on** — ⇐ D0.1.

#### D0.4 Persistent paired operand supply and output drain [VERIFY: correctness]

- **Action** — Use the seed's persistent Gluon GEMM with grouped tile traversal, dedicated input and MMA workers, paired TMA operand staging, and a sliced TMA output drain from alternating FP32 TMEM accumulators.
- **Purpose** — Overlap operand arrival with reduction and let the drain consume the previous output tile while the MMA worker owns the next one.
- **Trigger condition** — The row count exceeds the small-GEMM range. Launch no more CTAs than the lesser of the effective SM count and the output-tile count.
- **Cost** — A stage owns paired FP16 operand buffers from TMA arrival until MMA consumption. A completed TMEM slot remains live through its final slice read. The drain holds one converted FP16 slice in registers and one output staging slice in shared memory, with store completion required before staging reuse. Ready, free, done and release state add shared storage. See the Worked Example for the starting resource bill [ESTIMATE, seed topology].
- **Depends on** — ⇐ D0.1.

[SYNC: mbarrier-pipeline] A stage's ready signal guards paired operand arrival and its free signal guards producer reuse after MMA consumption. The completed-slot and released-slot signals coordinate the MMA worker with the drain. Store completion guards epilogue shared-buffer reuse. [GATHER: none] All addressing is affine in the assigned tile and reduction coordinates. [PHASE: none] The MMA worker is the sole consumer of the operand ring.

#### D0.5 First exact-tile pointer GEMM [VERIFY: correctness]

- **Action** — Add the seed's unmasked pointer-load GEMM for the smaller exact-row tile, with FP32 warp-MMA accumulation.
- **Purpose** — Preserve the verified direct route with no partial-row work on the first exact-fit case.
- **Trigger condition** — The row count equals the smaller exact tile and the contiguous inputs meet its full-tile divisibility conditions. Select it ahead of the generic small routes.
- **Cost** — A distinct launch specialization with no extra global scratch. Starting configuration and historical compiled shared-memory footprint are in the Worked Example.
- **Depends on** — ⇐ D0.3.

#### D0.6 Second exact-tile pointer GEMM and coverage anchor [VERIFY: correctness]

- **Action** — Select the seed's unmasked pointer-load GEMM with FP32 accumulation for the larger exact-row tile ahead of the descriptor-fed route.
- **Purpose** — Preserve the dispatch that gave the previously failing coverage case a full official B200 pass.
- **Trigger condition** — The contiguous FP16 input row count equals the larger exact tile and the output and reduction axes are divisible by their tile widths. Apply this input predicate for every call. The regression case is identified in the Worked Example.
- **Cost** — A distinct launch specialization using compiler-managed shared memory and TMEM. The worked-example footprint must fit the B200 ceilings, including allocation rounding and residency. [MEASURED, official B200 campaigns] #107479 reported `0.401863` SOL with a runtime error on this case. #107615 passed the same case and the whole manifest at `0.405368` SOL. The campaign gives an empty error detail for #107479.
- **Depends on** — ⇐ D0.3.

### M0 intermediate consumption-path ledger

| Value or buffer | Producer → consumer | Ownership and access | Basis and falsifier |
|---|---|---|---|
| MMA output consumed by another MMA | None | Each MMA chain ends in the output path. | Seed reduction topology |
| Persistent operand stages | TMA producer → MMA worker | Paired FP16 shared-memory tiles. TMA bulk writes and shared-memory descriptor MMA reads. Reuse is gated by consumption. | [ESTIMATE, seed source] A ring-wrap launch or any tail row that yields stale operands falsifies the handoff contract. |
| Persistent output stage | Drain → TMA store | FP32 slots live in TMEM, with a shared-memory FP16 output slice fed by the drain's register stores and read by TMA bulk. Store completion protects slice reuse. | [ESTIMATE, seed source] Wrong slice or row-tail output after slot reuse falsifies the drain contract. |

For direct Triton routes, operand staging and register/TMEM allocation are compiler managed. Check compiled resources against the B200 envelope. Stage depths in the Worked Example are starting values. For the persistent path an operand stage supplies one paired MMA reduction beat.

### M0 Gate (`M0-gate`)

1. **Prerequisite `[VERIFY: correctness]`** — A passing whole-card smoke job for the delivery tree must show that every manifest workload lowers and completes its launch on GB300, including both exact-tile routes and every persistent configuration. Record the job and synchronize after each workload.
2. **Full coverage `[VERIFY: correctness]`** — The unchanged card judge passes every manifest workload and its integrity checks. The closing row records the full group reading under the device window. M0 closes on correctness, architecture conformance and mechanism verification.
3. **Mechanism-verification line for D0.6 `[VERIFY: correctness]`** — For wl24, compile the actual selected specialization from the export for SM100/SM100a and record compiler target, shared-memory bytes, TMEM columns and register usage. Confirm the pointer-load route is the sole GEMM launch for that case using a job probe of `run`. Compare the compiled FP16-input/FP32-accumulation specialization and its resource report with the #107615 footprint in the Worked Example and enforce the B200 limits. A compile error, dispatch mismatch, or out-of-budget footprint fails this line.
4. **Shifted-buffer regression `[VERIFY: correctness]`** — For wl24, run `run` on fresh shifted `A`, `B`, and `C` buffers with the manifest dtype, shape, strides and SOL alignment in the Worked Example. Exercise multiple distinct nonzero offsets from the card's shift sequence, synchronize and compare each result to the card reference under the same tolerance and integrity checks. Report the offsets, matched ratio and maximum absolute error in the probe job. Any launch or numerical failure blocks closure.
5. **Persistent topology `[VERIFY: correctness]`** — Verify compiled resources against the B200 ceilings and record a paired-stage ring-wrap and output-slot reuse probe on a persistent worked-example case with a partial row tile. The probe must show completed launches and reference-matching output through reuse, with the paired operand and alternating accumulator allocation visible in the compiled artifact. A launch, footprint or output failure blocks closure.

**NCU analysis (advisory)** — `[VERIFY: ncu-direct]` If a same-case B200 architecture-reference profile becomes available, compare persistent `stall_barrier` against its measured reference band (upper bound `1.25 × ref` [ESTIMATE, policy band]). Diagnose an elevated result at the ready/free and done/release handoffs. The active mechanism evidence for this run is the compiler and probe evidence above.

**Gate rulings**

- **PASS** — Record one line with `[MEASURED, job N]` and the observed result for each passing check.
- **N/A** — Remove a line proved structurally inapplicable at runtime.
- **DEFERRED** — Requires a reference that meets the line in the same resource envelope, measured failure to move it with local levers and a mechanism explanation, and a named later gate with a falsifying test. Correctness and architecture completion are required at M0. M0 is the last gate in this graph and must close every applicable line.
- **INFEASIBLE** — Apply the Rules clause and report the metric-by-metric evidence to the meta loop.

## 4. Known dead ends

- [MEASURED, current `run.log`] Iteration 0 stopped with `EXHAUSTED` because the milestone was missing. The current run produced zero optimization verdicts.
- [MEASURED, official B200 #107479] The missing workload was the exact-tile regression case in the Worked Example. D0.6 is the coverage repair verified by #107615. The historical runtime error remains unattributed.

## 5. Global correctness / performance gate

- Correctness uses the card's SOL-ExecBench judge and keeps the entire manifest, inputs, DPS convention, and integrity checks. [ESTIMATE, fixed card protocol] The error bound is `0.01 + 0.01 × |reference|`, with a matched ratio of at least `0.99` and the card's dtype, shape, and finite-output checks.
- Device time uses the geometric mean of the official workload set under the card's window. [MEASURED, archived B200 `arch_baseline.json`] The device-span reference is `0.07118616651002772 ms`. Use the configured §0 threshold for RSI and use full-coverage official SOL for B200 ranking.
- Check a missing workload first at launch and dispatch, then against the card's numerical and integrity results. For a D0.6 mismatch, compare compiled target and resource metadata, and inspect the shifted-buffer shape, strides, alignment, and launch completion. For a persistent-path mismatch after buffer reuse, check ready/free and done/release ownership and the store completion boundary.

## 6. Rules

- Deliver decisions in dependency order with free commit granularity. Run compile and local probe self-checks for build deliveries. Record build deliveries as `NEUTRAL` until first whole-machine correctness PASS. Submit the gate as its own row. After first PASS, evaluate each delivery and retain the best verified tree. Record combined IDs joined by `+` and shared budgets for a multi-decision commit.
- Smoke-test each newly mounted high-risk runtime mechanism before mounting the next. If the same multi-decision bundle fails whole-machine verification twice, unbundle it before retrying. Record any temporary implementation as `[PLACEHOLDER: <decision> → <real form>]` and clear it with `[RESTORED: <decision>]` before closing the gate. Freeze the verified interface and topology at M0.
- Use `[MEASURED, job N]` for readings and `[ESTIMATE]` for derived expectations, with a source. Track official B200 coverage and scores separately from GB300 diagnostics. Keep the verified #107615 seed available while testing distinct follow-on decisions authorized by the graph.
- Read the staged seed `kernel.py`, its staged `prior/` artifacts, the card, and the applicable `hw_kb/triton/` entries. Treat hidden reference or competitor source, unlisted private artifacts, and previous run workspaces as forbidden. Use public material for mechanisms in your own words and certify through the GPU and KB process. A provenance audit rejects unauthorized code reuse or disclosure of a kernel implementation body in the milestone. Taking code from an allowed source requires applicable license permission.
- For an INFEASIBLE ruling, compare the failed metric to the measured reference under the same resource envelope, give the reachability bound and its evidence, and return it to meta. Only meta's accepted `cause_class: INFEASIBLE` diagnosis stops the loop on this basis.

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

**Fixed card scope** [ESTIMATE, fixed manifest values from `eval/leaderboard/problem.json`] — `N = 28672`, `K = 4096`, and 43 FP16 workload cases. Within each range below the row counts are in manifest order.

| Workloads | `M` |
|---|---|
| wl0–wl15 | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136 |
| wl16–wl24 | 128, 120, 112, 104, 96, 88, 80, 72, 64 |
| wl25–wl34 | 56, 48, 40, 32, 24, 16, 8, 4, 2, 1 |
| wl35–wl42 | 7, 35, 972, 70, 2053, 8192, 2379, 15 |

**Seed dispatch and starting values** [ESTIMATE, static transcription of the staged #107615 seed].

| Decision | Input predicate | Tile `(M, N, K)` or vector group | Warps / starting operand stages |
|---|---|---|---|
| D0.2 | `M = 1` | 4 output columns × full `K` | 4 warps, direct reduction |
| D0.3 | `1 < M < 16` | `16 × 64 × 128` | 2 warps / 4 stages |
| D0.3 | `16 < M ≤ 32` | `32 × 64 × 128` | 4 warps / 3 stages |
| D0.3 | `32 < M < 64` | `64 × 64 × 64` | 4 warps / 4 stages |
| D0.5 | `M = 16` | `16 × 64 × 128` | 4 warps / 1 stage |
| D0.6 | `M = 64` | `64 × 64 × 64` | 4 warps / 4 stages |
| D0.4 | `M > 64` | `128 × BN × 64` | 4 drain warps, 1 producer and 1 MMA worker before compiler rounding, with starting stages below |

| D0.4 row range | `BN` | Operand stages | Output slice columns | M group tiles |
|---|---:|---:|---:|---:|
| `64 < M ≤ 128` | 256 | 4 | 64 | 8 |
| `128 < M ≤ 256` | 128 | 6 | 64 | 8 |
| `256 < M ≤ 1024` | 256 | 4 | 64 | 8 |
| `1024 < M ≤ 4095` | 256 | 4 | 32 | 24 |
| `M > 4095` | 256 | 4 | 32 | 16 |

- [ESTIMATE, from D0.4 seed buffers] The largest raw shared-memory bill starts at `6 × (128 + 128) × 64 × 2 + 128 × 64 × 2 + (2 × 6 + 4) × 8 = 213120 bytes` before compiler padding. The two FP32 accumulator slots use up to `2 × 256 = 512` TMEM columns per CTA. The starting design budgets one persistent CTA per SM. Confirm rounded resources in the SM100 compiled report. `wl14` (`M = 144`) has a partial row tile and `2 × 224 = 448` output tiles over at most 148 CTAs, enough for each CTA to reuse an accumulator slot after its first two tiles.
- [MEASURED, campaign compile report for #107615] D0.6 used `65,552` dynamic shared-memory bytes per CTA and `64` TMEM columns per CTA, with compiler-observed `47` registers per thread. Treat the register reading as evidence and enforce the hardware ceilings. [MEASURED, archived campaign compile report for #107479] D0.5 used `12 KiB` shared memory per CTA.
- **D0.6 regression case** [ESTIMATE, fixed manifest and allocator contract] — `wl24`, UUID `995bbfe6-34a2-423d-8539-daa8bfa84483`, is contiguous FP16 with `A` shape `(64, 4096)` and strides `(4096, 1)`, `B` shape `(28672, 4096)` and strides `(4096, 1)`, and destination `C` shape `(64, 28672)` and strides `(28672, 1)`. The SOL allocator changes each base address by cumulative steps of `256 B` multiples up to `2048 B` per step. Keep that alignment and the original strides when shifting all three buffers in the probe.
