# rsi-fb-008 milestone

## 0. Problem statement and target

- Compute the board's dense FP16 down-projection GEMM for the workload group in `eval/leaderboard/problem.json`. The fixed axes and full workload list are in the Worked Example.
- Equivalence judge is the card's definition reference, PyTorch `matmul(A, B.T)`. Run the group judge through `python3 eval/bench.py` via the card's GPU job.
- Timing reference is the archived SOL-ExecBench board baseline `T_b` in `arch_baseline.json`. The archived device geometric mean is **0.0468682877 ms** [MEASURED, B200 board baseline]. The `window.toml` ledger matches the boundaries of a single call. Measure the student's CUPTI device span from its first kernel through its last kernel in the same call, including gaps within that span.
- The configured target is the geometric mean of the board's per-workload SOL values, **0.420463×** the archived reference time [MEASURED, ratio derived from the archived board timings and SOL table]. The outer threshold is **0.0236476634 ms** [ESTIMATE, target multiplied by the configured margin reported in the diagnosis].
- Hardware is NVIDIA B200 Blackwell, SM100 (`sm_100a`), with a nominal HBM peak of **8 TB/s** [ESTIMATE, specification from `docs/target-hardware.md`]. The board clock lock is **1500 MHz SM and 3996 MHz memory** [MEASURED, card and preflight job 1796479113]. Dense FP16 throughput at these clocks has no measured peak in this run. Reachability is OPEN.

target_ms: 0.0197063862  
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Role | Shape | Dtype | Layout |
|---|---|---|---|---|
| A | Input | `[M, K]` | FP16 | Row-major, K innermost |
| B | Input | `[N, K]` | FP16 | Row-major, K innermost |
| C | Destination | `[M, N]` | FP16 | Row-major, N innermost |

- For each valid output coordinate `(m,n)`, `C[m,n] = sum_k A[m,k] * B[n,k]` over the full shared K extent. The B index follows the physical `[N,K]` layout. A and B remain read-only.
- Expose a module-level positional `run(A, B, C)`. Write the entire preallocated C in place on the caller's stream and return `None`. The loop reads `kernel.py`. The board expects a single-file `submission.py`.
- For wrong results, check B's logical transpose, valid row coverage at tile tails, exact K coverage and the final destination indices.

## 2. Decision DAG + phase order

| Phase | Decisions | Closing gate |
|---|---|---|
| M0 | D0.1, then D0.2 and D0.3, which both use the D0.1 entry contract | M0-gate after the whole-machine smoke certificate |

- D0.1 gives the first runnable `run` on its assigned regime. D0.2 and D0.3 complete the other disjoint regimes within M0. The closing gate judges the whole group.
- Reference evidence [MEASURED, `arch_baseline.json`] supplies the device-time anchor. Its kernel list and NCU counters are empty. The NCU preflight failed during Triton initialization [MEASURED, job 1796479113]. Use the candidate's own GPU launch trace and a numerical scratch-contract probe for architecture conformance. There is no measured board-reference launch count to use as a denominator.
- The dispatch regimes and starting values come from reading the supplied preservation prior as documented in `task/prior.md` and `prior/SOURCES.json`. Its structure is design evidence. `prior/b200-evidence.json` records an archived all-workload seed verdict [MEASURED, archived board submission 107453], with no clean-run result for this M0 or measured cost for any individual design choice.

## 3. Decision details

### M0 — Runnable architecture

#### D0.1 Direct tiled GEMM and destination entry

- **Action** — Establish the public destination-passing entry and implement direct Triton tensor-core GEMM for the wide-M regime, with one CTA per output tile, a CTA-local FP32 accumulator resident over K, and one final FP16 write to C. Stage FP16 operand tiles using the compiler-managed dot pipeline and use grouped M traversal with the Worked Example geometry.
- **Purpose** — Make the direct regime independently runnable and avoid a global intermediate when the output grid supplies the parallelism.
- **Trigger condition** — Initial build on the wide-M regime in the Worked Example. Run the real direct entry on a ragged and a full-M-tile card workload for the build self-check. The other regimes have their own M0 decisions.
- **Cost** — Operand staging and the accumulator consume CTA-local memory. The logical concurrent operand set per stage is `T_K*(T_M+T_N)` FP16 values and the resident accumulator is `T_M*T_N` FP32 values [ESTIMATE, tile geometry]. The epilogue consumes the accumulator and ends its live range. The compiler owns physical placement, access atoms, and stage overlap. Collect emitted resource usage as a report.
- **Depends on** — none.
- [VERIFY: ncu-direct] Verify launch count, CTA geometry and thread count from device launch records. Use a CUPTI activity trace in a GPU probe on the NCU-disabled card. [SYNC: none] [GATHER: none] [PHASE: none]. The design uses cooperative affine operand supply with no explicit producer role or prescribed consumer phasing.

#### D0.2 Split-K tile ownership and FP32 handoff

- **Action** — For the short-M matrix regime, assign equal disjoint K intervals to independent CTA tiles, use the B-left tensor-core orientation, and reduce the completed FP32 planes with a separate Triton launch in the same stream.
- **Purpose** — Increase the producer's CTA grid along K while keeping the FP16 rounding at the final C write.
- **Trigger condition** — Short-M matrix regime in the Worked Example. Before closing M0, run a GPU build self-check for the producer and the consumer, including the ragged row tile and separated contributions from each K interval.
- **Cost** — The extra launch and call-local scratch cost `4*S*M*N` bytes of FP32 storage, with one logical scratch write and read per element [ESTIMATE, ABI geometry]. The producer owns one `P[s,:,:]` plane per split in contiguous `[S,M,N]` layout. Both operands are staged as FP16. The producer keeps each tile's FP32 sum local through its interval and writes P in logical C orientation. The merge reads the planes from global memory, keeps their sum in FP32 and casts only at the destination. Same-stream launch order supplies the handoff.
- **Depends on** — ⇐ D0.1.
- [VERIFY: ncu-direct] Check producer and merge launch order and geometry in the GPU trace. [VERIFY: correctness] Check the scratch ABI in a GPU probe. [SYNC: none] [GATHER: none] [PHASE: none]. Inter-kernel ordering is supplied by the stream and there is no explicit cross-role supply protocol.

#### D0.3 Single-row direct reduction

- **Action** — For the singleton-M regime, use one Triton GEMV launch with CTA ownership of disjoint N groups, FP32 K accumulation and reduction, and a direct FP16 write to C.
- **Purpose** — Avoid padded matrix rows and split-plane materialization for a single active row.
- **Trigger condition** — Singleton M in the Worked Example. Run the real singleton call and synchronize for the build self-check.
- **Cost** — The CTA streams the affine A and B segments and holds FP32 lane accumulators through the K sweep. The final CTA-local reduction consumes the per-lane sums and releases their live range. The path uses SIMT arithmetic and rereads A across CTAs [ESTIMATE, work decomposition].
- **Depends on** — ⇐ D0.1.
- [VERIFY: ncu-direct] Check the single GEMV launch and its geometry in the GPU trace. [SYNC: none] [GATHER: none] [PHASE: none].

#### M0 intermediate consumption-path ledger

| Value | Owner and lifetime | Consumer and path |
|---|---|---|
| Direct GEMM accumulator | One output CTA through its full K sweep | Same CTA epilogue to C |
| Split-K FP32 tile and materialized P | One producer CTA per tile and split. P lives until the merge completes. | Separate merge CTA reads global P and writes C |
| GEMV FP32 lane partials | One CTA from the K sweep through final reduction | Same CTA reduction and epilogue to C |

Each GEMM CTA owns its compiler-managed FP16 A and B staging through the consuming dot tile. Producer writes and dot reads are compiler lowered [ESTIMATE, prior source structure]. No intermediate result feeds another MMA and the design declares no explicit shared exchange buffer. Reference access atoms, physical accumulator placement and instruction issue order are unobserved. Stage settings are starts. Record the compiled usage and any spills without pinning the allocation.

#### M0 Gate (`M0-gate`)

- [ ] **Entry prerequisite.** Obtain a passing whole-machine GPU smoke certificate on the delivery tree. Call and synchronize the real destination entry at the card shapes so all dispatch paths and their tail specializations lower and complete. Record the job before submitting the separate gate row. Smoke establishes launch completion.
- [ ] **Correctness.** [VERIFY: correctness] The card judge in §5 passes every workload. Submit `M0-gate` separately from the implementation decisions.
- [ ] **Architecture conformance.** [VERIFY: ncu-direct] [ESTIMATE, prior design and tile geometry] Collect a warmed, single-call device activity trace of the real entry per regime. Direct GEMM and GEMV each launch one kernel with the Worked Example grid. Split-K launches its producer followed by its merge, at the specified grids. Check CTA thread counts against the design. Use CUPTI launch activity as the substitute for NCU and count only kernels inside the entry call. Extra or missing launches and grid mismatches falsify the topology.
- [ ] **Mechanism-verification line.** [VERIFY: correctness] [ESTIMATE, split-K contract] On a real split-K workload, run the production producer and merge in a GPU probe. Construct exactly representable products with distinct nonzero contributions from each K interval at a checked output coordinate and no other contributions at that coordinate. Read back the actual FP32 scratch at that coordinate and assert that each plane has its own predicted contribution and that C contains their sum rounded to the destination type. Compare the traced split producer with the unsplit CTA count for the same tile geometry. It must be **S×** as large, with one separate merge launch, as specified in the Worked Example. The archived reference has timing only, so the mechanical comparison is against the candidate's unsplit geometry and the known-input partial sums. Use the recorded GPU probe verdict to close this line. A passing latency reading cannot close a failed topology or mechanism check.

**Gate rulings**

- **PASS** — Record one line per satisfied predicate with its measured job or probe.
- **DEFERRED** — A performance line may move only with measured reference attainment in the same resource envelope, measured local nonresponse with a mechanism explanation, and a named receiving milestone and falsification test. M0 is the only phase here. Its correctness and structure must close in M0.
- **INFEASIBLE** — Give the metric-by-metric comparison and reachability counter-proof in §6. The last structural gate must close each outstanding deferred line or rule INFEASIBLE.
- **N/A** — Remove a gate line only when runtime evidence establishes that it is structurally inapplicable. A missing tool reading or a failed probe cannot be recorded as a pass.

## 4. Known dead ends

| Decision | Evidence | Ruling |
|---|---|---|
| — | Iteration 0 exhausted before a decision or a student measurement | No measured student optimization dead ends |

## 5. Global correctness / performance gate

- The SOL judge checks every output's shape and dtype and requires at least **0.99** of elements per output and round to satisfy `abs(C-ref) <= 0.01 + 0.01*abs(ref)` [ESTIMATE, exact configured defaults from `eval/leaderboard.py` and no card overrides]. NaN and infinity fail. An all-zero result fails against a nonzero reference. Run the card's integrity checks as part of the normal gate.
- M0 requires the smoke, correctness, launch, and mechanism evidence in §3. Log device time and its ratio to the archived reference over the full workload group. The M0 gate has no absolute timing bound. The outer loop uses the same-window target in §0.

## 6. Rules

- Freeze the destination signature and M0 resource topology once committed. Stage depths are starting values, and any later change requires a planned decision. Deliver in any dependency-respecting grouping. Within the build phase each decision compiles and gets a relevant GPU self-check. Build commits are NEUTRAL. Submit the closing gate in its own row. After green each delivery gets one whole-machine reading, with gate-only notes allowed to reuse the reading of the same tree.
- Preserve the best measured time outside noise and revert clear regressions. A bundle lists the decision IDs joined by `+` and the shared budgets. Measure and rule on the bundle as a unit. Record a reverted bundle under its composite ID and unbundle before an individual retry. An unchanged retry requires a changed precondition.
- Obtain a whole-machine smoke certificate before the closing gate. Mount high-risk runtime mechanisms one at a time and smoke each mount. If the same multi-decision bundle fails whole-machine twice in a row, unbundle it and temporarily downgrade the risky mechanism as needed. Use the driver's `[PLACEHOLDER: <decision ID> → <real form>]` and `[RESTORED: <decision ID>]` records. Clear any placeholder before gate acceptance.
- Label timings and observations [MEASURED] with their source. Label expected values and unverified design parameters [ESTIMATE]. The tolerance and shape numbers derive from the static card.
- Follow the student prompt's read boundary. Use the current workspace, the supplied prior and its manifest, the operator's card and read-only harness, the local DSL sources and hardware KB. Read the supplied unknown-license prior as a design reference. Author the implementation independently. Copying restricted code, reading the oracle or equivalent upstream implementations, or inspecting other branches voids the iteration. Keep the harness and timer intact. The board forbids off-path streams and evaluation background threads, and requires real destination outputs.
- Declare INFEASIBLE only with a measured metric-by-metric comparison and a reachability counter-proof. The stop channel is a meta diagnosis with `cause_class: INFEASIBLE`, `reachability: BLOCKED`, and `floor_opt > target × 1.20` [ESTIMATE, policy margin]. Equal-envelope reference attainment rules out that counter-proof for the corresponding line.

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

| Card scope | Values from `eval/leaderboard/problem.json` [ESTIMATE, static inputs for geometry] |
|---|---|
| Fixed axes | `N=4096`, `K=14336` |
| `M`, in board order `wl0..wl42` | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136, 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16, 8, 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 |

| Decision | M interval in scope | Tile or reduction extents | K splits | Initial stages | Warps per CTA | M dispatch group |
|---|---|---|---|---|---|---|
| D0.1 | `M > 256` | `T_M=128, T_N=128, T_K=64` | 1 | 4 | 4 | 8 |
| D0.2 producer | `1 < M <= 16` | `16, 64, 128` | 2 | 3 | 4 | 1 |
| D0.2 producer | `16 < M <= 32` | `32, 64, 128` | 2 | 3 | 4 | 1 |
| D0.2 producer | `32 < M <= 64` | `64, 64, 128` | 2 | 3 | 4 | 1 |
| D0.2 producer | `64 < M <= 128` | `128, 64, 64` | 2 | 4 | 4 | 1 |
| D0.2 producer | `128 < M <= 256` | `256, 64, 64` | 2 | 3 | 4 | 1 |
| D0.2 merge | All split-K calls | 256 destination elements per CTA | — | 1 | 4 | — |
| D0.3 | `M = 1` | `T_N=2, T_K=2048` | 1 | 1 | 4 | — |

- [ESTIMATE, starting parameters from the prior's static configuration] The table describes the launch architecture. All CTA sizes are **128 threads**. Lanes beyond valid M must contribute zero and must not write C or scratch. The listed K chunks divide their assigned extent and N tiles divide N.
- [ESTIMATE, derived from launch geometry] Direct grid x is `ceil(M/T_M)*ceil(N/T_N)`. The split producer uses that x dimension and `grid.y=S=2`; each split spans **7168** K coordinates. The merge grid x is `ceil(M*N/256)`. GEMV grid x is `ceil(N/T_N)`. Other grid dimensions are unity. Examples are direct `wl39` with **544** CTAs, split `wl38` with producer grid **(64, 2, 1)** and merge x **1120**, and GEMV `wl34` with **2048** CTAs.
- [ESTIMATE, work-volume arithmetic from the static card] With the dense GEMM convention, the workload geometric mean is **1.06777×10^10 FLOPs**. The arithmetic floor is this work divided by dense FP16 peak throughput. No run-specific peak or measured serial-work floor is available.
