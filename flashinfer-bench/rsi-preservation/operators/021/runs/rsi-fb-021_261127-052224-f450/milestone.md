# rsi-fb-021 milestone

## 0. Problem statement and target

- **Operator** — Apply a shared weight vector to the RMS-normalized rows of a BF16 input and write the BF16 result into the caller's output buffer. The frozen card and workload table are in [Worked Example](#worked-example).
- **Timing reference** — SOL-ExecBench board scoring baseline `T_b`, as declared by `loop.toml` and recorded in `arch_baseline.json`. [MEASURED] The B200 workload-group device geometric mean is 0.007630718620647171 ms. The archive identifies the board baseline and workload group and has an empty job field. The supplied starter describes the initial architecture. The eager definition in `eval/leaderboard/problem.json` is the correctness golden. The frozen `eval/bench.py` and `eval/leaderboard.py` implement the board-mode evaluation.
- **Target** — The configured speedup over the board reference is approximately 6.907× [ESTIMATE, archived reference divided by the configured threshold]. The exact loop threshold comes from the policy row in `student/governor_ledger.jsonl`. The device reading is a cold-L2 CUPTI kernel span for one call, aggregated over the frozen group, with output allocation outside the student call per `window.toml`.
- **Hardware** — Grade on B200 (SM100/SM100a, 148 SMs) and use GB300 (SM103, 152 SMs) for development, per `prior/HARDWARE.md`. The locked local clocks are 1500 MHz graphics and 3996 MHz memory [MEASURED, development profile]. The repository hardware specification lists B200 peak HBM bandwidth of 8 TB/s and dense FP8/FP4 throughput of 5/10 PFLOPS. This workload uses a SIMT reduction and elementwise arithmetic.

target_ms: 0.0011047816
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Storage | Layout |
| --- | --- | --- | --- |
| `hidden_states` | `[B, H]` | BF16 | Contiguous, row-major |
| `weight` | `[H]` | BF16 | Contiguous, shared across rows |
| `output` | `[B, H]` | BF16 | Contiguous, row-major, caller-owned |

- **Interface** — `run(hidden_states, weight, output)` writes `output` in place.
- **Definition** — For each row, the mean square is the sum of squared input elements divided by `H`. Add the card epsilon to the mean square before taking its reciprocal square root to obtain the row scale. The result at each position is the input element times its row scale times the corresponding column weight. Compute the reduction and scaling in FP32 and round the result to BF16 at the output.
- **Boundary** — Empty input is a no-op per the supplied starter. Each valid row depends on its own values and the shared weights.

## 2. Decision DAG + phase order

| Phase | Order | Goal |
| --- | --- | --- |
| M0 | `D0.1` → `M0-gate` | Establish the supplied fused row-local architecture and qualify it through the frozen entry point. |

- `D0.1` is the root. The closing gate follows delivery and the passing smoke probe.

## 3. Decision details

### M0 — Fused row-local normalization

#### D0.1 — Direct launch with warp-local row ownership

- **Action** — Use one fused Triton launch for each nonempty call, assigning complete rows to each CTA and reducing each row within its owning warp [ESTIMATE, topology read from the supplied starter].
- **Purpose** — Carry the row scale and inputs directly into the weighted output and avoid a global intermediate or a second launch.
- **Trigger condition** — The first M0 delivery, using the supplied starting tree. Use the launch regimes in Worked Example for nonempty inputs, with row guards when the final tile is partial.
- **Cost** — Input fragments stay live across square accumulation and normalization. Weight values loaded per CTA can be live across the reduction. The row statistic and FP32 arithmetic temporaries add register pressure. The reduction phase holds input fragments, weight fragments if already loaded, and square/reduction temporaries. The epilogue holds input fragments, inverse RMS and weight fragments. Retire square/reduction temporaries before the epilogue and end the FP32 result lifetime at BF16 conversion. The compiler determines register allocation.
- **Depends on** — None (foundation root).

- **Verification** — [VERIFY: correctness] The frozen evaluator checks the DPS contract and values. Use the M0 probe to certify launch geometry and the fused footprint.
- **Topology contract** — CTAs own disjoint consecutive row tiles. Lanes within a warp split each row across contiguous column groups and can own several independent rows. The weight vector broadcasts along the row axis. Shared exchange inventory and inter-kernel workspace are empty [ESTIMATE, warp-local reduction and direct output]; the MMA intermediate consumption-path ledger is empty. Reduction completes before weighted output within each row. [SYNC: none] [GATHER: none] [PHASE: none].
- **Build self-check** — Compile the actual entry point and use the launch probe below on the delivered tree. The starting code is already present in `kernel.py`. Record the decision with verified evidence if it conforms.

#### M0-gate

- [ ] **Entry prerequisite** — Record `PROBE PASS` from a whole-machine smoke job on the delivered tree. Exercise every real launch regime, including the guarded tail, through `run`; each kernel must lower and complete its launch. Synchronize to surface runtime errors. Values are checked separately by the frozen evaluator.
- [ ] **Architecture conformance** — A launch-footprint probe covering those regimes confirms the actual grid and block size match the tile and warp formulas in Worked Example, with no shared exchange allocation. [ESTIMATE] These predicates follow from CTA row ownership and the starter's distributed layout. Use observed launch geometry and compiled shared-memory metadata as the probe evidence.
- [ ] **Mechanism-verification line** — Capture GPU kernel activity for each isolated nonempty call with the CUPTI-based path or the card's PyTorch profiler fallback, after warmup and with inputs and output already allocated. The measured kernel activity count must equal the fused-launch count in Worked Example. [ESTIMATE] The count follows from the starter's single direct dispatch and distinguishes fused delivery from a separate reduction or output pass. The archived board baseline has timing only and the run has NCU disabled.
- [ ] **Correctness** — [VERIFY: correctness] Submit `M0-gate` as its own row and require the frozen full-group evaluator to PASS. Report the device reading for diagnosis. The closing criteria are smoke, correctness, architecture conformance and mechanism verification.

### Gate four-state ruling

- **PASS** — Record one line per met criterion with `[MEASURED, job N]` evidence.
- **N/A** — Remove a line only if structural inapplicability is discovered at runtime.
- **DEFERRED** — Require measured reference reachability in the same resource envelope, measured lack of local response with a mechanism explanation, and a named later gate with a planned lever that can falsify that explanation. Rigid lines stay at their own gate. Reissue all three conditions for any further handoff. This graph has no receiving gate.
- **INFEASIBLE** — Give a metric-by-metric reference comparison and an evidence-backed reachability bound under §6. The final gate must close every deferred line or refer its infeasibility to meta.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
| --- | --- | --- | --- |

The trajectory is empty.

## 5. Global correctness / performance gate

- **Correctness** — Require board PASS for every workload. The frozen evaluator's defaults are absolute and relative tolerance `1e-2` and required matched ratio `0.99`, applied to the elementwise bound `|error| ≤ atol + rtol × |golden|` with the evaluator's sanity checks. Sources are `eval/leaderboard.py` and the frozen workload card.
- **Health criteria** — If a launch fails, inspect the regime and the row guard. For numeric failures, inspect row reduction ownership, epsilon placement, weight indexing and precision. If the fused footprint differs, attribute extra launches or shared allocation before closing M0.
- **Run target** — Compare the full-group geometric mean in the device window to §0 using the card's timer basis. The driver adjudicates the run target.

## 6. Rules

- **Delivery granularity** — Sub-decisions are build self-checks. Deliver the gate on its own. Record each post-green delivery's measured result and each build-phase delivery as NEUTRAL with its probe evidence. Keep independent regressions outside measurement noise off the accepted lineage. For a bundle, join decision IDs with `+` and record shared budgets or knobs and the bundle verdict. Attribute a reverted bundle to the composite ID and unbundle to isolate failures.
- **Build discipline** — Mount high-risk runtime mechanisms individually with smoke coverage after each mount. If the same multi-decision bundle FAILs whole-machine twice in a row, unbundle it before retrying. Any temporary form requires the failure trigger and the harness's placeholder/restoration ledger. Close the gate with the delivered topology and a clear ledger.
- **Freeze** — Freeze the interface and resource topology at M0 closure. Any later lever needs its own planned decision.
- **Evidence** — Use `[MEASURED, job N]` for job readings and `[ESTIMATE]` with a derivation for expectations. Cite the frozen card for contractual constants.
- **Anti-plagiarism** — Read the current checkout, frozen card and harness, this milestone, the hardware KB, and the supplied `prior/` directory. Copy prior code only when its license permits reuse. Sealed reference implementations and equivalent upstream sources or branches are out of scope. Observe harness access controls and source-integrity checks. Online material may inform mechanisms in original words, and online code is excluded from the milestone, KB and probes. Hardware-interface examples require KB GPU certification. The harness rejects violations.
- **Infeasibility** — Compare the failed metrics with the reference before escalating. A reference that meets the line with the same resources rules out infeasibility on that evidence. Meta owns the final stop ruling and requires a BLOCKED optimistic floor above `1.20 × target_ms` per policy.
- **Portability** — Compile portable source for the queried device. Use the local SM103 build and an SM100 cross-check, then qualify all workloads on B200 with its pinned stack. A stock Triton cross-check is compatibility evidence for that compiler. Only the official B200 run establishes the board score.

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

- **Frozen problem** — `021_rmsnorm_h128`, with `H = 128` and epsilon `1e-6` from `eval/leaderboard/problem.json`. The frozen batch sizes are below.

| Workload | B | Workload | B |
| --- | ---: | --- | ---: |
| wl0 | 192 | wl7 | 316 |
| wl1 | 24 | wl8 | 520128 |
| wl2 | 32 | wl9 | 65016 |
| wl3 | 4 | wl10 | 396256 |
| wl4 | 1088 | wl11 | 49532 |
| wl5 | 136 | wl12 | 2048 |
| wl6 | 2528 | wl13 | 256 |

- **Starter launch values** [ESTIMATE, source-derived from `prior/submission.py` and present in the starting `kernel.py`].

| Batch range | Rows per CTA `R` | Warps per CTA `W` | Contiguous columns per lane `V` |
| --- | ---: | ---: | ---: |
| `0 < B ≤ 512` | 4 | 2 | 16 |
| `512 < B ≤ 4096` | 8 | 4 | 16 |
| `4096 < B ≤ 131072` | 32 | 2 | 8 |
| `B > 131072` | 16 | 4 | 8 |

- **Probe predicates** [ESTIMATE, derived from the launch values and one warp-local reduction per row]. Expect one GPU kernel activity per nonempty call, a grid of `ceil(B / R) × 1 × 1`, a block of `(32 × W) × 1 × 1` threads and zero shared exchange bytes. Each row uses `H / V` lanes and the rest of the warp can serve other rows. Guard the final CTA's loads and stores when `B mod R ≠ 0`.
- **Smoke coverage** [ESTIMATE, calculated from the frozen card and starter values]. Use `wl3` (grid 1, block 64), `wl4` (grid 136, block 128), `wl9` (grid 2032, block 64, partial final tile) and `wl8` (grid 32508, block 128). The gate's correctness evaluation covers the entire table.
