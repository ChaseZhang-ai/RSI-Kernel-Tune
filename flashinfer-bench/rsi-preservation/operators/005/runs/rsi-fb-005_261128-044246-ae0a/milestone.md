# Dense FP16 GEMM milestone

## 0. Problem statement and target

- Compute destination-passing $C = AB^T$ for the frozen SOL-ExecBench FlashInfer workload group. See Worked Example for the workload axes. [Card](eval/leaderboard/problem.json)
- The run's architecture timing anchor is the configured SOL-ExecBench board $T_b$, **0.014949060133160351 ms** [MEASURED, B200 board, workload geometric mean]. The card's eager PyTorch definition supplies the numerical reference. [Architecture baseline](arch_baseline.json) · [Run configuration](loop.toml)
- The device stop threshold is the geometric mean of the board $T_{\mathrm{SOL}}$ values, rounded as in the driver ledger, **0.0014135234 ms** [MEASURED, B200 board and driver policy]. Official campaign ranking uses the suite's SOL score on full B200 results. The public leader is submission **104632**, **0.915728 SOL** [MEASURED, official B200]. [Card board rows](eval/leaderboard/problem.json) · [Driver ledger](student/governor_ledger.jsonl) · [Public B200 baseline](prior/baseline-b200.json)

target_ms: 0.0014135234
target_window: device

### Hardware envelope

- Build for B200 SM100a. Use GB300 SM103 for local compilation, synchronized smoke, correctness and diagnosis. Derive the device architecture at runtime. Model each operation and precision at or below the verified B200 capacity, normalized to 1.0 [ESTIMATE, budget convention]. This operator uses dense FP16 inputs with FP32 accumulation and FP16 output. [Seed source](kernel.py) · [Hardware policy](prior/HARDWARE.md)
- B200 ceilings [ESTIMATE, hardware-spec bounds] are 48 KiB default shared memory per CTA, 227 KiB per opt-in CTA and 228 KiB per SM, 65,536 registers per SM and 255 per thread, 1,024 threads per CTA, 2,048 threads, 64 warps and 32 CTAs per SM, at most 8 CTAs per portable cluster, and 512 tensor-memory columns per SM at the target allocation granularity. Check the strictest limit using compiled resources, padding, buffers and concurrent CTAs. Budget 180,000,000,000 HBM bytes for the entire job, including native allocations and runtime headroom. [Hardware policy](prior/HARDWARE.md)
- Cap persistent grids and per-SM resources at the queried SM count clamped by a positive `FK_TARGET_SMS` override (148 locally [ESTIMATE, B200 scheduling ceiling]). With no override, use the queried count on the grader. Apply the same cap policy to both sides of the dispatch comparison. [Hardware policy](prior/HARDWARE.md)

## 1. Problem contract (Math Spec)

- `run(A, B, C)` writes the supplied destination on the caller's device and stream. $A$ is $M \times K$, $B$ is $N \times K$ in output-channel-by-reduction layout, and $C$ is $M \times N$. All three tensors are FP16 as specified by the card. Valid strided views use their supplied strides.
- For every valid row $i$ and column $j$, $C_{ij}=\sum_k A_{ik} B_{jk}$, rounded to FP16. Check against the card's eager `torch.matmul(A, B.T)` reference using the card's existing tolerance and integrity checks. [Problem contract](eval/leaderboard/problem.json) · [Judge](eval/leaderboard.py)

## 2. Decision DAG + phase order

| Phase | Goal | Decision order | Closing gate |
| --- | --- | --- | --- |
| M0 | Establish a runnable, seed-backed dispatch and isolate the suspected partial-row coverage failure. | D0.1 (root) | M0-gate |

## 3. Decision details

### M0 — Seed-backed dispatch and workload coverage

#### D0.1 — Bypass cluster exchange in the affected partial-row regime

- **Action** — On the full-pass seed, dispatch affected partial-row inputs to the existing masked, non-cluster Triton GEMM.
- **Purpose** — Isolate whether removing the tail-dependent cluster exchange avoids the reported B200 runtime failure while preserving destination-passing results and full workload coverage.
- **Trigger condition** — Apply the candidate route to an otherwise native-eligible input in the affected clustered dispatch regime when the row count leaves a partial native row tile. The Worked Example identifies the regime, its neighboring tests and the out-of-regime control. Submission **107831** scored **0.630355 SOL**, timed **16/17**, and returned `RUNTIME_ERROR` for `00dcf020-d394-49fe-bec8-6071a4043eec` [MEASURED, official B200]. Full-pass seed **106581** scored **0.669531 SOL** with **17/17** timed [MEASURED, official B200]. The candidate tests partial-tile exchange as a hypothesis [ESTIMATE]. The grader supplied an empty error detail, and the seed passed with the same native route. [Campaign results](prior/B200_CAMPAIGN.json)
- **Cost** — The masked route assigns the entire reduction of a tile to a CTA, avoiding clustered FP32 exchange and reducing split-K parallelism on the affected workloads. Fewer independent CTAs and masked lanes can raise latency [ESTIMATE]. Compile for SM100a and read the actual launch and resource metadata against the envelope in §0. Use a local same-input seed/candidate comparison for launch and correctness diagnostics. A confirmed affected workload failure on the masked path falsifies this bypass as a sufficient repair. Judge the latency tradeoff from official B200 results.
- **Depends on** — None. The existing `kernel.py` is the starting seed and matches the submitted source digest in the campaign record.

| Contract | Decision |
| --- | --- |
| ABI and precision | One GEMM launch per nonempty call, with FP16 operands, FP32 accumulation, and final FP16 destination write. No inter-kernel workspace or intermediate ABI. |
| Affected route | Each independent CTA owns one output tile for the entire reduction. Affine operand addressing uses supplied strides. Invalid activation rows are zero-filled for the dot and masked from the destination write. No split-K partials or cluster exchange buffers on this route. |
| Live state and issue order | Reuse the masked GEMM's per-CTA tiled operand feed and live FP32 accumulator through the reduction, with the output written after accumulation. Any compiler-generated operand staging is CTA-local. Retain the existing tile and launch starting values in Worked Example. |
| Seed routes outside the trigger | Retain the existing noncontiguous or misaligned route, direct row path, other native clustered regimes, and regular and persistent TMA regimes. Change only route selection in the affected regime for the paired test. |
| Intermediate consumption path | None. The reduction feeds the destination conversion. |

[SYNC: none] [GATHER: none] [PHASE: none] for the dispatched masked path. Its source has no explicit cross-role supply, data-dependent addressing or phased consumer groups. The seed routes outside this decision retain their existing synchronization.

[VERIFY: correctness] The existing judge verifies the destination contract. A GPU dispatch probe verifies the route independently of its numerical result.

#### M0-gate — Mandatory Gate

- [ ] Whole-machine smoke certificate. Obtain a passing B300 smoke probe on this delivery before submitting the gate row. Every selected specialization must compile and complete a synchronized launch on its real card inputs. Include the Worked Example controls in the focused probe.
- [ ] Architecture conformance. Obtain a successful SM100a target compilation for the affected specialization and retained seed paths, and inspect resource metadata where available against §0. Confirm the affected specialization uses the dense FP16 dot path with FP32 accumulation.
- [ ] Mechanism-verification line. Obtain a GPU probe PASS that identifies the actual completed launches and their cluster geometry through the public entry point for both seed and candidate. The affected aligned partial cases must switch from the seed's clustered native call to the masked GEMM with one CTA per cluster [ESTIMATE, seed launch configuration and CTA ownership contract]. Full-row and out-of-regime controls must retain their seed route. The GPU launch probe supplies the mechanism reading because the configured reference has no NCU signature. A timing or numerical pass alone leaves this line open. [Seed dispatch](kernel.py) · [Run configuration](loop.toml)
- [ ] Correctness [VERIFY: correctness]. Pass the existing full-group card judge and compare the focused GPU probe outputs against the same numerical contract for affected cases and controls.

#### Gate rulings

| State | Required record |
| --- | --- |
| PASS | A single line with the observed value and `[MEASURED, job …]` evidence. |
| N/A | Remove a structurally inapplicable line only if that fact surfaces at runtime. |
| DEFERRED | Requires measured reachability in an equivalent reference resource envelope, measured local non-response with a mechanism explanation, and a named planned receiving gate with a falsifiable mechanism. M0 is the only phase here, so every applicable line needs a final ruling here. |
| INFEASIBLE | Record the metric-by-metric reference comparison and refer it to the meta diagnosis under §6. |

## 4. Known dead ends

| Scope | Evidence |
| --- | --- |
| Current student lineage | Iteration zero ended before evaluation because the milestone was absent. There are no measured dead-end rows in this run. |
| Prior official trials | Cap-only or launch-configuration refactors in **107674** and **107831** each timed **16/17** [MEASURED, official B200]. The cap acts on persistent TMA, while both reported cases are eligible for the native clustered path under aligned contiguous inputs. Use those trials as evidence for a distinct dispatch test. [Campaign results](prior/B200_CAMPAIGN.json) |

## 5. Global correctness / performance gate

- The card judge owns numerical acceptance for every workload, including finite-value and other integrity checks. The configured SOL defaults are `max_atol = max_rtol = 0.01` and `required_matched_ratio = 0.99` [ESTIMATE, configured card acceptance bounds]. Preserve any per-workload overrides. [Judge](eval/leaderboard.py) · [Workloads](eval/leaderboard/problem.json)
- Keep `M0-gate` as its own smoke-backed correctness and mechanism row. Record the card's device-window geometric mean against the §0 B200 board anchor as context. The driver's §0 target governs the run stop.
- Submit the locally correct isolated candidate for official B200 confirmation. Require correct timed results for **17/17** workloads [MEASURED, expected group size from official seed 106581 and card], including the reported failure UUID. Rank the full result against seed **106581** and leader **104632** by official SOL. Retain the seed as the campaign best until an official full result improves it. Record the exact submission ID, coverage and per-workload failure or timing for the affected cohort. [Campaign results](prior/B200_CAMPAIGN.json) · [Card](eval/leaderboard/problem.json)

## 6. Rules

- **Delivery and ledger** — Choose commit granularity inside a phase and give its closing gate a separate row. Use NEUTRAL checkpoints with build probes before first correctness PASS. Record measured deliveries once after green and attach the measurement source. Preserve the watermark for regressions beyond measurement noise. For a multi-decision delivery, join IDs with `+` and record shared resources and knobs. Attribute a bundle's verdict and dead-end to the whole bundle. Unbundle for a retry unless its precondition changed.
- **Build failures** — Smoke each high-risk mechanism when mounted. If the same multi-decision bundle FAILs whole-machine twice in a row, unbundle it and use a conservative form temporarily where needed. Record a temporary form as `[PLACEHOLDER: <decision id> → <real form>]`, restore its decisions individually after green with `[RESTORED: <decision id>]`, and clear all placeholders before gate closure. Freeze the signature at its first commit and the resource topology at M0 closure.
- **Evidence** — Mark readings with `[MEASURED, job …]` and projections with `[ESTIMATE]` and their basis. Use B300 for local diagnostics and official full B200 results for campaign ranking. Use the SOL board and run configuration for timing anchors.
- **Source boundary** — Allowed paths are the existing `kernel.py`, supplied `prior/` under its source licenses, the card under `eval/` and `gpu_entry.sh`, the milestone and `hw_kb/`. Paths in `loop.toml` under `ref_source_paths` are forbidden source material. Public material can inform mechanism descriptions. Reject copied online code in the milestone, KB or probes and reject kernel bodies in the milestone. Preserve the licensed seed's notices, and preserve the frozen card and harness files. [Seed license header](kernel.py) · [Run configuration](loop.toml)
- **INFEASIBLE** — Require a metric-by-metric comparison against the configured reference and a defensible reachability counter-proof. The driver can stop on the meta diagnosis `cause_class: INFEASIBLE` only when reachability is BLOCKED and the optimistic floor exceeds the target by the configured factor of 1.20 [ESTIMATE, driver policy threshold].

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

| Scope | Values and provenance |
| --- | --- |
| Official group | $N=256$, $K=7168$. In card order, $M$ is 1, 32, 80, 901, 16, 15, 14, 4, 14104, 11948, 63, 58, 57, 56, 55, 54, 53 [MEASURED, workload axes paired with B200 board readings]. [Card](eval/leaderboard/problem.json) |
| Targeted predicate | Otherwise native-eligible means all of A, B and C are contiguous with 32-byte-aligned pointers. In the seed regime $32 < M \leq 64$ with native $T_M=32$, use the masked route when $M \bmod T_M \ne 0$ [ESTIMATE, candidate predicate derived from seed dispatch]. It affects the seven official rows with $M$ in {53, 54, 55, 56, 57, 58, 63}. The reported $M=55$ case has 23 valid rows in its second native tile [ESTIMATE, seed tiling arithmetic]. [Seed source](kernel.py) · [Card](eval/leaderboard/problem.json) |
| Focused GPU cases | Use the recorded $M=55$ workload and the neighboring official $M=54$ and $M=56$ workloads. Add $M=33$ as a synthetic first-tail check, $M=32$ and $M=64$ as full-tile controls, and $M=65$ as a synthetic adjacent-regime control [ESTIMATE, boundary test selection]. Compare an already masked strided or misaligned layout with an aligned contiguous layout for the same affected shape [ESTIMATE, seed dispatch controls]. |
| Separate failure control | Submission **107674** scored **0.629660 SOL**, timed **16/17**, and returned `RUNTIME_ERROR` on `3c3312fb-b5c2-41f0-b455-9d03ef097fdc` at $M=14$ [MEASURED, official B200 and card]. This control uses a different native branch when aligned and contiguous. Check its seed dispatch and correctness, and track its official outcome. [Campaign results](prior/B200_CAMPAIGN.json) · [Card](eval/leaderboard/problem.json) |
| Starting launch and cost | The masked route uses a $32 \times 32 \times 64$ output/reduction tile with 4 warps and a 3-stage starting value [ESTIMATE, prescribed seed parameters]. It launches 16 single-CTA programs at $M=55$, versus 32 clusters of 7 CTAs on the seed route [ESTIMATE, seed grid arithmetic]. This is at most 16 active SMs out of the B200's 148 for that masked launch [ESTIMATE, at most one SM per CTA]. Record compiled shared memory, registers, and tensor-memory use where exposed. Official B200 results must resolve the coverage and parallelism tradeoff. [Seed source](kernel.py) · [Hardware policy](prior/HARDWARE.md) |

