# 021_rmsnorm_h128 milestone

## 0. Problem statement and target

- **Operator** — Forward RMS normalization with a weight shared across rows. The frozen card and workload group are in `eval/leaderboard/problem.json`. See Worked Example for the dimensions and launch parameters.
- **Timing reference** — [MEASURED, board archive `arch_baseline.json`] SOL-ExecBench scoring baseline `T_b` is 0.007630718620647171 ms, the B200 device-span geomean over the full group. `gpu_entry.sh all` runs `eval/bench.py` under the card's locked clocks. The card uses the definition's eager FP32 computation for correctness. The architecture timing archive contains no NCU signature and this run has NCU disabled.
- **Target rule** — The device-span geomean must meet the configured absolute target from `task/task.toml` and the governor ledger. Continue to report official SOL and full workload coverage separately.

target_ms: 0.0011047816
target_window: device

- **B200 envelope** — [ESTIMATE, hardware ceilings supplied for this run] SM100/SM100a, 148 SMs. Assume at most 48 KiB default shared memory per CTA, 227 KiB opt-in per CTA, 228 KiB per SM, 65,536 registers per SM and 255 per thread. Cap residency at 64 warps, 2,048 threads and 32 CTAs per SM, and block size at 1,024 threads. The portable cluster limit is 8 CTAs. TMEM totals 512 columns per SM. The HBM budget is 180,000,000,000 bytes including harness and native allocations, with runtime headroom. D0.1 uses independent CTAs and budgets no explicit shared exchange, TMEM or global scratch.
- **Development** — Use the SM103 build on local GB300s and verify the exported source targets SM100 with runtime architecture selection. For heuristics sized by SM count, clamp `FK_TARGET_SMS` to the queried count and use the queried count when the override is absent. D0.1's direct grid is sized by output rows.

## 1. Problem contract (Math Spec)

- **Interface** — `run(hidden_states, weight, output)` writes the caller-provided destination. For batch size $B$ and hidden size $H$, the card supplies row-major BF16 hidden states and output of shape $B \times H$, and a contiguous BF16 weight vector of length $H$.
- **Definition** — For each row, $s_b = \sqrt{\epsilon + \frac{1}{H}\sum_{j=0}^{H-1} x_{b,j}^2}$ and $y_{b,j} = \mathrm{BF16}((x_{b,j}/s_b)\,w_j)$. The golden reference computes in FP32 before the output conversion. The card fixes epsilon as stated in Worked Example.

## 2. Decision DAG + phase order

| Phase | Goal | Order |
| --- | --- | --- |
| M0 | Establish the runnable fused row-local architecture and record its first full-group result. | D0.1 → D0.2 → M0-gate |

## 3. Decision details

### M0 — Direct row-local foundation

#### D0.1 — Adopt the fused direct launch [VERIFY: ncu-direct]

- **Action** — Bring up the supplied Triton/Gluon starting tree as a single direct launch that owns complete rows, reduces each row in FP32 within a warp, and writes the weighted result directly to the destination.
- **Purpose** — Keep row values and the inverse RMS live across the normalization stages within the same kernel and avoid a second launch or a materialized statistics tensor.
- **Trigger condition** — The call has nonempty rows with affine addressing and an independent reduction per row. Verify the matching foundation in `kernel.py` and record D0.1 on successful bring-up even when the existing tree already satisfies the contract.
- **Cost** — Row fragments and the scalar reduction state occupy registers until the output conversion. Tile and warp choices trade lane utilization against the number of independent blocks. Use the launch policy in Worked Example and inspect available compiler resource metadata against the B200 envelope. An extra timed device activity or an over-budget compiled variant falsifies the intended foundation.
- **Depends on** — None. This is the root decision.

| Resource-topology item | Contract |
| --- | --- |
| Ownership and launch | [ESTIMATE, from the supplied starting-tree layout] One CTA owns a contiguous group of complete rows. The grid is the ceiling of batch size divided by rows per CTA. Each lane group stays inside a warp. Mask the final partial tile and use the full-row specialization when every tile is complete. |
| Computation and live state | Row input fragments survive the FP32 row reduction through weighting. The row statistic stays local. The BF16 conversion ends the FP32 output live range. No intermediate ABI or global scratch is required. |
| Intermediate consumption-path ledger | None. There are no MMA intermediates. Shared exchange buffer inventory is empty and no producer/consumer pipeline or role split is needed. |
| Orchestration | [SYNC: none] [GATHER: none] [PHASE: none]. Row and weight offsets are affine. Each row reduction stays within its assigned warp. |

#### D0.2 — Verify the segmented register budget [VERIFY: correctness]

- **Action** — Add the paired issue sequence and live-set budget below as an [ESTIMATE] candidate for completing the already delivered D0.1 resource contract, using the caps derived from measured peaks in Worked Example.
- **Purpose** — Bound the overlap of ordinary register lifetimes during the synchronous row computation and catch spills before closing the foundation.
- **Trigger condition** — D0.1 has a runnable tree. Submit a GPU probe verdict for that tree under D0.2 even if the implementation already conforms. For each full-tile and masked-tail specialization, verify the per-fragment dependency order and cap for each segment. Check the actual local launch cubin and cross-compile the matching SM100 specialization.
- **Cost** — Each cap bounds live non-accumulator ordinary GPR words per thread. Use the measured peak of all occupied ordinary GPR words at instructions belonging to that segment as a conservative check that also charges reduction partials. Check allocated registers separately against the B200 residency envelope and allocation granularity. If the probe exceeds a cap or finds spills, first shorten address, mask and unpack temporaries toward their uses, then check that each output conversion releases its FP32 source at its last use. If the probe still fails, report the offending specialization, segment and peak as falsification of the candidate.
- **Depends on** — ⇐ D0.1.

| Segment in per-fragment dependency order | Coexisting fragments and lifetime bound |
| --- | --- |
| Synchronous load and preparation | BF16 input and read-only weight fragments, their FP32 conversions, and row addressing and tail state. Loads supply their consumers directly and weight preparation can interleave with reduction or scaling. Apply the load cap. |
| Warp reduction and inverse RMS | Row input fragments needed for scaling, available weight fragments, FP32 sum-of-squares partials and shuffle temporaries, and inverse RMS as rows finish. Reduction partials end with the row statistic. Apply the reduction cap. |
| Scaling | Remaining row inputs, weights, inverse RMS, and FP32 weighted output fragments, with addressing and mask state. Retire each input and row scalar at its last scaling use. Apply the scaling cap. |
| BF16 pack and store | FP32 fragments awaiting conversion, packed BF16 fragments awaiting their direct stores, and output addressing and tail state. The pack ends the FP32 output lifetime for the converted elements. Apply the pack/store cap. |

Charge carry-over from interleaved fragments to the segment issuing the instruction, including reduction state or output fragments from other rows of the same CTA. The order is a data dependency for each fragment.

#### M0-gate

- [ ] **Whole-machine smoke certificate** — Before submitting the gate row, use a GPU probe that calls the actual destination-passing entry and synchronizes at every real workload shape. Record the passing probe job (`PROBE PASS max_diff=n/a`).
- [ ] **Correctness** [VERIFY: correctness] — Obtain PASS from `gpu_entry.sh all` for every official workload under the unchanged card check in §5.
- [ ] **Resource conformance** [VERIFY: correctness] — Record a passing D0.2 probe job that checks the segment caps and the B200 allocation envelope for the delivered tree. Require a spill-free local launch per compiler metadata and spill-free cubins for both targets per disassembly. Record the segment readings as probe evidence.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Use a direct CUDA activity trace as the substitute observable on this NCU-disabled card. [ESTIMATE] Per warmed, nonempty call expect `kernel_count = 1` and zero device memcpy and memset activities. Each row depends only on its own input and the read-only weight, so one fused grid can write the destination without an extra device operation. Capture actual device events with the card's CUDA profiler helper in `eval/leaderboard.py`, with memory activities included, around one call at a time. Allocate and warm up outside the trace. Record the device activity names, counts and job ID at each official shape. Extra activities or a missing trace keep this line open.
- [ ] **Timing record** — Record the full-group device-span geomean and its ratio to the archived B200 reference. M0 has no absolute latency cutoff. Compare B300 timings directionally and reserve official SOL conclusions for B200.

**Gate rulings**

| State | Rule |
| --- | --- |
| PASS | Record the observed value or verdict with `[MEASURED, job N]` on one line. |
| N/A | Remove a line only if its structural inapplicability is discovered at runtime. |
| DEFERRED | Require measured reference reachability within the same resource envelope, measured local nonresponse, and a named later gate with a falsifiable receiving mechanism. Correctness and structural completion remain mandatory here. |
| INFEASIBLE | Record the metric-by-metric reference comparison and reachability counter-proof under §6. |

If the timing target lands while the mechanism line is open, inspect the per-call activity trace and attribute the timing before closing the gate. For advisory diagnosis, use the per-workload timings and available compiled resource metadata.

## 4. Known dead ends

- No measured kernel dead ends. The iteration-zero exit concerned the missing milestone before evaluation.

## 5. Global correctness / performance gate

- **Correctness** — Use the frozen SOL-ExecBench check for all workloads and all rounds. [ESTIMATE, acceptance values fixed by `eval/leaderboard.py`] The card requires a matched ratio of at least 0.99 under `abs(error) ≤ 1e-2 + 1e-2 × abs(reference)` and applies its finite-value sanity checks. Inputs, output destination and timing boundary are fixed by the card and `window.toml`.
- **Performance** — Compare like-for-like device windows using the full-group geomean against §0. Retain per-workload results and the timer basis. Compare the archived prior and public leader by official B200 SOL, and use the local locked-clock runner for correctness and directional timing.

## 6. Rules

- **Delivery and evidence** — Deliver decisions at any granularity consistent with the DAG and file the gate as a separate `M0-gate` row. Use build probes before green and measure each evaluated delivery once. Mark build checkpoints NEUTRAL where the driver skips evaluation. Reuse the reading for the same tree where the driver allows it. A clear measured regression outside a declared companion group is reverted. For a bundled delivery, record shared knobs and budget under the composite ID. If that bundle fails twice, unbundle before retrying.
- **Freeze** — After M0 passes, freeze the destination-passing signature and resource topology. For future candidate evaluations, use compiled resource metadata where available and check the strictest B200 limit across all concurrently resident CTAs, including register allocation granularity.
- **High-risk mechanisms** — If a delivery mounts high-risk runtime mechanisms, add them one at a time and repeat the whole-machine smoke after each.
- **Provenance** — `kernel.py`, the explicitly provided `prior/` files, the public card and harness, and `hw_kb/triton/sm100/` are readable. Respect the run's `ref_source_paths` and `ref_source_urls` exclusions for sealed or teacher-only reference material. Consult public documentation for mechanisms in your own words. Reject copied online code or reference bodies in the milestone, KB and probes. Only copy from a prior when its license permits it. `prior/SOURCES.json` records the starting prior's license as unknown, and `kernel.py` already matches that prior byte for byte.
- **Marking discipline** — Attach `[MEASURED, job N]` to GPU observations. Use `[ESTIMATE]` with an explicit source or derivation for projected values. Identify archived board and user-configured values by their source.
- **INFEASIBLE** — Compare each open metric against the reference within the same envelope before any stop request. [ESTIMATE, driver policy] Only a meta diagnosis with `cause_class: INFEASIBLE`, BLOCKED reachability and `floor_opt > target × 1.20` can stop the loop.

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

- **Card dimensions** — [ESTIMATE, fixed definition values in `eval/leaderboard/problem.json`] $H = 128$, $\epsilon = 10^{-6}$.

| Workload | Batch size [ESTIMATE, fixed card axis] | B200 `T_b` in ms [MEASURED, board archive in the card] |
| --- | ---: | ---: |
| wl0 | 192 | 0.003712 |
| wl1 | 24 | 0.003712 |
| wl2 | 32 | 0.003712 |
| wl3 | 4 | 0.003680 |
| wl4 | 1088 | 0.0041285 |
| wl5 | 136 | 0.0038395 |
| wl6 | 2528 | 0.0061275 |
| wl7 | 316 | 0.003648 |
| wl8 | 520128 | 0.0956965 |
| wl9 | 65016 | 0.024864 |
| wl10 | 396256 | 0.032736 |
| wl11 | 49532 | 0.024064 |
| wl12 | 2048 | 0.0049765 |
| wl13 | 256 | 0.003648 |

| D0.1 batch regime [ESTIMATE, starting tree] | Rows per CTA | Warps per CTA | Contiguous elements per lane |
| --- | ---: | ---: | ---: |
| Up to 512 | 4 | 2 | 16 |
| Over 512 through 4096 | 8 | 4 | 16 |
| Over 4096 through 131072 | 32 | 2 | 8 |
| Over 131072 | 16 | 4 | 8 |

- **Launch accounting** — [ESTIMATE, from the layout and B200 warp size] Each row uses $H$ divided by contiguous elements per lane, so the two widths give 8 or 16 lanes per row. Two or four warps use 64 or 128 threads per CTA. Explicit shared exchange, tensor memory and global scratch have a zero-byte application budget. Record compiler-managed shared memory and registers if present when validating residency.

- **D0.2 cap basis** — [MEASURED, job 1795758809, tree `6613e4c`] SASS liveness for the GB300 launch cubins and matched SM100 cross-compiles. Assign instructions to the segment that owns the operation using source locations and opcodes. Pack/store includes output address setup. The job launched all official shapes and exercised the other full-tile and tail specializations. [ESTIMATE, from the measured peaks] Each cap below is the larger of the SM103 and SM100 segment peaks, in occupied ordinary GPR words per thread.

| Rows per CTA | Specialization | Load cap | Reduction cap | Scaling cap | Pack/store cap |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 or 8 | Full tile | 31 | 30 | 31 | 29 |
| 4 or 8 | Masked tail | 29 | 30 | 29 | 28 |
| 32 | Full tile | 53 | 54 | 54 | 48 |
| 32 | Masked tail | 70 | 70 | 70 | 70 |
| 16 | Full tile | 26 | 28 | 26 | 25 |
| 16 | Masked tail | 27 | 27 | 27 | 27 |

- **Official comparison** — [MEASURED, `prior/baseline-b200.json`] The identical starting submission scored 0.64291 SOL with all 14 workloads timed (standalone submission 106241). The archived public leader scored 0.79982 (submission 104768). Any change in official rank needs a fresh B200 reading.
