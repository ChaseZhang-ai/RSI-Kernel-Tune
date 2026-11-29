# Fused Add + RMSNorm milestone

## 0. Problem statement and target

- Compute residual addition and weighted row RMS normalization over the frozen group in `eval/leaderboard/problem.json`. The Worked Example lists the workload shapes and order.
- [MEASURED] The B200 SOL-ExecBench scoring reference is the board's `T_b` in `arch_baseline.json`, with a device-window geometric mean of **0.0062792267 ms**. [ESTIMATE] The configured target is about 22.33% of that baseline, calculated from the threshold in `student/governor_ledger.jsonl`.
- The frozen definition's FP32 eager reference is the correctness judge. Use the GPU job's `eval/bench.py --mode all` for the closing evaluation. The card uses CUPTI kernel span per call as its device timing basis. Record the separate end-to-end reading when supplied by the card.
- Develop on GB300 (SM103) and validate for B200 (SM100/SM100a) under `prior/HARDWARE.md`. [MEASURED, job 1795757770] The local preflight ran at 1500 MHz graphics and 3996 MHz memory. The B200 profile specifies 8 TB/s peak memory bandwidth and 5 PFLOPS dense FP8 tensor throughput. This row reduction requires no MMA operations. Use the queried device capability for compilation and the board stack for official validation.

target_ms: 0.0014023456
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype and layout |
|---|---|---|
| `hidden_states`, `residual` | `[B, H]` | BF16, contiguous rows |
| `weight` | `[H]` | BF16, contiguous and shared by all rows |
| `output` | `[B, H]` | BF16, contiguous rows, caller-allocated |

- `run(hidden_states, residual, weight, output)` writes `output` in place and preserves all inputs. The only output is the normalized tensor.
- For row \(b\) and column \(j\), let \(x_{bj}=\operatorname{fp32}(\mathrm{hidden\_states}_{bj})+\operatorname{fp32}(\mathrm{residual}_{bj})\). The mean square is \(q_b=\frac{1}{H}\sum_{j=0}^{H-1}x_{bj}^2\).
- The result is \(\operatorname{bf16}\big((x_{bj}/\sqrt{q_b+\varepsilon})\,\operatorname{fp32}(\mathrm{weight}_j)\big)\). Addition, normalization, and weighting use FP32 before the final BF16 conversion. The fixed epsilon is in the Worked Example.

## 2. Decision DAG + phase order

- **M0 — First runnable Triton foundation.** Deliver `D0.1` and record its reduction contract in `D0.2` before submitting a separate `M0-gate` row. The fused launch and row ownership form one entry decision because the statistic and the output use the same live add values.
- The board baseline supplies group timing. [MEASURED, job 1795757770] The supplied starter's native dispatch supplies the local launch-footprint reference on the representative workload. Each sampled call launched one kernel, with zero tensor-pipe activity. The Worked Example records the starter and candidate configurations.

## 3. Decision details

### D0.1 — Fused Triton row kernel

- **Action** — Use the supplied starter's existing Triton row path as the implementation of `run` for the full frozen group. Give each CTA one complete row. [VERIFY: ncu-direct] [VERIFY: correctness]
- **Purpose** — Fulfill the destination-passing contract in one device launch while keeping the add values local through normalization and writeback.
- **Trigger condition** — The student ledger is empty, and the independent rows in the frozen group each fit in the full-row tile.
- **Cost** — The FP32 add values stay live through the row reduction, and inter-warp partials can require shared scratch. [ESTIMATE] A grid with fewer rows than SMs can leave some SMs idle. The block width bounds thread residency, with the effective limit also subject to compiled register and shared-memory use.
- **Depends on** — None.

| M0 topology item | Contract |
|---|---|
| Ownership and layout | One CTA owns all columns of one row, with all its warps participating. Launch one CTA per row on the caller's current stream. Block width and tile are in the Worked Example. [VERIFY: ncu-direct] |
| Live intermediates and precision | Keep per-lane FP32 add values local to the CTA through the reduction and normalization. The row scale and per-column weight feed the BF16 output. The external intermediate ABI is empty. [VERIFY: correctness] |
| Shared exchange and resource budget | Any shared scratch holds compiler-managed intra-CTA reduction partials for the reduction lifetime. Triton selects the access atoms and register allocation. Check the compiled resource metadata against the B200 ceilings in `prior/HARDWARE.md`. The grid is row-sized and uses zero persistent workspaces and zero tensor memory. |
| Intermediate consumption-path ledger | The row reduction consumes local add values. Its partial-result exchange uses the CTA-owned scratch above when the compiler requires it. There is no MMA operand handoff. |
| Handoff and feed | [SYNC: none] Warps participate in the same row reduction. [GATHER: none] Input addresses are affine in row or column. [PHASE: none] A single CTA team owns the row. |

### D0.2 — Inter-warp reduction contract

- **Action** — Before M0 freezes, record the shared-memory store and load families, compiled issue order, and segmented live-set budget of the delivered row reduction. Use a GPU probe of the delivered tree and corroborate the resource readings with the representative workload profile. [VERIFY: ncu-direct]
- **Purpose** — Establish how the CTA exchanges the FP32 statistic and which fragments coexist across the exchange. The board's `T_b` supplies device timing only.
- **Trigger condition** — D0.1 has a runnable, correct row path and M0 is awaiting closure.
- **Cost** — Warp partials and the broadcast total share CTA scratch. CTA synchronization orders each producer and consumer, while live add values and prefetched weights occupy registers across the exchange. The Worked Example records the local evidence and register caps.
- **Depends on** — ⇐ D0.1.

- [ESTIMATE] Use the Worked Example's measured GB300 lowering as the candidate contract for the delivered configuration. The dependency order is lane and warp accumulation → shared partial publication → CTA synchronization → shared partial read and cross-warp merge → shared total publication → CTA synchronization → shared total read and row scale. The partial slot used for the row total is overwritten after the merging lanes read their inputs. Global weight loads may overlap the local fold and the warp fold. Keep the FP32 add fragment live through the exchange. End each upstream fragment's live range at its final use, including each FP32 weighted result at BF16 packing.
- In the probe report, identify the partial and total store and load families separately and attach the compiled instruction-order and live-range evidence. For each segment in the Worked Example, list the coexisting fragments and its peak non-accumulator GPR use in 32-bit words per thread, counting address and conversion temporaries. Compare the peaks with the segment caps. Report actual compiled resource use and spills. A missing handoff, an incorrect dependency order, or an exceeded cap fails the contract check. If a segment exceeds its cap or spills, check for inputs live past the fold and for FP32 results live past packing. Report the first remaining failure to meta.

### M0 Gate — `M0-gate`

- [ ] **Entry prerequisite — whole-machine smoke.** Use a GPU probe from `notes/` to invoke the delivered `run` at each frozen shape and synchronize each launch. Record the passing nonnumeric verdict (`PROBE PASS max_diff=n/a`) for the delivered tree.
- [ ] **Full-group correctness and timing** [VERIFY: correctness]. Obtain the card's correctness PASS on every workload. Record the device-window geometric mean and its ratio to the measured board reference. M0 closes on correctness and topology. The recorded time supplies the comparison for later evaluation against §0.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct]. Measure the representative workload on the delivered tree. [MEASURED, job 1795757770] The native starter reference launches one kernel per call with the block width and grid in the Worked Example. [ESTIMATE] The Triton candidate should retain the launch count and block width, with its grid equal to the row count. With automatic NCU collection disabled, collect CUDA kernel activity with grid and block metadata in a GPU probe, using one warmed `run` call after input setup and synchronizing before reading the trace. Record the observed kernel count, grid, block width, and job ID. Extra launches or mismatched dimensions require fixing the entry path or row mapping before closure. The footprint probe can share a job with the all-shape launch smoke.
- [ ] **Reduction mechanism-verification line** [VERIFY: ncu-direct]. Attach the passing D0.2 GPU probe report for the delivered tree. Verify positive CTA shared allocation within the budget in the Worked Example and zero local load and store spill sectors in the representative workload profile. [MEASURED, job 1795757770] The native starter profile supplies the zero-spill sanity baseline.

| Gate ruling | Evidence and disposition |
|---|---|
| PASS | Record one line with the check, `[MEASURED, job N]`, and the observed result. |
| DEFERRED | A deferrable metric requires a measured reference reading within the same resource envelope, measured local attempts with no response plus a mechanism explanation, and a named receiving gate with a controlling change. A continued miss after that change falsifies the deferral. This DAG ends at M0. |
| INFEASIBLE | Provide a metric-by-metric comparison and use the diagnosis route in §6 when its reachability condition holds. Resolve every deferred line at the final structural gate. |
| N/A | Remove a check whose structural inapplicability is first established at runtime. |

## 4. Known dead ends

- `run.log` records exhaustion before the first evaluation because the milestone was absent. `student/status.jsonl` contains no evaluated decisions or measured dead ends.

## 5. Global correctness / performance gate

| Signal | Criterion and response |
|---|---|
| Correctness | Every frozen workload must pass the card's shape, dtype, sanity, and numeric checks. For each output and round the fixed defaults in `eval/leaderboard.py` require at least 0.99 of elements within `1e-2 + 1e-2 × abs(ref)`, along with the card's other checks. On failure, check output ownership, FP32 addition and accumulation, epsilon placement, and final BF16 conversion. |
| Launch footprint | Apply the M0 mechanism line. A correctness PASS still requires the measured footprint to match. |
| Timing | Use the full group and the §0 device window. Report the timer basis with each comparison. Local GB300 readings establish local comparisons, and official B200 evaluation establishes the board score. The Worked Example records the official starter and leaderboard snapshot for comparison. |

## 6. Rules

- Deliver any number of dependency-respecting decisions per commit. Submit the closing gate as its own ledger row. Before first green, use compile and probe self-checks for build submissions, which the driver may record as NEUTRAL. After green, measure each code commit once and reuse the same tree's last KEEP reading for a notes-only gate report. A qualifying `[CLOSES: M0-gate]` delivery may file a separate gate row from that same reading after green.
- Smoke-test each newly mounted high-risk runtime mechanism separately. If the same bundle FAILs twice in a row, unbundle it and rerun the smoke for each isolated mechanism. Record any temporary form with `[PLACEHOLDER: <decision> → <required form>]` and clear it with `[RESTORED: <decision>]` before gate closure.
- Revert clear regressions outside measurement noise. [ESTIMATE] Treat differences within about ±1% as noise. For a bundle, join its decision IDs with `+`, declare the shared resource budgets and knobs, and attribute its verdict and any dead-end entry to the composite ID. Attribute individual effects through separate measurements.
- Mark observations `[MEASURED]` with the job or artifact and predictions `[ESTIMATE]`. Cite fixed contract values to their card or run configuration. Freeze the destination-passing signature and M0 topology on PASS.
- Read the student's `kernel.py`, frozen card under `eval/`, `window.toml`, permitted `prior/` files, and `hw_kb/`. The supplied starter's source header declares Apache-2.0. Preserve applicable notices on reuse. Oracle or reference implementation trees identified by `ref_source_paths`, teacher-only trees, and other solutions outside the supplied prior are forbidden. Public documentation may inform original work under the harness rules. The harness blocks forbidden source access and rejects frozen-card edits. Keep implementation bodies out of the milestone and online code out of the milestone, KB, and probes.
- Before declaring INFEASIBLE, compare against the reference metric by metric. Use the meta diagnosis `cause_class: INFEASIBLE` only if reachability is BLOCKED and `floor_opt > target × 1.20`. A reference meeting the metric within the same resource envelope supports local repair or an evidenced deferral.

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

- Fixed values from `eval/leaderboard/problem.json` are `H = 2048`, `epsilon = 1e-6`, and BF16 inputs and output.

| Workload | Batch rows (frozen card) | Board `T_b`, device ms [MEASURED] | D0.1 grid, CTAs [ESTIMATE] |
|---|---:|---:|---:|
| wl0 (representative) | 6 | 0.003280 | 6 |
| wl1 | 1 | 0.003264 | 1 |
| wl2 | 34 | 0.0031995 | 34 |
| wl3 | 79 | 0.003072 | 79 |
| wl4 | 16254 | 0.0385445 | 16254 |
| wl5 | 12383 | 0.0318875 | 12383 |
| wl6 | 64 | 0.002976 | 64 |

- [MEASURED, job 1795757770] The native starter trace recorded 8 kernel launches for 8 calls on `wl0`, with 12 CTAs, 128 threads per CTA, and `tensor_pct = 0%` on the sampled launches.
- [ESTIMATE] D0.1 uses the supplied Triton path's `num_warps = 4`, for 128 threads per CTA, with a full-row tile of 2048 columns and a grid of `B` CTAs. For `wl0` the expected grid is 6 CTAs. B200's thread limit allows at most 16 resident CTAs per SM at this block width, before applying the compiled register and shared-memory limits.
- [MEASURED, job 1795758458] A synchronized `wl0` launch on GB300 at the card's locked clocks used the SM103a cubin for the delivered D0.1 tree. Its compiled schedule has scalar 32-bit `STS` and `LDS` for both exchange legs. The first `STS` publishes one FP32 partial per warp. After `BAR.SYNC`, a predicated `LDS` feeds the shuffle merge. A second `STS` publishes the total in the first partial slot. After the second `BAR.SYNC`, a CTA-wide `LDS` reads the total before reciprocal square root. Packed weight loads issue during lane and warp accumulation.
- [MEASURED, jobs 1795758458 and 1795758181] The launched kernel used 16 bytes of dynamic shared memory per CTA, 40 allocated registers per thread, and zero spills. The representative NCU profile also reported zero static shared memory and zero shared load and store bank conflicts. [ESTIMATE] The exchange scratch budget is one FP32 partial per warp, or 16 bytes per CTA here, with the row total reusing a partial slot.

| D0.2 segment | Coexisting fragments [MEASURED, job 1795758458] | Peak live GPR words per thread [MEASURED, job 1795758458] | Non-accumulator GPR cap, words per thread [ESTIMATE] |
|---|---|---:|---:|
| Input through lane fold | Packed inputs, widening temporaries, FP32 add values and square sums, addresses, first packed weight fragment | 33 | 32 |
| Warp fold through partial publication and synchronization | FP32 add values, packed weights, warp sum and shuffle temporary, exchange and output addresses | 35 | 33 |
| Partial read through total publication and synchronization | FP32 add values, packed weights, loaded partials and merged sum, exchange and output addresses | 33 | 32 |
| Total read through row scale | FP32 add values, packed weights, broadcast sum, row scale, addressing and scale temporaries | 33 | 32 |
| Normalize and weight | Row scale, FP32 add and normalized fragments, packed and widened weights, weighted FP32 results, output addresses | 34 | 34 |
| Pack and write back | Remaining weighted FP32 results, packed BF16 outputs, output addresses | 23 | 23 |

- The caps conservatively bound non-accumulator GPR use from the cubin live ranges. At instructions above a segment's cap, the observed GPR count includes the lane or warp sum, shuffle intermediate, merged sum, or broadcast sum. Deduct only GPRs attributable to those reduction values. Count the row scale in the non-accumulator set.
- [MEASURED, `prior/baseline-b200.json`] The archived official starter score is 0.615563 SOL over all seven workloads, and the public leading score in that snapshot is 0.721444 SOL. The Triton candidate still requires official evaluation for either comparison.
