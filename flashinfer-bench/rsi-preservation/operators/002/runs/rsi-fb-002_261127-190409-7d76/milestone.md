# rsi-fb-002 milestone

## 0. Problem statement and target

- Operator — destination-passing fused add and row-wise RMS normalization. The full workload group comes from `eval/leaderboard/problem.json` and is listed in the Worked Example.
- Equivalence judge — the card's SOL-ExecBench checks against the PyTorch definition. Use `eval/bench.py` for card evaluation and `eval/ncu_run.py` for the representative profiler reading.
- Timing reference — [MEASURED] The B200 scoring baseline `T_b` has a full-group geometric mean of `0.030277095360309616 ms` in the cold-L2 per-call `cupti_kernel_span` window, from `arch_baseline.json`.
- Target hardware — NVIDIA B200 (SM100). [ESTIMATE] The B200 profile lists peak HBM bandwidth of 8.0 TB/s and dense FP8 tensor throughput of 5.0 PFLOP/s. D0.1 uses scalar FP32 arithmetic. Use the locked GB300 (SM103) runner for local validation and the resource bounds in `prior/HARDWARE.md` on both devices.
- Reach the official B200 leader with full workload coverage. The separate RSI device-time threshold comes from the card's full-group geometric mean of `T_SOL` [MEASURED].

target_ms: 0.002464496
target_window: device

## 1. Problem contract (Math Spec)

- Inputs `hidden_states` and `residual` have shape `[B, H]`. Input `weight` has shape `[H]`. All are BF16. The caller supplies a BF16 destination `output[B, H]`.
- Form the elementwise sum `x` of the two inputs in FP32. For each row, `s = rsqrt(mean(x²) + epsilon)`, where the mean covers the full hidden dimension. The output is the BF16 conversion of `(x * s) * weight` with FP32 weights in the reference calculation. The Worked Example gives the card constants.
- Write the destination on the caller's current CUDA stream and preserve the inputs. The card judge in §5 determines numerical equivalence.

## 2. Decision DAG + phase order

| Phase | Delivery | Closing gate |
| --- | --- | --- |
| M0 | D0.1 establishes the runnable seed dispatch and full-card launch coverage. D0.2 completes its CTA reduction contract. | M0-gate |

## 3. Decision details

### D0.1 Seed dispatch and launch coverage [VERIFY: correctness]

- **Action** — Use the verified seed as the first runnable delivery. Preserve its single-launch dispatch, inclusive cutoffs, and destination ownership. Run the full-card GPU smoke check before performance tuning.
- **Purpose** — Establish a reproducible starting path for every official workload. Make the dispatch and synchronized completion observable for each previously failing workload.
- **Trigger condition** — At the first runnable delivery and whenever its dispatch or launch parameters change. An empty batch completes without a launch. For a nonempty batch, route to the stride-aware path when any tensor fails either aligned-path requirement. Otherwise select the first matching batch regime in the Worked Example.
- **Cost** — Each aligned CTA computes the full-row FP32 RMS statistic and owns a disjoint output slice. Split rows repeat the statistic and input reads to expose more CTAs. The stride-aware CTA owns a whole row. Reduction scratch stays within its CTA from warp-partial publication through the last statistic read. The topology uses no global reduction scratch, TMEM, or clusters. MMA intermediate consumption ledger — none. Check compiled registers and shared memory, including scratch and toolchain reservations, against the B200 per-CTA and concurrent-CTA ceilings. [SYNC: none] [GATHER: none] [PHASE: none]
- **Depends on** — none.

### D0.2 CTA reduction contract [VERIFY: correctness]

- **Action** — Verify D0.1’s CTA-local reduction using the scratch access and paired issue-order/live-set ledgers below. [ESTIMATE] If the delivered reduction misses the contract, test correcting the scratch handoff and the corresponding fragment lifetimes together within the existing dispatch.
- **Purpose** — Ensure that every output lane uses its own CTA’s full-row statistic and that the scratch handoff does not extend the lifetimes of input or reduction fragments into the epilogue.
- **Trigger condition** — Before closing M0, including any M0 rebuild that changes the CTA reduction lowering. Cover each aligned dispatch regime and the stride-aware specializations in the Worked Example.
- **Cost** — The CTA owns one FP32 scratch slot per participating warp. It reuses a consumed slot for the folded row statistic through the final read. The publication and broadcast each require a CTA rendezvous. Apply the segment-specific non-accumulator live-register caps in the Worked Example and check compiled residency separately against the B200 limits. If a cap is exceeded or spills appear, first retire consumed input and conversion fragments at last use, then shorten other transient lifetimes while preserving the handoff order. A persistent miss falsifies the proposed budget for that specialization.
- **Depends on** — ⇐ D0.1.

| CTA scratch access | Writer and dependency | Store family [MEASURED, Worked Example] | Load family [MEASURED, Worked Example] |
| --- | --- | --- | --- |
| Warp partials | Each warp publishes its FP32 partial. The CTA rendezvous precedes the folding warp’s read of the current CTA’s partials. | Scalar FP32 `STS` | Scalar FP32 `LDS` |
| Folded statistic | The folding warp publishes the completed FP32 sum into a consumed slot. The CTA rendezvous precedes output lanes’ read of that same CTA sum. | Scalar FP32 `STS` | Scalar FP32 `LDS` |

| Segment | Issue and dependency order | Coexisting fragments and cap |
| --- | --- | --- |
| Thread accumulation | Form FP32 row sums and accumulate their squares for the thread’s assigned elements. | Input and conversion temporaries, owned FP32 sums, weights already issued, addressing, and the local sum-of-squares accumulator. In split rows, retain unowned sums only until they contribute to the accumulator. Apply the accumulation cap. |
| Warp fold | Fold the thread accumulators by warp shuffle before publishing a warp partial. | Owned FP32 sums, issued weights and addressing, plus the running warp partial and shuffle temporaries. Apply the warp fold cap. |
| Partial handoff and CTA fold | Publish warp partials, rendezvous, read the current CTA’s partials and fold them before reusing scratch. | Owned FP32 sums, issued weights and addressing, plus scratch addresses and the partials and shuffle temporaries of the folding warp. Apply the partial handoff cap. |
| Statistic broadcast and scale | Publish the CTA sum, rendezvous and read it before issuing the reciprocal square root. | Owned FP32 sums, issued weights and addressing, plus only the folded sum and scale-preparation temporaries from the reduction. End the partials’ live ranges at the fold. Apply the broadcast and scale cap. |
| Output | Normalize with the completed scale, convert to BF16 and store the owned output. | Scale, owned sums and weights, output addresses and conversion temporaries. End each normalized FP32 fragment’s live range at its BF16 conversion. Apply the output cap. |

### M0 Gate

- [ ] Whole-machine smoke certificate before submitting M0-gate. On the delivery tree, use the locked runner's GPU probe to call the normal entry point with the card's inputs and destination at every official workload's real shape. Start with the three priority workloads in the Worked Example. Require successful lowering, synchronize the launch stream after each call, and record workload ID, batch size, observed path, launch count, grid, block, and completion or error. Attach the passing SM103 probe verdict and check the exported source and compiled resources for SM100.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — Match the observed launch count and geometry to the seed dispatch in the Worked Example. The official seed timed the entire card [MEASURED, submission 106240]. Require the same coverage from the GPU smoke, with an explicit dispatch and synchronized completion record for each priority case. A missing workload, wrong dispatch or geometry, failed completion, or B200 resource violation leaves M0 open. Use official B200 timing records to confirm B200 coverage.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — Attach a passing CTA reduction probe on the delivered tree. Require synchronized correct outputs, the per-warp scratch footprint and the handoff and segment budget checks in the Worked Example, with no local spills. Record store/load families and dependency order in the probe report and check the SM100 cross-build. A failed contract probe leaves M0 open. B200 scoring-reference parity is unverified because `arch_baseline.json` supplies timing only.
- [ ] [VERIFY: correctness] Submit M0-gate as a separate evaluation. Require the unmodified card judge to pass for every workload. Close M0 after smoke, dispatch and reduction conformance, and correctness all pass.

Record PASS with [MEASURED, job] evidence when a line meets its criterion. DEFERRED applies only to an eligible performance line with measured reference reachability under the same resource envelope, measured evidence that local levers cannot move the metric, a mechanism explanation, and a named receiving gate. The final gate resolves every deferral as PASS or INFEASIBLE. INFEASIBLE requires the comparison in §6. N/A applies only when runtime evidence establishes structural inapplicability. Launch coverage, dispatch conformance, and correctness are mandatory.

## 4. Known dead ends

- This segment stopped before any decision or evaluation because the milestone was absent, as recorded in `run.log` and the empty `student/status.jsonl`.
- [MEASURED] The official coverage failures in the Worked Example belong to the exact submissions listed there. The grader recorded `RUNTIME_ERROR` with empty details. Diagnose those historical failures against their exact sources when available.

## 5. Global correctness / performance gate

- Correctness is binary across the full group. Use the card's output shape, dtype, finite-value and all-zero sanity checks and its native matched-ratio criterion. The Worked Example gives the tolerance constants.
- Keep the card's inputs, integrity checks, workload coverage, clocks and timed window intact. Use workload-scoped checks to locate failures and the full group to close the gate.
- Record the full-group device-time geometric mean against the reference and target in §0. M0 closes on correctness and conformance. Rank official B200 SOL results only with full timing coverage. GB300 readings provide local correctness and mechanism evidence.

## 6. Rules

- Deliver at a granularity that preserves decision dependencies. Submit the gate row separately. Build-phase delivery checkpoints use a compile/probe self-check and the runner's NEUTRAL verdict. After correctness passes, measure each delivery and revert clear regressions beyond noise. A declared multi-decision bundle shares a verdict and records its shared resource budgets and knobs.
- Smoke the whole delivery before the M0 gate. Bring up high-risk launch mechanisms one at a time and smoke each. If the same bundle fails whole-machine evaluation twice in a row, unbundle it before retrying. Mark any temporary conservative replacement under that trigger with `[PLACEHOLDER: <decision ID> → <real form>]` in the delivery ledger and clear it with `[RESTORED: <decision ID>]` before gate closure.
- Freeze the interface and M0 resource topology at closure. Apply the B200 ceilings in `prior/HARDWARE.md` to both targets, including compiled resources, per-SM residency and total HBM. For SM-count-dependent sizing, use the lesser of the queried SM count and `FK_TARGET_SMS` when set, and the queried count otherwise. The row grid represents logical work.
- Label measured evidence [MEASURED] with its source or job. Label estimates [ESTIMATE] and give their basis.
- Use the card contract and harness, the supplied prior artifacts, the hardware KB, and public documentation. Respect applicable licenses and attribution. The milestone gives architecture decisions and contract snippets only. Keep kernel bodies, oracle code, and code seen online out of the milestone. Keep code seen online out of the KB and probes. Certify hardware-interface tactics through the KB's GPU probe rules.
- Before declaring INFEASIBLE, compare the missed metric with the reference under the same resource envelope. Reference success under that envelope establishes reachability on that evidence. Only meta diagnosis may stop the run on an INFEASIBLE ruling with a counter-proof satisfying the configured reachability threshold.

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
end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can
be estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
this step before freezing, rather than letting it through and freezing.
**Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
implementation" cannot be told apart from "the concept is useless at this shape", so no forced
judgment — just A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid /
binary throughout, with no relaxed version and no deferral.

## Worked Example

- [MEASURED] The card fixes `H = 4096` and `epsilon = 1e-5` in `eval/leaderboard/problem.json`. The judge in `eval/leaderboard.py` requires a matched ratio of at least `0.99` using `|out - ref| ≤ 0.01 + 0.01 × |ref|`.
- [MEASURED] `prior/B200_CAMPAIGN.json` records seed submission `106240` at SOL `0.840895` with `14/14` workloads timed and the current B200 leader at `0.975342`. The initial `kernel.py` and `prior/submission.py` match the seed's recorded source hash.
- [ESTIMATE] Dispatch and launch geometry below are transcribed from the hash-matched seed and card. For nonempty batches the aligned paths require all four tensors to be contiguous with each data pointer aligned to `32` bytes. The grid has `B × CTAs per row` blocks. The seed allocates one FP32 reduction slot per warp [ESTIMATE, 32 B at 256 threads or 16 B at 128 threads]. Use compiled metadata for delivered resource use.

| Seed path | Predicate | CTAs per row | Threads per CTA | Official workloads (batch) |
| --- | --- | ---: | ---: | --- |
| Quartile (`quartile_rows`) | Aligned, `1 ≤ B ≤ 16` | 4 | 256 | wl0 (7), wl1 (1), wl7 (16), wl13 (15) |
| Half (`half_rows`) | Aligned, `16 < B ≤ 170` | 2 | 256 | wl2 (34), wl3 (170), wl6 (64), wl10 (63), wl11 (79) |
| Streaming (`streaming_rows`) | Aligned, `B > 170` | 1 | 128 | wl4 (14418), wl5 (11832), wl8 (10827), wl9 (8804), wl12 (14509) |
| Stride-aware (`_strided_row`) | Nonempty, any tensor fails either aligned-path requirement | 1 | 128 | Layout fallback |

- [MEASURED, GB300 seed preflight job 1795806825] NCU observed `quartile_rows` at 28 CTAs and 256 threads per CTA for the representative batch of 7. Use the same launch observables for all delivered workloads via the smoke trace. The preflight reading covers the representative case.

| Priority coverage workload | Previous official runtime error [MEASURED, campaign ledger] | Expected aligned dispatch [ESTIMATE, seed geometry] | Required in the delivered-tree smoke |
| --- | --- | --- | --- |
| wl7, batch 16 | 106688 | Quartile, 64 CTAs × 256 threads | One launch and successful stream synchronization |
| wl6, batch 64 | 107425 | Half, 128 CTAs × 256 threads | One launch and successful stream synchronization |
| wl8, batch 10827 | 107425 | Streaming, 10827 CTAs × 128 threads | One launch and successful stream synchronization |

- [MEASURED] Disassembly of the D0.1 Triton delivery (`11bbb0d`) and its SM100 cross-build shows a scalar `STS`, a CTA barrier and a scalar `LDS` for each scratch exchange, with no local load or store instructions in the audited specializations. GB300 smoke job 1795807375 covered these paths, and job 1795814573 passed the full card. GB300 NCU job 1795815332 measured 32 B of dynamic shared memory and zero local load and store sectors for the quartile path. The SM100 reading is compile-only.
- [ESTIMATE] Each non-accumulator cap below uses the larger measured `nvdisasm` peak of live GPR plus uniform-register words across the SM103 and SM100 builds. This upper bound includes live accumulator words and excludes predicates, with each data register counted in 32-bit words. Use compiled allocation metadata separately for residency. Segment boundaries are the first warp shuffle, first scratch store, second scratch store, the instruction after reciprocal square root, and kernel exit.

| D0.1 specialization | Scratch bytes per CTA | Accumulation cap | Warp fold cap | Partial handoff cap | Broadcast and scale cap | Output cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quartile | 32 | 28 | 16 | 15 | 16 | 16 |
| Half | 32 | 27 | 22 | 21 | 24 | 24 |
| Streaming | 16 | 53 | 60 | 59 | 58 | 58 |
| Stride-aware, stride-two views | 16 | 78 | 76 | 75 | 73 | 72 |
| Stride-aware, misaligned weight | 16 | 67 | 76 | 75 | 72 | 72 |
