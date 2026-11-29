# rsi-fb-002 milestone

## 0. Problem statement and target

- Operator — destination-passing fused add and row-wise RMS normalization. The workload group is listed in the Worked Example. Source `eval/leaderboard/problem.json`.
- Equivalence judge — the card's SOL-ExecBench correctness checks against its PyTorch definition. Timing uses the card's cold-L2, per-call device window across the full workload group.
- Timing reference — [MEASURED] SOL-ExecBench B200 scoring baseline `T_b`, group geometric mean `0.030277095360309616 ms` in the `cupti_kernel_span` window. Source `arch_baseline.json`. The dispatch reference is the verified seed identified in the Worked Example.
- `target_ms: 0.002464496`
- `target_window: device`
- [MEASURED] The configured threshold in `task.toml` is the recorded board `T_SOL` group geometric mean rounded to the configured precision. The official B200 SOL objective and current result are recorded in the Worked Example.
- Target NVIDIA B200 (SM100). Develop on GB300 (SM103) using the locked runner and the B200 bounds in `prior/HARDWARE.md`.

## 1. Problem contract (Math Spec)

- Inputs `hidden_states` and `residual` have shape `[B, H]`. Input `weight` has shape `[H]`. All are BF16. The caller supplies a BF16 destination `output[B, H]`.
- Under the card's reference contract, form the elementwise sum `x` of the two row inputs in FP32 and compute `s = rsqrt(mean(x²) + epsilon)` over each whole row. The output is the BF16 conversion of `(x * s) * weight`, with FP32 weights in the reference calculation. The Worked Example gives the card constants.
- Write the destination on the caller's current CUDA stream and preserve the inputs. The card's judge in §5 decides numerical equivalence.

## 2. Decision DAG + phase order

| Phase | Delivery | Closing gate |
| --- | --- | --- |
| M0 | D0.1 fixes the seed's dispatch and establishes launch coverage. D0.2 completes its CTA-local RMS reduction contract. | M0-gate |

## 3. Decision details

### D0.1 Seed dispatch and launch coverage [VERIFY: correctness]

- **Action** — Preserve the verified seed's single-launch, shape- and layout-based dispatch and record a full-card GPU smoke certificate before closing M0 or tuning.
- **Purpose** — Establish a reproducible starting path for every official workload and make the first regime's inclusive upper boundary observable at launch.
- **Trigger condition** — At the first runnable delivery and whenever its dispatch or launch parameters change. Empty batch completes without a launch. For a nonempty batch, use the strided path if any tensor fails the layout or pointer-alignment requirements. Otherwise select the aligned path by the ordered batch regimes in the Worked Example.
- **Cost** — In the aligned paths, each CTA computes a full-row RMS statistic and owns a disjoint output slice. Split rows repeat the statistic and input reads to create more CTAs. The strided path assigns a whole row to a CTA. Work and reduction state stay within each CTA, with no inter-CTA state, intermediate tensor ABI, TMEM, or cluster requirement. MMA intermediate consumption ledger — none. Verify compiled register and shared-memory use, including the row-reduction scratch, against B200 per-CTA and concurrent-CTA limits. [SYNC: none] [GATHER: none] [PHASE: none]
- **Depends on** — none.

### D0.2 CTA-local RMS reduction contract [VERIFY: ncu-direct]

- **Action** — Complete the seed's CTA-local FP32 statistic exchange and verify its scratch and register budgets on the existing dispatch.
- **Purpose** — Make the cross-warp handoff and register pressure observable as part of M0.
- **Trigger condition** — For each nonempty dispatch regime when closing M0. If an aligned lowering republishes the row total through shared memory, the seed's direct fold is an [ESTIMATE] candidate within the same dispatch. Price that replacement before reopening any delivered decision.
- **Cost** — Each CTA owns a row-statistic scratch buffer with one FP32 slot per participating warp. Warp leaders publish their partials with scalar shared stores. All publishing warps rendezvous before any partial is read. Scratch becomes live at the first partial store and expires at the last statistic read. On the aligned seed path, lanes consume the current CTA's partials with vector shared loads and fold them in registers. In the strided seed samples, the leading lanes consume scalar shared loads, fold the partials with shuffles, and reuse the first slot for the row total after its old partial has been read. A second CTA rendezvous orders that publication before the scalar broadcast load. This handoff is inside the reduction, between lanes that also compute, and [SYNC: none] denotes the absence of a separate supply role. Apply the non-accumulator caps in the Worked Example to the corresponding segments.
  - **Accumulate** — Input fragments and address temporaries feed the FP32 sum of squares. On the aligned seed, weight loads issue before the warp fold. Output-needed sums and weight fragments may coexist with the local accumulators. End the raw input live ranges after addition and release statistic-only sums after their last accumulation.
  - **Publish** — Intra-warp shuffle and FP32 add finish before the leader store. Only the partial and shuffle temporary, output-needed sums and weights, and bookkeeping need to survive here. The first CTA barrier waits for all partial stores from this row reduction.
  - **Consume** — Read the partials and finish the row total before the reciprocal RMS becomes available. The shared-load fragments and fold temporaries may coexist with output-needed sums, weights and bookkeeping. Finish any strided rebroadcast before forming the scale. Retire the partials and row total as the scale becomes ready.
  - **Write output** — The scale, remaining output sums and weights, address temporaries and packed destination fragment may coexist. Packing ends the upstream FP32 output live range for each fragment.
  - **Over-budget handling** — Shorten temporary or widened-fragment lifetimes first, then limit concurrently live output conversion fragments. If exceeding the segment budget or spilling persists, report the failing path and segment to meta. Preserve the CTA-local handoff and the dispatch in D0.1.
- **Depends on** — ⇐ D0.1.

### M0 Gate

- [ ] Whole-machine smoke certificate before submitting M0-gate. On the same delivery tree, use the runner's GPU probe to call the normal entry point with the card's inputs and destination for every official workload at its real shape. Require successful lowering and synchronize the launch stream after each call to surface asynchronous errors. Record workload ID, batch size, selected path, actual grid and block dimensions, and completion or error. Require a passing probe verdict for the local SM103 smoke. Check compiled resource metadata where available and cross-check the exported source for SM100 compatibility.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — [MEASURED] The official seed completed the full group. Require the same full-group launch coverage from the smoke job and check the captured launches against the seed's dispatch table. At the first cutoff workload in the Worked Example, the trace must show the first aligned path, with the listed CTA count and block size, followed by successful completion. A missing case, wrong path or launch geometry, resource violation, or launch error leaves the line open.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Attach a same-tree GPU probe verdict for D0.2. Require user shared scratch at or below the seed budget in the Worked Example using compiled or launch resource metadata, no global reduction scratch, and zero spills using profiler counts or the compiled spill report. Exercise both layout fallback predicates and verify that perturbing a row contribution outside an observed warp's output changes that warp's output according to §1, including an unowned slice contribution on split paths. Report the four segment peaks and the exchange footprint for attribution. Scratch overflow, a spill, or a failed cross-warp dependency check leaves the line open.
- [ ] [VERIFY: correctness] The separate M0-gate evaluation passes the unmodified card judge for the entire official group. A correctness PASS requires the preceding launch and mechanism lines to pass before M0 closes.

For each line, record PASS with [MEASURED, job] evidence when the criterion is met. DEFERRED applies only to an eligible performance line with measured reference reachability in the same resource envelope, measured evidence that local levers cannot move the metric with a mechanism explanation, and a named, planned receiving gate. The last gate resolves every deferral as PASS or INFEASIBLE. INFEASIBLE requires the comparison in §6. N/A removes a line only if structural inapplicability is discovered at runtime. M0 launch coverage, architecture conformance, and correctness are mandatory.

## 4. Known dead ends

- No measured decision dead ends in this run. Iteration ended before a delivery or evaluation because the milestone was absent. Source `run.log`.
- [MEASURED] The official trial listed in the Worked Example reported a runtime error on the first cutoff workload. The grader supplied an empty detail field and the trial source is unavailable. The failing launch's cause is undetermined.

## 5. Global correctness / performance gate

- Correctness is binary across the full group. Use the card's output shape, dtype, finite-value and all-zero sanity checks and its native matched-ratio criterion. See the Worked Example for the tolerance constants.
- Keep the card's inputs, integrity checks, workload coverage, clocks and timed window intact. A workload-scoped run can diagnose a failure. The gate requires the full group. Compare official B200 SOL after full coverage. Local GB300 smoke and correctness results establish launch and functional evidence for the candidate.
- Record the full-group geometric mean for the configured device-time target in §0. M0 closes on correctness and conformance evidence.

## 6. Rules

- Deliver at a granularity that preserves the decision dependencies. Submit the gate row separately from delivery. Build-phase delivery checkpoints use a compile/probe self-check and the runner's NEUTRAL verdict. After correctness is green, record each measured delivery and revert clear regressions beyond noise. A declared multi-decision bundle shares one verdict and records its shared resource budgets and knobs.
- Smoke the whole delivery before the M0 gate. Bring up high-risk launch mechanisms one at a time and smoke each. If the same bundle fails whole-machine evaluation twice in a row, unbundle it before retrying. Any temporary conservative replacement under that trigger is marked `[PLACEHOLDER: <decision ID> → <real form>]` in the delivery ledger and cleared with `[RESTORED: <decision ID>]` before gate closure.
- Freeze the interface and M0 resource topology at closure. Apply the B200 limits in `prior/HARDWARE.md` to both hardware targets, including compiled resources, per-SM residency and total HBM. For SM-count-dependent sizing, use the lesser of the queried SM count and `FK_TARGET_SMS` when set, and use the queried count otherwise. The row grid represents logical work.
- Mark evidence [MEASURED] with its board submission or GPU job. Mark analytic forecasts [ESTIMATE] and show their basis.
- Allowed sources are the card contract and harness, the supplied `prior/` artifacts, `hw_kb/`, and public documentation. Read the supplied seed for evidence and preserve any applicable license and attribution. Oracle and withheld reference source paths are out of bounds. Reject a milestone, KB entry, or probe that copies code seen online, or a milestone containing a kernel implementation body. Hardware tactics require GPU certification under the KB rules.
- Before declaring INFEASIBLE, compare each missed metric with the reference under the same resource envelope. A metric the reference meets under that envelope remains reachable on that evidence. Only the meta diagnosis can stop the run on INFEASIBLE, with a BLOCKED reachability counter-proof satisfying the configured threshold test.

> **Template §B — Tightness rules for performance metric lines**
>
> Performance metric lines may appear in early milestones in a relaxed form as health checks, but
> **the comment must state what exactly is being caught and what is let through**; the tightened
> version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
> the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
> DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
> INFEASIBLE.
>
> Performance relaxation during the rebuild phase is distinguished by companion group, not applied
> across the board: **intermediate commits inside a companion group** (declared in the ledger) are
> expected to regress (let through, not refined; the performance account is settled at the group's
> end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can
> be estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
> this step before freezing, rather than letting it through and freezing.
> **Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
> implementation" cannot be told apart from "the concept is useless at this shape", so no forced
> judgment — just A/B and accept the result.
>
> Correctness lines and structural completion items are not subject to tightness tiers — rigid /
> binary throughout, with no relaxed version and no deferral.

## Worked Example

- Card constants from `eval/leaderboard/problem.json` — `H = 4096`, `epsilon = 1e-5`. The unchanged `eval/leaderboard.py` judge requires a matched ratio of at least `0.99` using `|out - ref| ≤ 0.01 + 0.01 × |ref|`.
- [MEASURED] `prior/B200_CAMPAIGN.json` records seed submission `106240` at SOL `0.840895` with `14/14` workloads timed and the B200 leader at `0.975342`. The objective is to reach at least the leader's score with full coverage. The seed source `prior/submission.py` and the initial `kernel.py` match the submission hash. Submission `106688` timed `13/14`. Its `RUNTIME_ERROR` UUID `4eb3e01a-c4e4-4e93-8f4a-010308488552` maps to `wl7`, batch `16`, in the card.
- The seed dispatch below comes from the source matching submission `106240`. For nonempty batches, the aligned paths require all four tensors to be contiguous and every data pointer aligned to `32` bytes. Workload-to-path assignments and grid dimensions are derived from the card and seed source [ESTIMATE] pending the smoke trace.

| Seed path | Predicate | CTAs per row | Threads per CTA | Official workloads (batch) |
| --- | --- | ---: | ---: | --- |
| `quartile_rows` | Aligned, `1 ≤ B ≤ 16` | 4 | 256 | wl0 (7), wl1 (1), **wl7 (16)**, wl13 (15) |
| `half_rows` | Aligned, `16 < B ≤ 170` | 2 | 256 | wl2 (34), wl3 (170), wl6 (64), wl10 (63), wl11 (79) |
| `streaming_rows` | Aligned, `B > 170` | 1 | 128 | wl4 (14418), wl5 (11832), wl8 (10827), wl9 (8804), wl12 (14509) |
| `_strided_row` | Nonempty, any tensor fails either aligned-path requirement | 1 | 128 | Layout fallback |

- [ESTIMATE] The seed grid is `B × CTAs per row` blocks. For `wl7` the expected trace is `quartile_rows`, `64` CTAs and `256` threads per CTA. The aligned paths request `0` bytes of dynamic shared memory and declare one FP32 reduction slot per warp, or `32` bytes at `256` threads and `16` bytes at `128` threads. The smoke and compiled resource checks settle the launch and allocation facts for the delivered tree.

- **D0.2 seed evidence** — [MEASURED] Locked GB300 GPU job `rsi-seed-reduction.xFUBAnhR` launched the exact seed from submission `106240` across all 14 workloads and both layout fallback samples. It captured and disassembled the SM103 binaries that ran. SM100 cross-builds of the same seed supplied the target-side register counts and instruction footprint. The compiled resource reports and disassembly showed zero local spill loads or stores. The scratch column gives user allocation from the launch trace. Include toolchain-reserved space in B200 residency accounting.

| Seed specialization | User scratch per CTA | Producer and consumer instruction families | CTA rendezvous |
| --- | ---: | --- | ---: |
| Quartile and half | 32 B | `SHFL` and `FADD`, scalar `STS`, then two `LDS.128` reads and an FP32 register fold | 1 |
| Streaming | 16 B | `SHFL` and `FADD`, scalar `STS`, then one `LDS.128` read and an FP32 register fold | 1 |
| Strided and misaligned-weight samples | 16 B | `SHFL` and `FADD`, scalar `STS`, then scalar `LDS` and a shuffle fold, followed by scalar `STS` and scalar broadcast `LDS` | 2 |

- [MEASURED] The four segment counts are peak occupied 32-bit per-thread GPRs from the seed disassembly live ranges. Cut at the first reduction shuffle, immediately after the first CTA barrier, and immediately after the reciprocal-square-root instruction. Include the whole epilogue through the final output store and exit. [ESTIMATE] Use the larger observed count across the listed targets and samples as a conservative non-accumulator cap per segment by charging the reduction accumulators to that bound as well. The fallback caps cover the two sampled specializations. Report a separate bill for other layouts and check the B200 bounds in §6.

| Seed specialization | Target | Accumulate | Publish | Consume | Write output |
| --- | --- | ---: | ---: | ---: | ---: |
| Quartile and half | SM100 and SM103 | 34 | 30 | 34 | 30 |
| Streaming | SM100 | 59 | 53 | 54 | 53 |
| Streaming | SM103 | 58 | 54 | 54 | 53 |
| Strided sample | SM100 | 76 | 72 | 72 | 70 |
| Strided sample | SM103 | 76 | 73 | 72 | 70 |
| Misaligned-weight sample | SM100 and SM103 | 65 | 73 | 72 | 70 |
| Quartile and half cap [ESTIMATE] | Both | 34 | 30 | 34 | 30 |
| Streaming cap [ESTIMATE] | Both | 59 | 54 | 54 | 53 |
| Sampled fallback cap [ESTIMATE] | Both | 76 | 73 | 72 | 70 |
