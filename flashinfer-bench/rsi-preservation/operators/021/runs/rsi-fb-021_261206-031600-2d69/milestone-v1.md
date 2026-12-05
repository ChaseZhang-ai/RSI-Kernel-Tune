# 021_rmsnorm_h128 milestone

## 0. Problem statement and target

RMSNorm normalizes each hidden-state row by its own root mean square and applies one weight per channel. The frozen workload table is in the Worked Example. The correctness golden is the PyTorch definition in `eval/leaderboard/problem.json`. The evaluator is `eval/bench.py` with `eval/leaderboard.py`.

The objective is first place on the SOL-ExecBench B200 leaderboard by official aggregate SOL across the full group. The loop's local equivalence judge uses the geometric mean of per-workload median CUPTI device durations. The official aggregate uses the arithmetic mean of per-workload SOL scores.

target_ms: 0.0011047816
target_window: device

- **ARCH_REF** is the SOL-ExecBench scoring baseline T_b on B200, **0.007630718620647171 ms device** and **0.007630718620647171 ms end to end** [MEASURED, `arch_baseline.json`, board aggregate, job ID unavailable]. Use the device reading for the performance ladder. The driver target above is the explicit device threshold in the frozen `task/task.toml`. It corresponds to T_b divided by approximately 6.90699 [ESTIMATE, division of the device anchor by the configured threshold]. The target also matches the geometric mean of the card's modeled T_SOL rows to the configured precision [ESTIMATE, `eval/leaderboard/problem.json`]. Modeled T_SOL is not a GPU measurement or a proof of infeasibility.
- **REF_BASELINE** is the preserved Gluon seed on the assigned B200, **0.0043 ms device** and **0.0227 ms end to end** [MEASURED, job 1796493601, `ref_baseline.json`]. Use it to report competitiveness and as a one-change A/B control where available.
- **Source architecture** is the supplied ORACLE `flashinfer-bench/021_rmsnorm_h128/submission.py`. The local `prior/kernel.py` matches it byte for byte. The board aggregate supplies timing only. Neither injected reference supplies an NCU signature, per-kernel table, or measured topology predicates. The gate uses student-side compiler and launch probes with source-derived expectations. The Triton census is unavailable.
- **Timed window** is one DPS call with hidden states and weight supplied and output preallocated. `window.toml` declares the same boundary for T_b. The source needs one computation launch for a nonempty batch and has no prep or rebuild segment, workspace, zeroing, or window tax. Compare device readings in the CUPTI window and retain end-to-end readings separately.
- **Hardware** is B200 Blackwell SM100 (CC 10.0), with 65,536 32-bit registers and up to 64 resident warps per SM, a 255-register per-thread limit, and up to 228 KiB shared memory per SM and 227 KiB user-addressable per CTA [ESTIMATE, published hardware limits used as bounds]. The advertised per-GPU peaks are about 75 TFLOP/s FP32 and up to 8 TB/s HBM bandwidth [ESTIMATE, specification peaks divided by the GPU count for the node-level figures]. The source uses SIMT FP32 and a warp-local reduction. MMA atom size, tensor-memory allocation and async stage depth do not apply. [NVIDIA Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) · [HGX B200 specifications](https://images.nvidia.com/aem-dam/Solutions/documents/HGX-B200-PCF-Summary.pdf) · [DGX B200 bandwidth](https://www.nvidia.com/en-eu/data-center/dgx-b200/)

## 1. Problem contract (Math Spec)

`run(hidden_states, weight, output)` writes the supplied destination. With N rows and hidden width H, `hidden_states` and `output` are dense row-major BF16 [N,H] and `weight` is contiguous BF16 [H]. Write every valid output element and preserve the inputs. The empty batch has an empty output.

For each row r, let x be that row promoted to FP32, and let w be the channel weights promoted to FP32. The row mean square is the sum of x squared divided by H. The inverse RMS is the reciprocal square root of that mean plus epsilon. The output for channel c is the BF16 rounding of (x at c × inverse RMS) × w at c. The definition fixes H and epsilon in the Worked Example. The reciprocal RMS is shared across channels in a row and depends only on the hidden states.

## 2. Decision DAG + phase order

**M0 → M1.** M0 installs the fused DPS path, packed row ownership, in-register statistics and full/tail access forms. M1 prices lowering choices for those same access forms on the frozen topology. The references are authoring inputs.

**Build order.** Mount D0.1, establish D0.2, install D0.3, and mount D0.4. D0.2 ⊗ D0.3 ⊗ D0.4 couples contiguous ownership, warp-local reduction and the packed epilogue. Compile and check each delivered slice with the relevant local probe, then smoke the complete path. After M0 closes, run D1.1 before D1.2 so the tail test holds alignment and vectorization fixed. A topology ceiling goes back to meta for an M0 amendment. The graph ends at M1.

## 3. Decision details

### M0 — Fused row-normalization architecture

### D0.1 Direct destination-passing launch

- **Action** — Use one direct launch for a nonempty batch. Each program owns a disjoint contiguous range of complete rows, reads the provided channel weights and writes the supplied destination. Return for an empty batch.
- **Purpose** — Remove intermediate materialization, repeated activation reads and extra launch latency.
- **Trigger condition** — Always, for the dense DPS contract. The weight is shared across rows and broadcast within each program.
- **Cost** — One launch and one logical activation read and output write per valid element. The weight vector is loaded per program. No intermediate ABI, allocator, zeroing or producer–consumer launch is required. The host chooses the launch tier and full/tail predicate from shape scalars. Keep batch a runtime scalar as at ORACLE line 14, with launch shape and full/tail selection as the intended specialization boundaries. The fixed reciprocal width and epsilon belong to device specialization. Reject host folding into the input weight and a separate statistics tensor because either would change the source's dataflow and timed inputs.
- **Depends on** — Root, ⇒ D0.2, D0.3
- **Verification** — [VERIFY: correctness] for the DPS contract. For launch count, check a student CUPTI trace filtered to the operation's timed call. The single-launch expectation is [ESTIMATE] from the direct call and empty return in ORACLE lines 45–62. ARCH_REF has no measured launch signature.

### D0.2 Complete rows and column-first packing

- **Action** — Apply the source call-site tiers in the Worked Example. Use a one-dimensional grid with one tile per program. Map contiguous channels to each participating lane, adjacent row groups within each warp, then distribute warps along rows. Keep each channel reduction inside a lane group.
- **Purpose** — Make aligned loads and stores coalesced and let lanes cooperate on their own row without cross-warp exchange.
- **Trigger condition** — Always, with the call-site tier selected by row count. Derive layout and physical block width from that tier.
- **Cost** — Per-lane vectors and repeated row fragments in the deeper tile increase register pressure. The smallest tile can have fewer row groups than the block can represent. Replication is permissible and valid output addresses have a single effective writer.
- **Depends on** — ⇐ D0.1 | ⊗ D0.3, D0.4 | ⇒ D0.3, D0.4
- **Verification** — [VERIFY: none] for exact compiler lane ownership in the routine evaluator. Use a GPU row/channel probe and the resource check for the observable consequences. The launch shape can be checked independently through the student's launch probe. ORACLE lines 19–28 and 50–62 give the topology and exact call-site values.
- **Expressibility** — [EXPR: A=tl.arange, tl.sum(axis=1), num_warps | B=tl.reshape, tl.permute, tl.sum | C=−]. Keep the row/channel axes explicit and check the compiled block geometry and warp-local lowering in a job. The source expresses ownership with Gluon's blocked layout. In plain Triton, if the natural two-axis formulation lowers across warps, expose the row-group and in-lane packing axes before the reduction and verify the candidate with the GPU probe. C is unresolved pending evidence on A and B.

### D0.3 FP32 register-resident statistics and epilogue

- **Action** — Promote activation and weight on load. Retain the activation through the per-row square sum and reciprocal RMS, and apply the statistic and then the channel weight in FP32 before the final BF16 conversion.
- **Purpose** — Match the numerical contract in one read/write pass and avoid an exchange buffer or a second activation fetch.
- **Trigger condition** — Always, including the partial tile. Mask invalid rows with zero on the load path.
- **Cost** — The activation stays live across a subgroup reduction. The weight slice may be live across the same span. Each row contributes one reduced FP32 scalar per row slot. The expected user exchange shared memory is zero bytes [ESTIMATE, row fits a warp subgroup]. Reject a BF16 reduction or an intermediate BF16 normalization because it changes the precision contract.
- **Depends on** — ⇐ D0.1, D0.2 | ⊗ D0.2, D0.4 | ⇒ D0.4
- **Verification** — [VERIFY: correctness] for FP32 math and DPS output. Check generated resource metadata and local-memory use in a job for the exchange and spill expectations.
- **Resource-topology contract** — Intermediate consumption-path ledger: **none**, since there is no MMA producer or consumer. The shared-memory buffer inventory is empty. There is no exchange-surface access atom, cross-kernel intermediate, or numeric-domain handover.
- **Issue order and live-set budget** — ORACLE lines 28–42 establish load/promotion → local row statistic → FP32 scaling → BF16 write. In segment A (load through statistic), keep activation and a broadcast weight slice in registers. Reduce square contributions into row scalars within each lane group. Each reduction waits only on contributions from the current tile through ordinary SIMT data dependence. No previous-tile wait or prologue beats apply. The analytical lane payload and temporary allowance are in the Worked Example. In segment B (epilogue), the reduced sum is dead once the inverse RMS is available. Retire the activation fragments as they are scaled and end the FP32 result live range at the BF16 conversion. Only the BF16 result and its store address/predicate need to survive that conversion. For excess pressure, shorten square/address temporary lifetimes first, then remove duplicate broadcasts or conversions. If the final lowering still spills or exchanges across warps, report the broken lowering to meta after checking D0.2. Keep the CTA and precision contract fixed.
- **Handoff rulings** — [SYNC: none] [GATHER: none] [PHASE: none]. All work uses affine addressing and same-role SIMT lanes without producer/consumer warp groups. There is no async wait depth, stage ring or swizzle lever.

### D0.4 Match the load and store forms to tile validity

- **Action** — Select the full-tile form when every tile is full and the row-predicated form otherwise. Keep channel accesses contiguous in both forms and apply each row predicate consistently to its activation load and output store.
- **Purpose** — Let the full form lower to wide accesses while the partial form safely covers the final rows with the same DPS launch.
- **Trigger condition** — Full when N is divisible by the selected row block. On any residue, including a nonstandard dense batch, use the predicated path. Preserve legal dense pointer offsets.
- **Cost** — A full and a masked specialization. The latter spends predicates and can narrow accesses if the compiler loses alignment or cannot prove the row mask is uniform over a pack. The packed-memory benefit of D0.2 ⊗ D0.3 ⊗ D0.4 is realized when D0.4 completes the packed store as well as its matching load, with D0.3 avoiding exchange between them. For split delivery, declare `part k of 3` in the first sentence of each change [ESTIMATE, three decisions in this companion group].
- **Depends on** — ⇐ D0.1, D0.2, D0.3 | ⊗ D0.2, D0.3 | ⇒ D1.1, D1.2
- **Verification** — [VERIFY: correctness] for valid-row writes, guard preservation and masked-load safety. Independently exercise full and partial shapes with compiler/launch probe evidence for the selected specialization. ORACLE lines 29–42 and 59–62 supply the starting selection.
- **Expressibility** — [EXPR: A=tl.load(mask=..., other=0), tl.store(mask=...), FULL: tl.constexpr | B=tl.load, tl.store with a program-uniform interior/tail branch | C=−]. Print the full/masked specializations used in the launch job. D1.2 evaluates B and checks the actual lowering. C is unresolved pending evidence on A and B.

### M0 Gate

- **Entry** — The lineage holds an audited whole-machine smoke `PROBE PASS`. Lower the candidate at the real workload shapes and synchronize each launch, covering every tier and both full/tail variants. Smoke checks launch completion. The full eval below checks the values.
- **Correctness** — Full-group board correctness PASS with the §5 tolerances [VERIFY: correctness]. This checks D0.1, D0.3 and D0.4.
- **Architecture conformance** — Student-side CUPTI launch trace shows `kernel_count == 1` per nonempty timed call (D0.1). Actual launch record matches the exact per-workload `grid_size` and `block_size` in the Worked Example (D0.2). [ESTIMATE, ORACLE lines 19–27 and 45–62 plus the card shape table]. The analytical predicates replace unavailable measured ARCH_REF topology fields. A probe must assert them against observed launch records and return an audited verdict.
- **Mechanism-verification line** — For D0.2/D0.3, check compiled metadata for `shared == 0` bytes of user allocation, and loaded kernel resources for `n_spills == 0` and `n_regs <= 255` across launched variants [ESTIMATE, the row fits one subgroup, the live-set account has no shared exchange, and the cap is the B200 hardware limit]. Use the completed GPU job's compiler/loader readings, excluding any driver reservation from the shared count. This checks for unintended cross-warp reduction/staging and pressure that causes local-memory spill. A miss falsifies the corresponding lowering and sends diagnosis to D0.2 ownership, then D0.3 live ranges.
- **Closure** — Apply the shared four-state checklist below. The topology predicates are accepted at M0 only. Close with the DPS signature and resource topology frozen. There is no absolute timing requirement at this gate.

### M1 — Preserve wide access with the fixed row decomposition

The two experiments isolate alignment proof from mask placement. Both preserve the full-row reduction, launch topology and precision from M0. Deliver D1.1 with the change summary “Preserve packed access alignment” and D1.2 with “Price the full-interior memory path.”

### D1.1 Recover the packed access form

- **Action** — At fixed ownership, compare the default compiler proof with explicit alignment and contiguity facts for the packed access, specializing only on properties that hold for the actual addresses.
- **Purpose** — Recover the wide loads/stores implied by the source's column-first packing if plain Triton lowers them to narrower operations.
- **Trigger condition** — After M0, when a compiler artifact shows scalar or narrow memory instructions for aligned buffers or the bulk tier is slow with unchanged launch geometry. Compare default proof with proven 16-byte alignment of the independent input, weight and output addresses and the unit-stride channel packs [ESTIMATE, eight BF16 values per 16-byte access]. Preserve an offset-safe path.
- **Cost** — Alignment dispatch can create an extra compiled variant. Wide operations can add live values. Retain the accepted choice if the alternative fails correctness, changes no relevant widths or shows no paired device gain beyond noise. When eligible, select the faster proven access form using the affected tiers and validate the full group.
- **Depends on** — ⇐ D0.2, D0.3, D0.4 | ⇒ D1.2
- **Expressibility** — [EXPR: A=tl.multiple_of, tl.max_contiguous | B=tl.reshape, tl.permute with a contiguous inner pack | C=−]. The job records the compiled specialization and its access widths. A versus B compares the observed memory instruction widths in an artifact extracted by the probe plus the paired CUPTI time. The mask and arithmetic stay fixed. C is unresolved pending evidence on A and B.

### D1.2 Price the full-interior memory path for partial batches

- **Action** — With D1.1 held fixed, compare the source's launch-wide row mask with a same-launch full-tile branch for the interior and the same row predicate on the final tile.
- **Purpose** — Extend the source's full-tile access form to the interior of a partial batch if launch-wide predication costs more than the program-uniform branch.
- **Trigger condition** — Run when the group contains a partial row tile and its masked form retains instructions or predicates that the full form avoids. Candidate domain is the two mask placements above. Keep the full-batch specialization as in D0.4.
- **Cost** — The branch introduces control and can increase code size or register pressure. Time both forms on the partial workloads with the same launch geometry and aligned/offset-correct behavior. Keep the branch only for a paired gain beyond noise that survives full-group validation. Keep the original mask if the branch adds instructions without improving device time.
- **Depends on** — ⇐ D0.4, D1.1
- **Expressibility** — [EXPR: A=tl.load(mask=..., other=0), tl.store(mask=...) | B=tl.load, tl.store on the program-uniform full path with a masked tail | C=−]. In the job print each used specialization and extract the full and tail path predicates from the candidate's compiled artifact. Include a partial-tail guard probe and the paired CUPTI result. C is unresolved pending evidence on A and B.

### M1 Gate

- **Correctness** — Full-group board correctness PASS and valid device samples for every frozen workload.
- **Mechanism-verification line** — The job identifies the accepted D1.1/D1.2 settings and verifies their actual load/store width and predicate form against the compiled artifacts. For naturally aligned streaming variants, expect an activation load and output store of at least 16 bytes each per compiled full-tile path (D0.2/D0.4/D1.1) [ESTIMATE, one aligned group of eight BF16 values fits the hardware's 16-byte vector, and the frozen lane packing contains at least one such group]. Check the width in the job's independently extracted compiled code with an audited `PROBE PASS`, as well as masked-tail output guards when the tail variant changes. If a timed winner misses the width expectation, attribute the gain before closure and rule on the mechanism explicitly. Record comparative evidence for the selected mask form. The job uses artifacts from its own compilation and no harness SASS census.
- **Performance ladder** — The health checkpoint is full-group device geomean at or below **0.007630718620647171 ms** [MEASURED, board T_b in `arch_baseline.json`, job ID unavailable]. It catches failure to reach scoring-baseline parity and admits candidates that still trail the product incumbent. Close on the configured §0 device threshold, **0.0011047816 ms** [ESTIMATE, ARCH_REF divided by the approximately 6.90699 effective throughput ratio implicit in the frozen task threshold]. The reference/library delta and official SOL score remain separate metrics.
- **Closure** — Apply the four-state checklist. If the bounded candidates leave a residual, give meta the per-workload timing, artifact readouts and failed line. If the source form lost a complete lever sweep while the performance line still misses, meta opens a joint verdict probe for the coupled mechanism before changing M0. M1 gives a final ruling on every deferred line.

**Four-state checklist for both gates**

- **PASS** — One line per predicate, `PASS: <mechanism> [MEASURED, job N] <reading>`. Each probe verdict comes from observed job output.
- **N/A** — Remove a line only if workload-structural inapplicability first surfaces at runtime.
- **DEFERRED** — Requires measured same-envelope reference reachability, measured local nonresponse with a mechanism explanation, and a named receiver whose planned change controls the metric. Carry the line as mandatory and falsify the hypothesis at the receiver if the reading stays flat after its change. Renew all evidence at each hop. Correctness, structural completion and a metric with an effective local lever are rigid.
- **INFEASIBLE** — Compare the candidate and reference metric by metric and provide the reachability counter-proof in §6. The final gate closes or gives this final ruling on any outstanding line. If timing passes while a mechanism misses, re-attribute the timing gain before the mechanism's ruling.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| — | No student evidence to harvest for v1 | — | — |

## 5. Global correctness / performance gate

All frozen workload rows must pass the board evaluator. The per-element error bound is absolute error ≤ 0.01 + 0.01 × absolute reference value. The matched fraction is at least 0.99. Output must pass finite/sanity checks, including the evaluator's rejection of an all-zero candidate for a nonzero reference. These constants are from `SOL_TOLERANCE_DEFAULTS` in `eval/leaderboard.py` [ESTIMATE, evaluator thresholds, not measurements]. This card has no workload overrides.

Use the supplied output buffer. Diagnose numerical failures by checking row/weight axes, FP32 promotion before squaring, epsilon inside rsqrt, weight multiplication after normalization, and valid tail writes. Smoke all shapes and use focused checks for zero rows, signed or zero weights, small-magnitude inputs, and legal offset allocations when changing alignment/masks.

Time one complete DPS call using the locked B200 native evaluator and compare candidate/control in the same window and under the same conditions. Use full-group medians and geomean for the gate. For attribution, examine the small and bulk groups separately and retain all per-workload results. Record official SOL using the evaluator's T_b and T_SOL for each workload. Report device competitiveness as library device time divided by candidate device time, separately from ARCH_REF equivalence. Track end-to-end time and timer advisories separately.

| Advisory symptom | Diagnosis order |
|---|---|
| Small rows slow while bulk is healthy | Verify one launch and tier/grid selection, then inspect reduction dependency and packing. Compare per-workload CUPTI with the incumbent. |
| Bulk rows slow at the same grid | Check actual access width, legal pointer alignment and spills, then compare the partial and full forms. A bandwidth calculation using compulsory bytes is a check on scale, not a DRAM counter. |
| Partial shapes alone slow or incorrect | Verify the full/partial dispatch and final-row guard first, then inspect lost vectorization and price D1.2. |
| Barrier or shared exchange appears in the compiler/probe evidence | Check row ownership and cross-warp lowering before tuning arithmetic. No async consumer waits are expected in this design. |

## 6. Rules

- **Delivery** — Sub-decisions have a compile and local probe self-check before green. The driver records those build rounds as NEUTRAL. Mount any launch-risk changes separately with a whole-machine smoke after each. Submit each closing gate in its own row, with no code changes in that row. After green, `[CLOSES: M<k>-gate]` can file a separate gate row using that delivery's KEEP reading. Notes-only gate rows reuse the last KEEP of the same tree where available.
- **Measurements and bundles** — Measure each post-green delivery once. Respect the committed wall-time watermark, treating differences within about ±1% as noise [ESTIMATE, template A.6 noise policy]. Outside the declared companion exemption, revert clear regressions. Inside a split companion group, declare the part and shared register/layout/synchronization budget, with coarse hygiene (compile and correctness PASS) post-green. Join bundled IDs with `+`, record one reading and attribute REVERT only to that composite. Unbundle before retrying unless the precondition changed.
- **Build failure path** — If the same bundle FAILs whole-machine twice in a row, unbundle and isolate the suspect with a smoke. Only in response to those failures may the student use a narrower grounded access form temporarily to debug first green. Log the divergence with `[PLACEHOLDER: D<x>.<y> → real form]`, restore the real form and log `[RESTORED: D<x>.<y>]` before submitting the closing gate. The ledger must be empty at closure.
- **Sources and L0** — Read the supplied ORACLE, local `prior/`, the card and allowed reference paths in `loop.toml`, and the target tree `hw_kb/triton/sm100/`. Reuse licensed local implementations where permission is established. The prior manifest marks the seed's license unknown, so use its mechanism and evidence unless permission to copy the code is confirmed. Public material may inform the design. Do not copy online code into the milestone, KB or a probe. Describe mechanisms in original words and require GPU certification for KB claims. Keep the kernel implementation body out of the milestone. Reject copied online code, implementation bodies in the milestone, unsupported source attributions, and changes to the evaluator.
- **Evidence hygiene** — [MEASURED] records reference or observed job facts with provenance. [ESTIMATE] records analysis, source-derived expectations or modeled limits and states its basis. For variant evidence print the actual compiled API/setting in a job and inspect that axis. Use a certified probe for a lower-level surface. Declare a toolchain limit only after both rungs are measured as unavailable.
- **INFEASIBLE** — After measured attempts and a metric-by-metric counter-proof, only meta diagnosis `cause_class: INFEASIBLE` can stop on this verdict. The driver requires BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, policy acceptance rule]. OPEN reachability or a measured reference meeting the line within the same resources defeats the counter-proof. The last gate must resolve all deferred lines.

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

**Definition and dispatch.** H = 128 and epsilon = 1e-6 are definition constants, and BF16 uses 2 bytes per element. The following parameters are transcribed from ORACLE lines 19–27 and 45–62 [ESTIMATE labeling for expected student conformance, source values as written]. Grid X is the ceiling of N divided by rows per CTA. Block X is warps × 32 lanes. The source specifies neither a `num_stages` override nor a staged loop. No stage-count sweep applies. Channels are the minor axis and warps are distributed along rows.

| Batch N | Rows per CTA | `num_warps` | Contiguous channels per lane | Lanes per row | Row groups per warp |
|---|---:|---:|---:|---:|---:|
| 1–512 | 4 | 2 | 16 | 8 | 4 |
| 513–4,096 | 8 | 4 | 16 | 8 | 4 |
| 4,097–131,072 | 32 | 2 | 8 | 16 | 2 |
| >131,072 | 16 | 4 | 8 | 16 | 2 |

**Frozen shapes and M0 launch predicates.** N is transcribed from `eval/leaderboard/problem.json`. Grid and block X, and the tail extent, are [ESTIMATE] from the source tier arithmetic. Grid and block Y and Z are 1 in every row [ESTIMATE, the source uses a one-dimensional launch].

| Workload | N | Grid X | Block X | Rows in partial tile |
|---|---:|---:|---:|---:|
| wl0 | 192 | 48 | 64 | — |
| wl1 | 24 | 6 | 64 | — |
| wl2 | 32 | 8 | 64 | — |
| wl3 | 4 | 1 | 64 | — |
| wl4 | 1,088 | 136 | 128 | — |
| wl5 | 136 | 34 | 64 | — |
| wl6 | 2,528 | 316 | 128 | — |
| wl7 | 316 | 79 | 64 | — |
| wl8 | 520,128 | 32,508 | 128 | — |
| wl9 | 65,016 | 2,032 | 64 | 24 |
| wl10 | 396,256 | 24,766 | 128 | — |
| wl11 | 49,532 | 1,548 | 64 | 28 |
| wl12 | 2,048 | 256 | 128 | — |
| wl13 | 256 | 64 | 64 | — |

**Live-set account.** [ESTIMATE] Let R be rows per CTA, W the warps, G the row groups per warp and V the channel pack. Per lane there are at most q = ceil(R/(W×G)) row slots, or 1/1/8/2 across the four tiers. Segment A carries at most q×V activation words and V weight words, or 32/32/72/24 FP32 non-accumulator payload words across the tiers. Allow at most another q×V square temporary words before reduction, giving payload caps of 48/48/136/40 words before address and compiler temporaries; q reduced FP32 row scalars then replace the square payload. Segment B retains activation and weight plus those q scalars until their last use and consumes result fragments at the BF16 cast. This is a logical payload account, with compiler allocation and spills checked in the gate.

**Traffic and residency account.** [ESTIMATE] Compulsory traffic including output writeback is 512N + 256 bytes. Each CTA logically reads one 256-byte weight vector. With G_cta programs, activation plus weight demand before cache reuse is 256(N + G_cta) read bytes, versus the compulsory 256(N + 1). At roughly 4H ordinary FP32 operations per row plus one reciprocal square root, intensity is about 1 FLOP/byte against an advertised ridge of about 9.4 FLOP/byte (75 TFLOP/s ÷ 8 TB/s). The largest case streams about 266.3 MB including output against about 126 MB B200 L2. This gives a bulk full-writeback bandwidth scale of about 33.3 µs at the advertised peak, which is advisory and excludes cache effects at the measured boundary. Each activation row belongs to exactly one CTA and each output row is written once. The only cross-CTA reuse is the 256-byte weight vector, which fits easily. The streaming case has little activation read amplification to remove by reordering and the small cases are sensitive to launch and CTA coverage. Inter-CTA residency is not load-bearing and there is no residency hard line. [B200 memory hierarchy](https://cvw.cac.cornell.edu/gpu-architecture/gpu-memory/memory_levels)
