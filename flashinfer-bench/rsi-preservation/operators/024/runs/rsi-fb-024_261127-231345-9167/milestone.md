# BF16 RMSNorm milestone

## 0. Problem statement and target

- **Scope** — Root mean square normalization of each hidden-state row, with a shared learned weight vector and a preallocated output. The fixed benchmark workloads and layouts are in the Worked Example.
- **Reference and judge** — The SOL-ExecBench board scoring baseline is `T_b`. The card’s eager FP32 definition is the numerical reference. Use `eval/bench.py` and the frozen `eval/leaderboard/problem.json`. The diagnostic profiler entry is `eval/ncu_run.py`. This run has no reference NCU signature.
- **Timing boundary** — Use the geometric mean over the full group on the card’s per-call CUPTI device kernel span. The board `T_b` geometric mean is **0.009170267872262413 ms** [MEASURED, B200, `arch_baseline.json`]. The configured RSI stop threshold below is approximately **0.1323×** that baseline [ESTIMATE, rounded ratio of the configured threshold to `T_b`]. Official SOL and the RSI device threshold are separate acceptance criteria.
- **Official comparison** — The public B200 SOL leader is **0.834024** [MEASURED, `prior/B200_CAMPAIGN.json`]. Submission **106629** scored **0.677491** with full coverage [MEASURED, official B200]. Use that source as the seed.
- **Hardware** — Evaluate official SOL on B200 CC 10.0 (SM100/SM100a, 148 SMs), with 8 TB/s nominal HBM bandwidth [ESTIMATE, specification in the B200 target profile]. Use GB300 CC 10.3 (SM103) for correctness, compatibility and diagnostics. Model each operation and dtype at or below the verified B200 capacity normalized to 1.0. This path uses BF16 storage, FP32 arithmetic and a row reduction.
- **Resource envelope** [ESTIMATE, B200 design ceilings from `prior/HARDWARE.md`] — At most 48 KiB default or 227 KiB opt-in shared memory per CTA and 228 KiB total per SM. Count all allocations and resident CTAs. At most 65,536 registers, 64 warps, 2,048 threads and 32 CTAs per SM, with caps of 255 registers per thread and 1,024 threads per CTA. The portable cluster cap is 8 CTAs, with 16 available only with explicit SM100 support and opt-in. TMEM is capped at 512 columns (256 KiB) per SM, subject to allocation granularity. HBM is capped at 180,000,000,000 bytes including harness and native allocations, with runtime headroom. For any SM-scaled grid, split count or workspace, clamp the queried SM count by `FK_TARGET_SMS` when present (148 locally). Derive device capabilities at runtime and check the compiled footprint against these limits.

target_ms: 0.0012134203  
target_window: device

## 1. Problem contract (Math Spec)

- **ABI** — `run(hidden_states, weight, output)` writes the full result into the caller’s output. `hidden_states` and `output` are BF16 matrices of shape `(B, H)`; `weight` is a BF16 vector of shape `(H,)`, shared across rows. Strides are expressed in elements. Inputs are read-only.
- **Definition** — For row i, let `m_i = mean_j(float32(hidden_states[i, j])²)`. The output element is the BF16 rounding of `(float32(hidden_states[i, j]) / sqrt(m_i + ε)) · float32(weight[j])`, with FP32 arithmetic through the scaling and the card’s fixed ε. See the Worked Example for ε and the frozen shapes.

## 2. Decision DAG + phase order

| Phase | Delivery order | Reference |
| --- | --- | --- |
| M0 | `D0.1` → `D0.2` → standalone `M0-gate` | The checked-out seed matches submission 106629’s SHA-256 in `prior/B200_CAMPAIGN.json`. Use its GB300 launch signatures and its SM100 and SM103 disassembly in the Worked Example as the mechanism references. |

M0 establishes the coverage baseline for later, independently adjudicated B200 speed trials. Preserve the seed as the strongest confirmed full-coverage artifact.

## 3. Decision details

### D0.1 — Certify the seed dispatch and singleton launch

- **Action** — Register the checked-out Triton dispatch as the runnable DPS foundation and certify the singleton through the real card entry point.
- **Purpose** — Supply the missing first runnable decision and isolate launch failures before timing or changing the seed’s dispatch. Submission 106629 is the coverage anchor [MEASURED, official B200 SOL 0.677491]. Submission 106672 is the latest completed and highest-scoring incomplete trial [MEASURED, official B200 SOL 0.574485]. Its singleton returned `RUNTIME_ERROR`, so launch and synchronize that workload independently and compare its output against the card judge. The failed trial’s source and error detail are unavailable, leaving its crash mechanism unverified.
- **Trigger condition** — The ledger has no accepted foundation. Dispatch by actual batch size, contiguity, pointer alignment and runtime architecture as specified in the Worked Example. For the singleton, generate inputs and allocate the DPS output from its card workload, log shape, stride and pointer alignment for all operands, then synchronize the launch and apply the workload’s correctness judge. Repeat on the card’s shifted timed layout. If the seed passes, record the decision with the probe evidence on the existing source.
- **Cost** — Each row-shard CTA independently reduces the complete row in FP32 and owns only its output interval. Increasing shard count exchanges redundant activation reads and reduction work for more independent CTAs. The packed path groups rows in a CTA, uses aligned vectors and paired FP32 arithmetic, keeps statistics and epilogue operands CTA-local, and masks stores for a partial final group. Every dispatch completes in one launch [MEASURED, seed probe]. Compiler-owned intra-CTA reduction scratch is the only shared-memory use, with no explicit staging buffers, cross-kernel intermediate ABI, MMA consumption path, TMEM, persistent scheduling or native workspace. Verify that compiled resources fit the B200 envelope.
- **Depends on** — None.
- [VERIFY: correctness] Certify the dispatch with the synchronized GPU probe and the card’s output comparison. [SYNC: none] Single CTA-local reduction per output partition. [GATHER: none] Affine tensor addressing. [PHASE: none] No consumer warpgroup pipeline.

### D0.2 — Certify the seed’s issue order and live-set budgets

- **Action** — Complete D0.1’s M0 topology contract by certifying the issue order and the corresponding non-accumulator register cap for each segment of the seed’s dispatch paths.
- **Purpose** — Make the load overlap and register residency of submission 106629 (SOL 0.677491, 7/7 [MEASURED, official B200]) reproducible before pricing B200 scheduling changes. In particular, account for the values that overlap the CTA reduction on the singleton path that submission 106672 missed [MEASURED, official B200].
- **Trigger condition** — After D0.1 certifies the seed dispatch, replay the real DPS entry on the card and representative fallbacks in the Worked Example. Disassemble the launched GB300 cubins and the same specializations compiled for SM100. Use the observed segments below and the corresponding cap for each specialization and target.
- **Cost** — Row paths carry only the output shard’s activation into the epilogue, while packed CTAs carry widened activation pairs across the reduction and load weight later. Warp partials and the row sum use compiler-owned CTA shared memory. The measured scalar-store fallbacks marked in the Worked Example also use compiler-owned shared memory for a BF16 output layout exchange. Every intermediate stays within its CTA.
- **Depends on** — ⇐ D0.1.

| Path | Segment | Issue order and values allowed to coexist [MEASURED, seed disassembly] |
| --- | --- | --- |
| Row, including fallback | Load and local accumulation | Load the activation, then form the FP32 square partials. Keep the output shard’s activation and addressing live with the reduction operands. Reduction-only activation fragments die by the warp fold. A scalar-weight fallback can start loading weights during this segment. |
| Row, including fallback | CTA reduction | Weight issue overlaps the warp shuffle fold and finishes before the first shared publication. Keep the output activation and issued weights with the reduction and its scratch addressing. Warp partials publish to shared memory, the CTA synchronizes, the designated lanes combine and publish the row sum, and the CTA synchronizes again before reading that sum. Both waits are for the current CTA’s current row. |
| Row, including fallback | Epilogue | Form the inverse RMS from the row sum, then scale by it and by the weight before BF16 conversion and output store. Operand preparation may straddle inverse RMS. Keep the output activation, weight, scale, output fragments and addresses live as needed. Where scalar stores require the measured layout exchange, publish the converted BF16 payload with vector shared stores, synchronize and read it with matrix shared loads before writing global output. |
| Packed, full or partial tile | Load and local accumulation | Issue the packed activation load before the paired FP32 square chains. Keep the widened activation for the epilogue with the square partials and addressing. The partial tile clamps the input row and retains the original row index for the output guard. |
| Packed, full or partial tile | CTA reduction | Combine the square chains to a scalar per lane and fold within the warp. Share the warp partials and then the row sum with the same two publication and synchronization steps, independently for each current row. Activation pairs and addressing remain live across those steps. The weight load issues in the epilogue. |
| Packed, full or partial tile | Epilogue | Form the inverse RMS and issue activation scaling before the packed weight load. Scaled activation pairs coexist with incoming weights, converted output words and addresses. The partial tile retains the output guard and suppresses invalid row stores. |

- **Lifetime and spill ruling** — Retire upstream FP32 output values at BF16 conversion. If a cap is exceeded, check for retained reduction-only fragments or FP32 copies of converted output first, then shorten addressing and conversion temporaries within the same segment. If the cap is still exceeded or local-memory spills remain, report the path and segment and leave the probe open.
- **Mechanism-verification line** [VERIFY: correctness] — Obtain a probe PASS backed by synchronized launches and matching card outputs, parsed segment peaks within the Worked Example caps for each target, zero reported GPU spills, and cubins free of local-memory load/store instructions [MEASURED, seed probe and compiled cubins]. In the probe report, compare the relative load, reduction and epilogue order against the table using the disassembly and record the observed shared-memory exchange. For an unlisted fallback specialization, replay it on the same seed and derive its cap with the same counting rule before ruling on that specialization. [SYNC: none] CTA-local folds and layout exchange. [GATHER: none] Affine tensor addressing. [PHASE: none] No consumer warpgroup pipeline.

### M0 Gate — `M0-gate`

- [ ] **Entry smoke certificate** — On the delivery tree, obtain a passing whole-machine GPU smoke probe over the complete card group. Lower, launch and synchronize the real DPS entry at every workload shape, covering both dispatch paths and both packed-path tail cases. Record per-workload completion and `PROBE PASS max_diff=n/a` for the launch-only check.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — Use the GPU probe to compare each synchronized call’s selected kernel, grid and block geometry against the measured seed signatures in the Worked Example. Require exact dispatch and launch geometry parity and one kernel launch per call [MEASURED, seed probe]. In particular the singleton must take the row-shard path on both its ordinary and shifted layouts. Verify the compiled resource ceilings and confirm singleton numeric PASS with the card judge. A mismatched path, missing launch or extra kernel leaves the mechanism line open even if the numerics pass.
- [ ] **Segment budget conformance** [VERIFY: correctness] — Require the D0.2 probe PASS on the delivery tree, with each observed segment within its target-specific non-accumulator cap and zero spills [MEASURED, seed probe and disassembly]. Attach the issue-order transcription as probe report evidence.
- [ ] **Whole-group correctness** [VERIFY: correctness] — Submit the standalone gate row and require the unmodified board judge to PASS every workload. Record the full-group device reading against `T_b`. M0 closes on smoke, architecture conformance and correctness.
- **Four-state ruling** — Record PASS with measured evidence when a line meets its predicate. Use N/A only when runtime evidence shows structural inapplicability and remove that line. DEFERRED requires measured same-envelope reference reachability, measured non-response of local levers with an explanation, and a named receiving milestone. Correctness and structural completion must be settled here. The last structural gate must close any deferred line or rule it INFEASIBLE using the Rules below.

## 4. Known dead ends

| Decision | Evidence | Retry condition |
| --- | --- | --- |
| None recorded | The run exhausted before its first evaluated student commit. The separate official singleton failure motivates the diagnostic in M0. | Reproduce a failure before attributing it to a mechanism. |

## 5. Global correctness / performance gate

- **Correctness** — Use the card’s SOL-ExecBench per-workload tolerances, finite-value, shape, dtype and integrity checks. For the supplied workloads the defaults are `max_atol = 0.01`, `max_rtol = 0.01`, and `required_matched_ratio = 0.99` [MEASURED, frozen judge settings in `eval/leaderboard.py`]. An element matches when its absolute error is at most `max_atol + max_rtol × abs(reference)`. Require PASS for every workload and all judge rounds.
- **Performance** — Retain the frozen cold-L2 timing protocol and compare the full-group device geometric mean to the board `T_b` in §0. Use official B200 results and complete timed coverage to compare and promote later candidates. GB300 evidence establishes correctness, compatibility and mechanism conformance.

## 6. Rules

- **Delivery granularity** — Respect the decision graph. Keep the gate row separate from implementation. Build-phase commits are NEUTRAL pending the gate and use narrow build self-checks. Freeze the DPS signature and resource topology after M0. Later trials require declared decisions and independent attribution.
- **Measurement and regression** — Record one attributed reading per evaluated commit and mark its provenance [MEASURED] or [ESTIMATE]. The build-phase NEUTRAL exception applies before the first correctness PASS. Revert clear regressions beyond noise. Declared companion groups settle the performance account at the group’s end. Judge promotion by official B200 score with full coverage.
- **Bundle ledger and failure handling** — Join bundled decision IDs with `+` and record the shared knobs and resources. Attribute a REVERT to the bundle and retry in smaller groups unless its precondition changed. Smoke-test each newly mounted high-risk runtime mechanism separately. If the same bundle FAILs twice in a row, unbundle it and use temporary conservative forms as needed, with the driver’s placeholder and restoration records. Restore the real decisions and clear placeholders before gate acceptance.
- **L0 and provenance** — Read the current workspace’s `kernel.py`, card and harness files, this milestone, `hw_kb/`, installed Triton sources and supplied `prior/` material. Follow the prior source’s license for code reuse. The oracle, equivalent upstream implementation paths named by the card and other Git branches are outside the student’s read boundary. Public research can inform mechanisms in your own words. Copied online code, implementation bodies in the milestone and harness edits invalidate the delivery.
- **INFEASIBLE** — Compare the failing metrics to the same-envelope reference individually. Stop only through a meta diagnosis with `cause_class: INFEASIBLE`, reachability BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, policy threshold]. A same-envelope reference that meets the line establishes reachability.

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

- **Shape and layout** [MEASURED, frozen card and GB300 seed probe] — `H = 2048` and `ε = 1e-6`. The singleton is `wl1` (`b8b3dda7-8959-4a11-bd6a-59863bc6fffc`), the workload that returned `RUNTIME_ERROR` in official submission 106672. BF16 input and output are `(1, 2048)` with element strides `(2048, 1)`. BF16 weight is `(2048,)` with stride `(1,)`. The ordinary and sampled shifted card pointers for all three tensors were 256-byte aligned. The card’s timing allocator shifts in multiples of 256 bytes. Record actual addresses modulo the alignment when replaying the workload.
- **Seed dispatch and starting settings** [MEASURED, source matched to submission 106629 and GB300 probe] — For contiguous tensors use the row-shard path with 4 shards and 8 warps for `B ≤ 6`, 4 shards and 4 warps for `6 < B ≤ 34`, and 2 shards and 4 warps for `34 < B ≤ 79`. The shard width is `H / shards`. For `B > 79`, use the packed path only with contiguous tensors, all three pointers aligned to 32 bytes and a runtime architecture supported by the seed (capability major at least 10). Start with 2 rows per CTA, 8 warps and 32-byte vectors, and guard the output of an incomplete final CTA. Other layouts or ineligible packed cases use the stride-aware row path with 1 shard and 4 warps. Empty batches return without launching. Both branches start with 1 compiler stage and FP fusion disabled.
- **Launch signatures** [MEASURED, GB300 seed check] — Each workload below completed its listed single launch and passed the card’s correctness judge. The singleton’s repeated shifted launches also passed. `T_b` entries are the same workloads’ official device baseline [MEASURED, board values in `eval/leaderboard/problem.json`].

| Workload | Batch size B | Seed path | Grid | Threads per CTA | B200 T_b (ms) |
| --- | ---: | --- | --- | ---: | ---: |
| wl0 | 6 | Row-shard | (6, 4) | 256 | 0.005184 |
| wl1 | 1 | Row-shard | (1, 4) | 256 | 0.006272 |
| wl2 | 34 | Row-shard | (34, 4) | 128 | 0.0051045 |
| wl3 | 79 | Row-shard | (79, 2) | 128 | 0.005088 |
| wl4 | 16254 | Packed, full tiles | (8127,) | 256 | 0.0401125 |
| wl5 | 12383 | Packed, partial final tile | (6192,) | 256 | 0.03184 |
| wl6 | 64 | Row-shard | (64, 2) | 128 | 0.0050565 |

- **Segment budget evidence** [MEASURED, submission 106629 seed compiled with Triton 3.6.0 and disassembled with CUDA 13.1 `nvdisasm -lrm narrow`] — All seven workloads passed the card judge on GB300 across its ten rounds. The shifted singleton and representative fallbacks below also passed their synchronized diagnostic comparisons. The SM100a cubins were compiled offline from the same JIT specializations for compatibility and static analysis. The empty batch completed without a launch and has no register segments.
- **Counting rule** — The load segment ends before the first warp shuffle. The CTA reduction runs from that shuffle through the final shared read of the row sum. The epilogue follows, including any output layout exchange. Take the maximum live 32-bit GPR word count over each segment, discounting one proven live square-sum word during accumulation and each register-resident reduction interval. For paired accumulation discount the two words of each live chain, including the merged pair until its scalar collapse. Charge all remaining GPRs, including shuffle temporaries, activation and weight conversions, inverse RMS and addressing, to the cap. Predicate and uniform-register banks have separate counts. These conservative caps describe live words and are independent of the compiler’s total register allocation.

| Seed specialization [MEASURED] | SM100a cap, load / CTA reduction / epilogue | SM103a diagnostic cap, same order | Shared bytes per CTA on GB300 |
| --- | ---: | ---: | ---: |
| Row-shard, wl0 and wl1 including shifted singleton | 14 / 10 / 9 | 14 / 10 / 9 | 32 |
| Row-shard, wl2 | 18 / 13 / 12 | 19 / 13 / 13 | 16 |
| Row-shard, wl3 and wl6 | 19 / 21 / 20 | 19 / 21 / 20 | 16 |
| Packed full tile, wl4 | 23 / 26 / 29 | 23 / 26 / 29 | 32 |
| Packed partial final tile, wl5 | 24 / 28 / 30 | 24 / 28 / 30 | 32 |
| Fallback, B = 2, activation and output strides (4099, 2), weight stride 2 | 25 / 41 / 42 | 25 / 41 / 42 | 16 |
| Fallback, B = 2, activation and output strides (2051, 1), weight stride 1, BF16 output exchange | 25 / 31 / 34 | 25 / 31 / 33 | 4096 |
| Fallback, B = 80, contiguous, weight pointer offset by 2 bytes | 36 / 38 / 36 | 34 / 38 / 36 | 16 |
| Fallback, B = 80, contiguous, weight pointer offset by 16 bytes | 25 / 33 / 34 | 25 / 33 / 34 | 16 |
| Fallback, B = 80, contiguous, activation pointer offset by 2 bytes | 23 / 33 / 34 | 23 / 33 / 34 | 16 |
| Fallback, B = 80, contiguous, output pointer offset by 2 bytes, BF16 output exchange | 27 / 31 / 34 | 27 / 31 / 34 | 4096 |
