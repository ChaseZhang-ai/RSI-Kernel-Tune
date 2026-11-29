# rsi-fb-004 milestone

## 0. Problem statement and target

- **Operator and coverage** — Dense FP16 GEMM with a transposed right operand and a destination-passing output. Run the complete workload group in `eval/leaderboard/problem.json`. The fixed workload table is in Worked Example.
- **Reference** — The correctness golden is the definition's `torch.matmul(A, B.T)`. The performance reference is the official SOL-ExecBench `T_b`, archived in `arch_baseline.json`. Use `eval/bench.py --mode all` for the unscoped correctness and device timing gate and `eval/ncu_run.py` for workload-scoped profiling through the runner. `window.toml` fixes the call boundary.
- **Scoring** — [MEASURED] Official B200 `T_b` device geomean is 0.0104775533 ms with the CUPTI kernel-span basis. [ESTIMATE] The existing governor target is 7.9704% of `T_b`, approximately 12.55× faster. Official B200 FlashInfer-track SOL and complete coverage determine the ranking.
- **Starting record** — [MEASURED] The supplied B200 snapshot in `prior/baseline-b200.json` records public leader SOL 0.894803. The starting standalone entry returned 24 of 25 timings and had no verified SOL. Confirm full coverage and any claimed gain on the official B200 runner. [ESTIMATE] The compute-only geomean floor of 0.000027069 ms leaves reachability open.
- **Hardware** — [MEASURED] The B200 run profile uses 148 SMs and locked SM/memory clocks of 1500/3996 MHz. The GB300 job archive confirms CC 10.3 at the same locked clocks. [ESTIMATE] B200 peak model from `target/B200.json` and `src/rsi_kernel_tune/roofline/peaks.toml` uses 2.5 PFLOP/s dense FP16 and 8 TB/s HBM. Grade the runtime-selected SM100/SM100a path. Build the local job for the actual SM103 target and check the exported source for SM100.
- **Resource ceilings** — [ESTIMATE, from the B200 run limits] Budget 48 KiB default/static and 227 KiB opt-in per CTA, 228 KiB total shared memory per SM, 65,536 32-bit registers per SM and 255 per thread, 64 warps and 2,048 threads and 32 CTAs per SM, and 1,024 threads per CTA. TMEM has 512 columns per SM (256 KiB) with target allocation granularity. Use single-CTA work units. Account for simultaneous allocations, including static/dynamic smem, padding and barriers. Budget total HBM at 180,000,000,000 bytes, including judge tensors, allocator usage, any native allocation and runtime headroom.

[ESTIMATE] Configured stop threshold from `student/governor_ledger.jsonl`, in the same window as the reference.
target_ms: 0.0008351028
target_window: device

## 1. Problem contract (Math Spec)

- **Signature** — `run(A, B, C)` writes the result to caller-provided `C` on the active CUDA stream.
- **Inputs** — `A[M,K]` and `B[N,K] are dense row-major FP16 tensors. The contracting K axis is the inner dimension of both.
- **Output** — `C[M,N]` is dense row-major FP16. For each valid pair `(m,n)`, `C[m,n] = sum_k A[m,k] × B[n,k]`, rounded to FP16. The card's golden accounts for permitted floating-point rounding.
- **Invariants** — Preserve inputs and the output allocation. Cover the full reduction and write each valid output, including row tails. Inputs and output pointers can change on every call.

## 2. Decision DAG + phase order

| Phase | Algorithm contract | Hardware architecture | Closing Gate |
|---|---|---|---|
| M0 | D0.1 destination and ownership → D0.2 precision | D0.3 short rows, D0.4 intermediate rows, D0.5 sustained rows → D0.6 staged supply and retirement | M0-gate after all branches are built and smoked |
| M1 | Existing M0 contract | D0.6 → D1.1 sustained-ring handoffs and live ranges | M1-gate |

- D0.3, D0.4 and D0.5 derive from D0.2 and cover disjoint positive row-count regimes. D0.6 derives from D0.5. The path used by any workload is selected by dimensions and covers that workload end to end.
- **Measured reference and measurement scope** — [MEASURED] `arch_baseline.json` supplies the board timing and has an empty NCU record. GB300 job 1795757770 profiles the original small-row dispatch at the card representative. It supplies the launch and tensor-activity anchor for that branch. M0's intermediate and sustained paths use [ESTIMATE] mechanism and resource settings from the in-tree prior and the B200 limits. The first student smoke and mechanism jobs must supply their GPU evidence.
- **Phase boundary** — M0 delivers the runnable foundation. Stage depth and layout modes are starting values for future explicit decisions. M1 prices the recon-guided candidate on the green sustained path.

## 3. Decision details

### M0 — Algorithm contract

### D0.1 Destination-passing launch and tile ownership

- **Action** — Keep `run(A, B, C)` as a dimension-dispatched launch with one GPU kernel per nonempty call, where each output tile has a single CTA owner and no cross-launch intermediate.
- **Purpose** — Preserve the card ABI and avoid a global partial-output merge or a second launch in the device span.
- **Trigger condition** — All official workloads have nonempty output and a dense affine K dimension. For an empty output, return with no launch.
- **Cost** — Each CTA must finish its full reduction. Alignment and row-tail handling are charged to the selected branch. [ESTIMATE] No global intermediate allocation.
- **Depends on** — None.
- **Verification** — [VERIFY: ncu-direct] Per-call `kernel_count` from the workload's activity records. Confirm one launch in the archived short-row profile and prove the contract on the delivered branches.

### D0.2 Accumulation and output precision

- **Action** — Accumulate dot products and any intra-CTA K partials in FP32, then convert once when writing FP16 output.
- **Purpose** — Keep reduction rounding within the card's FP16 output tolerance.
- **Trigger condition** — Every nonempty dot product.
- **Cost** — [ESTIMATE] FP32 partials require four bytes per value. Keep them within the owning CTA until final conversion and end the FP32 live range at conversion.
- **Depends on** — ⇐ D0.1.
- **Verification** — [VERIFY: correctness] All-workload official judge verdict.

### M0 — Hardware architecture

### D0.3 Direct reduction for short rows

- **Action** — Map a CTA to an output column and a small row group, share the weight row across the activation rows in that group, and fold affine K products within the CTA.
- **Purpose** — Fill the grid even with very few activation rows and avoid padding those rows up to a matrix atom.
- **Trigger condition** — Short-row regime in Worked Example, where output-column parallelism provides CTAs even when row parallelism is limited.
- **Cost** — [ESTIMATE] B is reread across row groups. Register-held products are folded locally, and each warp publishes an FP32 partial to CTA scratch for one final intra-CTA reduction. Keep only the current weight slice, the corresponding activation slice and FP32 partials live. If a run spills, shorten operand lifetimes before changing the reduction ownership.
- **Depends on** — ⇐ D0.2.
- **Verification** — [VERIFY: ncu-direct] Match column × row-group grid geometry and the scalar path's `tensor_pct` signature. [SYNC: none] The reduction has a one-off block-wide exchange among peer warps, with no streaming producer/consumer roles. [GATHER: none] [PHASE: none]

### D0.4 Warp MMA for intermediate rows

- **Action** — Use a Triton warp-level FP16 MMA path with disjoint K slices within the CTA, register-held fragments and a single CTA-local reduction of FP32 warp partials before each output tile store.
- **Purpose** — Reuse fragments across more output rows and columns while distributing K work when the output grid is too small for the sustained regime.
- **Trigger condition** — Above the short-row cutoff and below the sustained-row cutoff in Worked Example.
- **Cost** — [ESTIMATE] Partial-reduction scratch scales with warp count and output fragment size. During the K loop keep only the current operand fragments and FP32 accumulator fragments live. Release operand fragments before the exchange and narrow only at the final store. If registers exceed the budget or spill, reduce prefetched fragment lifetime and unroll pressure, then report any remaining budget miss.
- **Depends on** — ⇐ D0.2.
- **Verification** — [VERIFY: ncu-direct] Check the output-tile grid, active tensor work, and spills with a scoped runner profile or GPU probe. [SYNC: none] The warp partials have a one-off block-wide exchange after K is finished. [GATHER: none] [PHASE: none]

### D0.5 Persistent tile ownership for sustained rows

- **Action** — Assign full-output-width row tiles to a persistent CTA grid, with distinct supply, MMA and epilogue roles and a grid capped by the effective target SM count.
- **Purpose** — Reuse staged operands within a tile, keep the row-tail work covered and amortize setup when enough row tiles exist.
- **Trigger condition** — Sustained-row regime in Worked Example. Query the real SM count and clamp a present `FK_TARGET_SMS` override to that count. With the override absent use the real count.
- **Cost** — [ESTIMATE] Each CTA owns its stages and accumulator slots across successive row tiles. Size the launch for one resident CTA per SM at the initial shared-memory budget. Shared memory, TMEM and allocated registers must each fit within the simultaneous-residency limits in §0. No global scratch.
- **Depends on** — ⇐ D0.2.
- **Verification** — [VERIFY: ncu-direct] Check persistent grid size, physical block size and shared-memory metadata against Worked Example. [GATHER: none] [PHASE: none] One MMA consumer role.

### D0.6 Staged operands and accumulator retirement

- **Action** — Pair a shared-memory operand ring with a TMEM FP32 accumulator ring on the sustained-row path, using grouped TMA operand arrivals and the Blackwell asynchronous MMA path in Triton.
- **Purpose** — Overlap supply of later K slices with MMA and drain earlier tiles while the next output tile computes.
- **Trigger condition** — D0.5 tile width and K granularity support a complete operand stage per consumer step within the B200 budget. Start with the prologue lookahead and stage depth in Worked Example. Measure future stage-depth changes only under a new decision. If consumer granularity changes, price it jointly with supply granularity.
- **Cost** — [ESTIMATE] Shared memory holds the paired FP16 operand rings and their synchronization state. TMEM holds the output accumulators. Registers hold descriptors, counters and addresses during supply/MMA, and only the draining strip plus addresses during epilogue. Use the non-accumulator working-set budget in Worked Example. Shorten live ranges and release the upstream FP32 epilogue fragment at conversion before reporting a persistent spill.
- **Depends on** — ⇐ D0.5.
- **Verification** — [VERIFY: ncu-direct] Scope NCU to sustained rows and verify tensor activity and the resource bill. Use a GPU probe for stage and accumulator ownership across wraparound. [SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none]

| Issue segment | Handoff and live-set contract |
|---|---|
| Operand prologue and steady state | [ESTIMATE] Prime the initial lookahead. Before refilling a slot, the producer waits for retirement of the MMA for the previous slice in that slot. The consumer waits for both operands of its current slice. Later slices may arrive while the current slice's MMA is in flight. Only the live operand slices and phase/address state coexist. |
| Accumulator retirement and epilogue | [ESTIMATE] The consumer acquires a slot after the preceding owner tile's epilogue has drained it. The epilogue waits for the current tile's final MMA. It drains a prior output slot while the next tile computes into a distinct slot. Retire the TMEM slot after its read is complete and the upstream register fragment at conversion. |

**Intermediate consumption-path ledger** — No MMA output becomes an operand of a later MMA. The paths below carry input operands or retire partials to the output.

| Shared storage | Writer and access atom | Reader and access atom | Lifetime and basis |
|---|---|---|---|
| Short-row FP32 warp partials | Warp leaders, scalar stores | CTA reducer, scalar or compiler-combined reads | [ESTIMATE] A single exchange after local K reduction. GB300 job 1795757770 measures 64 B static shared memory for the starting representative. |
| Intermediate-row FP32 warp partials | Warp fragments, contiguous vector stores | CTA output owners, contiguous vector reads | [ESTIMATE] One exchange per tile after the last warp MMA. Validate partial layout and final reduction in a GPU probe. |
| Sustained A and B input-stage buffers | Supply role, TMA bulk writes | MMA role, shared-descriptor reads | [ESTIMATE] Each paired slot stays live from input arrival to MMA retirement. Validate with scoped launch evidence and a GPU wraparound probe. |
| Sustained phase and completion state | Supply, MMA and epilogue roles, phase arrivals | Dependent role, phase waits | [ESTIMATE] State lives for the CTA lifetime. Reuse is conditional on the previous consumer releasing the slot. |

### M0 Gate — M0-gate

- [ ] **Whole-machine smoke prerequisite** — Before submitting this gate, obtain `PROBE PASS max_diff=n/a` for the delivered tree through the GPU runner. Call the real destination-passing entry at each card workload shape, synchronize after each call and record which launched variant completed. Exercise the largest workload and both sustained tile regimes. Use real input shapes and output allocations. Value comparisons belong to the gate. The original job-environment preflight covers only the representative launch.
- [ ] **Correctness** [VERIFY: correctness] — The untouched card judge passes every workload and every correctness round. Use §5 for diagnosing tail, layout and rounding failures.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Per-call `kernel_count` equals one and grid ownership matches the chosen branch [ESTIMATE]. [MEASURED, job 1795757770] The short-row reference sample has one kernel per call with the grid and zero `tensor_pct` recorded in Worked Example. The short-row path preserves that footprint. Scope independent activity readings to intermediate and sustained rows and require nonzero tensor activity there [ESTIMATE]. If NCU collection is unavailable, use the returned GPU probe with a launch trace for count and grid and compiled instruction evidence for the tensor family.
- [ ] **Staged mechanism** [VERIFY: ncu-direct] — Check that the ring fits the B200 resource ceiling, reports no spill, and completes the fill/consume/drain contract against a GPU probe that exercises reuse of both ring types [ESTIMATE]. Record sustained-workload `stall_barrier` as attribution evidence against a comparable scoped starting-tree profile when available. The archived short-row `stall_barrier` reading belongs to a different path.
- [ ] **Full timing coverage** — Require a finite, positive device time for every official workload and record the unscoped device geomean. Use the CUPTI kernel-span basis for comparisons with §0's reference and threshold. The M0 closing gate has no absolute latency cutoff.

**Four-state ruling**

| Ruling | Use |
|---|---|
| PASS | Close the line with its measured job or probe evidence. A clean PASS takes one line. |
| DEFERRED | Only for a miss eligible for deferral with measured reference reachability in the same envelope, measured lack of response to the current levers with a mechanism explanation, and a named later gate with the receiving mechanism and its falsification criterion. Each handoff must re-establish all three. |
| INFEASIBLE | At the last gate, resolve every eligible deferred miss by PASS or a metric-by-metric comparison followed by the §6 reachability ruling. |
| N/A | Remove a line only if a runtime finding establishes that it is structurally inapplicable. |

A correct run with a missed mechanism line remains open. Resolve every applicable M0 line here.

### M1 — Sustained-ring conformance on the green tree

### D1.1 Align sustained-ring waits and epilogue lifetimes

- **Action** — A/B the recon-aligned handoffs and epilogue live ranges below against the green sustained path using the existing tile and ring ownership.
- **Purpose** — Keep supply ahead of MMA within the operand ring and let the drain of a completed output tile proceed alongside the next tile's MMA when a CTA owns successive tiles.
- **Trigger condition** — With D0.6 green, compare its two sustained specializations with the workload-scoped recon in Worked Example. Try the [ESTIMATE] candidate if a wait binds to a different delivery, a store gates accumulator reuse, or an epilogue segment exceeds the live-set envelope. Price it on the green tree with the same inputs, launch grid, clock lock and device window. If it requires a different resource topology, report the paired result as a reopen candidate.
- **Cost** — Use the segment caps in Worked Example as [ESTIMATE] design bounds for the candidate and check the B200 allocation envelope and zero spills. End each drained FP32 value's live range at conversion. If over budget, first remove any duplicate FP32 values, then move address generation closer to the stores and reduce how much of the drain fragment coexists in registers. Report a remaining spill or resource miss with the offending segment.
- **Depends on** — ⇐ D0.6.
- **Verification** — [VERIFY: ncu-direct] Profile both sustained specializations and run a GPU correctness probe through both ring wraps on the capped grid in Worked Example. Report the compiled wait targets and segment live-set peaks as evidence.

Here $t$ is a CTA-local output tile ordinal, $s$ is the K-slice ordinal carried continuously across that CTA's output tiles, $S$ is the operand-ring depth, and $A$ is the accumulator-ring depth. The starting-tree relations below are [MEASURED, job 1795762015] from the workload-matched compiled instructions and prior dispatch. The phase follows the generation of the waited-on slot and advances on reuse. Use these relations as the [ESTIMATE] candidate schedule on the green tree.

| Segment | Wait target and overlap | Fragments allowed to coexist |
|---|---|---|
| Supply prologue and refill | Start with free slots. Prefill up to the available operand-ring depth. The first MMA waits for the first paired arrival. For a refill of $s$, the reused slot waits on the MMA completion of $s-S$, an earlier slice that can belong to the previous output tile. Issue both operands of the incoming slice against its shared arrival. Supply can issue later slices during the current MMA. | Operand pairs in shared memory and the current slot phase, counters and descriptor/address state in registers. |
| Accumulator acquire | Before the first MMA of tile $t$, acquire its slot. On reuse, wait on the TMEM read release of $t-A$, the prior owner of that slot. The initial slots are free. | Tile/slot phase and TMEM address state in registers. The current write tile and an older drain may occupy separate TMEM slots. |
| Operand consume and completion | Wait for the paired supply arrival for $s$ in the current consumer step. Signal that operand slot after its entire MMA slice retires. Separately signal tile $t$ complete after its final slice. The consumer can start $t+1$ once its own slot and first operand pair are ready. | The current shared-memory operands and TMEM accumulator, with descriptor, address and phase state in registers. |
| Epilogue ready wait | At the start of draining $t$, wait for the completion signal of $t$'s final MMA. Tile $t+1$ may already be issued into a distinct slot. | Tile, phase and address state. The FP32 output remains in TMEM until the wait and read. |
| Epilogue read and release | Read the completed TMEM fragment and complete all reader warps' loads before releasing $t$'s slot to its next owner, $t+A$. The load and early conversion of $t$ can overlap the MMA of $t+1$. | Loaded FP32 fragment, converted FP16 words as they appear, and address and tail state. |
| Epilogue conversion and store | Continue conversion, address generation, row masking and FP16 destination stores for $t$ after its slot release. These steps can run during the MMA of $t+1$. The final tile drains without a successor. | Unconverted FP32 values, their disjoint converted FP16 values, and store address and tail state. |

### M1 Gate — M1-gate

- [ ] **Correctness** [VERIFY: correctness] — Pass the unscoped official judge. Require a GPU probe verdict on both sustained specializations under the wraparound grid in Worked Example, covering the first and later owners of each reused accumulator slot and the partial last tile.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — At the normal grid, require tensor_pct on each scoped sustained workload to reach [ESTIMATE] at least 90% of the minimum starting-tree reading in Worked Example and require zero local spill sectors. The tolerance allows lowering variation and catches a substantial loss of sustained tensor work. Use the capped correctness probe to exercise cross-tile reuse. If NCU is unavailable, use the returned GPU probe verdict and its compiled resource report, including spill metadata, and report the tensor-activity gap.
- [ ] **Device performance** — Use same-job device timings against the accepted green tree. Keep the candidate only if the scoped target workload improves beyond the measured noise band, the other sustained specialization holds within noise, and the unscoped device geomean holds within noise across the full workload set. Use the unchanged B200 card window and establish official SOL separately.

Apply the four-state ruling above to M1. Resolve every applicable mechanism line before closing the phase.

## 4. Known dead ends

No student trajectory entries. `run.log` shows an iteration-0 stop on the absent milestone. The separate official starting-entry coverage gap is recorded in §0 and Worked Example.

## 5. Global correctness / performance gate

| Check | Contract or diagnostic |
|---|---|
| Official correctness | [ESTIMATE, configured judge values from `eval/leaderboard.py`] Each round must match shape and dtype and meet the finite-output sanity checks. The per-element error bound is `0.01 + 0.01 × abs(reference)`. Each workload and round needs matched ratio at least 0.99. Use the runner's reported verdict. |
| Tail and layout | Check input strides, transpose interpretation, valid-row coverage and final FP16 conversion when the output diff points to partial tiles or permuted columns. |
| Launch and coverage | Check the workload's dispatched branch, output coverage and actual device activities when the timer lacks a workload row. Include the largest row count in every final gate. |
| Resources and spill | Compute the strictest resident-CTA limit from compiled threads, warps, registers, shared memory and TMEM, with target allocation rounding. Check local-memory sectors. Reduce simultaneous fragment lifetimes if spills appear. Check stage padding and barrier overhead if shared memory exceeds the bill. |
| Sustained supply | If tensor activity is absent, check the actual MMA lowering. If barriers dominate or a smoke deadlocks, check the wait targets, initial phase, release ordering and ownership across persistent tiles. |
| Timing and comparison | Use the official card's cold-L2, fresh-input, preallocated-DPS protocol with the existing locked runner. Record the device basis and all workload times before computing the geometric mean. Compare GB300 candidate/starting-tree readings under the same window as directional evidence. Establish verified SOL and leaderboard position on B200. |

## 6. Rules

- **Delivery and ledger** — Respect the DAG. Build substeps can be bundled. Their checks are compile plus local GPU probe, with NEUTRAL ledger rows until whole-operator correctness is green. Submit the gate as its own row. After green, use one reading per changed tree and cite its source. Retain measured wins and revert clear regressions beyond the measured noise floor. For a bundle, join IDs with `+`, state shared budgets and knobs, and attribute a revert to that combination. Unbundle before retrying unless its measured precondition changes.
- **Assembly and recovery** — Smoke each newly mounted high-risk mechanism individually. If the same bundle fails twice in a row, unbundle it and temporarily use a conservative form to isolate the fault. Restore independent items after green one at a time with measurements. Record fallback and restoration with the driver's `[PLACEHOLDER: D<x>.<y> → real form]` and `[RESTORED: D<x>.<y>]` tags. Clear the ledger before closing M0. Freeze the signature and topology at M0 PASS. Tune lever values only under a later explicit decision.
- **Evidence** — Use [MEASURED] with the run or source record for readings and [ESTIMATE] with a basis for predictions, source-derived settings and budget calculations. GPU-certify new hardware-interface recipes under the KB rules.
- **Source boundary** — Read the current tree, the supplied `prior/` and declared references, and the target Triton KB. `prior/SOURCES.json` lists an unknown code licence for the starting reference. Reuse its design and evidence and implement the Triton paths independently. Source reuse requires a permitting licence. Keep other branches and undeclared oracle or sealed paths out of the read set. Reject copied online code and implementation-body transcription into the milestone, the KB or probes. Keep the judge, timing, workload list and runner intact. Use the card judge as the reference.
- **INFEASIBLE** — Compare each missed line with the reference's resource envelope and measurements. The driver stops only through meta's `cause_class: INFEASIBLE` with a BLOCKED reachability counter-proof and [ESTIMATE, policy rule] `floor_opt > 1.20 × target`. The supplied reachability reading is OPEN.

**Tightness rules for performance metric lines**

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

**Fixed official workload table.** [ESTIMATE, card specification] All rows share N = 128, K = 2048 and FP16 inputs/output.

| Workloads | M in workload order |
|---|---|
| wl0–wl8 | 6, 1, 34, 17, 952, 16, 172, 16294, 12251 |
| wl9–wl17 | 64, 63, 2, 93, 4, 289, 5, 25, 8 |
| wl18–wl24 | 492, 14915, 32, 12853, 11006, 8828, 128 |

**Starting settings and B200-safe bounds.** [ESTIMATE] Values are transcribed as architecture settings or derived from them, with `prior/submission.py` as the structural source. The starting CUDA kernels in that file supply the mapping decisions for the short and intermediate regimes. Deliver those regimes in Triton and check lowering on both targets.

| Regime | Initial starting values | Resource and launch checks |
|---|---|---|
| Short, M ≤ 8 | Output-column tile 1, row group 2 except group 1 for M = 2, 8 warps. Grid `(N, ceil(M / row_group))`. | FP32 exchange needs at most 64 B payload. Keep compiled shared memory within 48 KiB, fit allocated registers under the B200 limits and check for zero spill. |
| Intermediate, 8 < M < 2048 | For M ≤ 64 use (tile M, tile N, warps) = (8, 8, 16). For 64 < M ≤ 128 use (16, 8, 16). For 128 < M ≤ 512 use (16, 16, 16). For the remaining rows use (16, 8, 16). Logical MMA atom 16 × 8 × 16, with row padding for the smallest tile. Grid `(ceil(N / tile_N), ceil(M / tile_M))`. | One CTA owns all K partials. Budget at most 16 KiB of total shared memory including exchange and padding. The raw register cap from the SM total is 128 per thread at 512 threads. Apply allocation rounding and enforce zero spills. Reduce fragment lifetimes first if the compiled budget misses. |
| Sustained, 2048 ≤ M ≤ 9216 | (tile M, tile N, tile K) = (64, 128, 128), 4 input stages to start. The grid is `min(effective_sms, ceil(M / tile_M))`. | Operand payload 192 KiB. The two TMEM slots use 128 logical columns total before compiler/target allocation rounding. Estimated 4 epilogue warps plus 1 supply and 1 MMA warp. |
| Sustained, M > 9216 | (tile M, tile N, tile K) = (128, 128, 64), 6 input stages to start. Same grid rule. | Operand payload 192 KiB. The two TMEM slots use 256 logical columns total before allocation rounding. Same roles. |

- [ESTIMATE] For the sustained path prefill a stage when it becomes available, up to the selected ring capacity or remaining reduction slices, whichever comes first. Use a single-CTA layout with 1 K slice per stage, two output slots, and the compiler's legal swizzle for the TMA/MMA descriptor family as a starting mode. Allow up to 208 KiB compiled shared memory per CTA, including padding and slot-state storage, with opt-in. This permits one CTA with the estimated payload per SM. Allow up to 256 physical threads including role padding and keep all rounded allocations within the SM register limits. Budget at most 32 non-accumulator 32-bit words per thread during supply/MMA and at most 64 during drain; these are design budgets, with compiled resource limits and zero spills as acceptance. Check actual TMEM allocation, including rounding, stays within 512 columns per SM for all resident allocations.
- [ESTIMATE] The intermediate path starts with a 16-warp cap for Triton, reducing the starting native kernel's largest block from 1,024 to 512 threads. This doubles the raw per-thread register budget for one CTA and leaves longer per-warp K work. Spills or missing tensor activity falsify this configuration.
- [ESTIMATE] For wl7, the starting sustained layout owns 128 row tiles and launches a 128-CTA grid under the local 148-SM cap. Include the last partial row tile. For wl23, the other sustained layout owns 138 row tiles and runs a 138-CTA grid. To force reuse of a 2-slot accumulator ring, use a probe-only effective cap of 32 SMs on these shapes, yielding at least 4 tiles per CTA. Run the card smoke and timing at the prescribed cap.
- [MEASURED, job 1795757770] On wl0 the GB300 starting kernel used a (128, 3, 1) grid and a (256, 1, 1) block across eight calls. `tensor_pct` was 0, read-spill sectors were 0 and `stall_barrier` ranged from 0.75 to 1.51 warps per issue slot. These are local scoped profile observations, measured outside the official timing gate.
- [MEASURED] `prior/baseline-b200.json` lists wl7 (M = 16294) as “timing activity missing” in the starting B200 submission. The new gate needs 25 valid timing rows. [ESTIMATE] Prioritize coverage first, then short-row launch/reduction overhead and sustained-row tiled supply as the main directional hypotheses. The small branch must preserve one launch with a row-group grid. The mid/large branches must show actual tensor work within the compiled resource bounds. Official comparisons with the public leader remain open.

**D1.1 sustained starting-tree recon.** [MEASURED, job 1795762015] The normal grid assigns one tile to each CTA for both scoped workloads. The supply can initially run ahead by four slices on wl23 and six slices on wl7, with first MMA eligible as soon as its own operands arrive. The output slot reuse distance is two tiles. A 32-CTA probe grid makes each CTA process four or more tiles. Across three locked GB300 NCU launches per workload, tensor_pct was 14.68–15.06% on wl23 and 20.20–20.41% on wl7. Barrier stalls were 7.32–7.60 and 7.49–7.82 warps per issue slot, respectively. Both used 256 threads per CTA and zero local spill sectors. The dynamic shared allocations were 196,852 B and 196,884 B, and the compiled TMEM allocations were 128 and 256 columns. The capped probe passed on both workloads, with bitwise agreement with the nominal grid and every value within the card's elementwise tolerance.

The live-set bill is a [MEASURED, job 1795762015] static reading of the workload-matched compiled loops and wait retry blocks. Numbers are 32-bit vector register words per thread. The non-accumulator column excludes live FP32 values loaded from TMEM and includes FP16 packing and store temporaries. It supplies the [ESTIMATE] per-segment budget for the candidate. Uniform address/control words are listed per warp and charged separately. Each column is a segment maximum.

| Segment | wl23 live GPR / non-accumulator / uniform | wl7 live GPR / non-accumulator / uniform |
|---|---|---|
| Supply prologue and refill | 4 / 4 / 32 | 4 / 4 / 23 |
| Accumulator acquire | 3 / 3 / 9 | 3 / 3 / 16 |
| Operand consume and completion | 4 / 4 / 44 | 4 / 4 / 39 |
| Epilogue ready wait | 8 / 8 / 12 | 8 / 8 / 12 |
| Epilogue read and release | 81 / 20 / 11 | 141 / 14 / 10 |
| Epilogue conversion and store | 88 / 35 / 9 | 141 / 68 / 8 |

- [MEASURED, job 1795762015] The read loads 64 FP32 words per thread on wl23 and 128 on wl7. At the peak non-accumulator point after release, wl23 has 51 unconverted FP32 words and 10 packed FP16 words live. On wl7 that point has 52 packed FP16 words live and the FP32 fragment has ended. The live-set reading measures occupancy of registers across the compiled segments. Dynamic overlap duration on the capped run is unmeasured.
