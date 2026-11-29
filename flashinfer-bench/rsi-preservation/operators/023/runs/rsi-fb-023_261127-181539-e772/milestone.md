# BF16 RMSNorm milestone

## 0. Problem statement and target

- **Scope** — destination-passing RMSNorm over the fixed hidden axis for the full FlashInfer card. The frozen workload axes and starting launch profiles are in Worked Example.
- **Reference and judge** — `arch_baseline.json` records the SOL-ExecBench scoring baseline `T_b`, [MEASURED, frozen B200 board rows] `0.01593172598755206 ms` geometric mean. Use the exact-seed GPU launch capture in Worked Example for mechanism conformance because this run disables NCU. The card entry points are `eval/bench.py` and `eval/leaderboard.py`, with the eager definition in `eval/leaderboard/problem.json` as the correctness judge.
- **Seed and official objective** — retain the shipped `kernel.py`, whose hash matches `prior/SOURCES.json`, `prior/submission.py`, and the best official entry in `prior/B200_CAMPAIGN.json`. [MEASURED, official B200 submission 106230] `0.829062 SOL` with full coverage. [MEASURED, public B200 leader 104773] the campaign objective is `SOL ≥ 0.929768` with full coverage. The official SOL mean and RSI's device-time geometric mean are separate readings.
- **Timing** — frozen single-call CUPTI kernel span with the card's cold-L2 protocol. [ESTIMATE, geometric mean of the frozen SOL timing anchors] the RSI device stop line is `0.0010260893 ms`, or about `0.0644 × T_b`. Record the actual timing basis on every evaluated tree.
- **Hardware** — [ESTIMATE, hardware envelope from `prior/HARDWARE.md` and run policy] official B200 SM100/SM100a, 148 SMs. Local GB300 uses SM103 and the frozen clock runner. Choose the architecture from the queried device. On B300 cap SM-count-dependent scheduling or workspace sizing with `FK_TARGET_SMS`, clamped to the queried count. Without the override, use the queried count.
- **Resource limits** — [ESTIMATE, B200 hardware envelope] 48 KiB default and 227 KiB opt-in total shared memory per CTA, 228 KiB total per SM. Count static, dynamic, padding and replicated buffers. Enforce 65,536 registers per SM, 255 registers per thread, 64 resident warps, 2,048 resident threads, 32 CTAs per SM and 1,024 threads per CTA. Use the strictest allocation-rounded occupancy bound. Use up to 8 CTAs per cluster by default. Wider seed launches require explicit SM100 support and opt-in, with a maximum of 16. The TMEM limit is 512 columns per SM and the HBM cap is 180,000,000,000 bytes including the harness, reference, allocator pools and native allocations. Leave runtime headroom.

target_window: device
target_ms: 0.0010260893

## 1. Problem contract (Math Spec)

| Tensor or parameter | Contract |
|---|---|
| `hidden_states` | BF16 `[B,H]`, with `B` variable and `H` fixed by the card |
| `weight` | BF16 `[H]`, broadcast over rows |
| `output` | BF16 `[B,H]` in the caller-provided destination |
| Entry | `run(hidden_states, weight, output)` on the caller's CUDA stream |
| Epsilon | [ESTIMATE, card definition] `1e-6` |

- For each row `b`, compute `s[b] = rsqrt(mean_h(float32(hidden_states[b,h])²) + epsilon)`. Store `BF16((float32(hidden_states[b,h]) × s[b]) × float32(weight[h]))`. The mean is over valid hidden elements only. Accumulation, normalization and weight multiplication use FP32 before BF16 output conversion.
- Write each valid destination element exactly once. Preserve the seed's supported strided and unaligned route, the empty-batch behavior, and dependency on the current stream's input producers.

## 2. Decision DAG + phase order

| Phase | Goal | Decisions |
|---|---|---|
| M0 | Certify the shipped seed and freeze its fused per-row dataflow and launch families | D0.1 → D0.2 exact-seed schedule and live-set evidence → M0-gate |
| M1 | Evaluate the planned dispatch and launch levers independently against the confirmed seed | D1.1 small-row ownership, then D1.2 small-row placement, then D1.3 large-row packing → M1-gate |

- The M1 order is trial priority. Each hypothesis depends on M0 alone. Keep the seed available for isolated A/B and submit each distinct correct variant through the coordinator on its own commit. Continue with the next hypothesis while official results are pending. Rank variants by full-coverage official B200 results, including per-workload timings for attribution.

## 3. Decision details

### D0.1 Certify the seed foundation

- **Action** — retain the shipped fused, row-local RMSNorm and certify its existing dispatch starting values in Worked Example. [VERIFY: ncu-direct] via the launch probe, with ABI and numerics covered by the correctness judge.
- **Purpose** — establish a runnable baseline with the frozen destination ABI and row-local FP32 reduction, while allowing isolated changes to CTA ownership, cluster placement and independent-row packing within the established launch families.
- **Trigger condition** — the current lineage has no passing M0 gate. Use the seed already present in `kernel.py` and record its delivery and smoke evidence under this decision.
- **Cost** — [ESTIMATE, seed topology] keep the input values owned for writeback register-resident across the row statistic and publish warp partials through CTA-local shared memory where needed. Duplicated output owners each compute the complete row statistic locally. No intermediate crosses CUDA launches or CTA boundaries. MMA-to-MMA consumption-path ledger: none. Data-dependent gather and consumer warpgroup phasing are absent. The native row reduction has one local publish/consume rendezvous per active row owner. The native write side publishes FP32 scalar partials, and the read side collects vectorized FP32 partials. The native dynamic shared allocation is a placement reservation. The Triton route keeps each row's statistic and output within the same CTA and uses compiler-managed exchange space. Record the compiled resource footprint. [SYNC: none] [GATHER: none] [PHASE: none]
- **Depends on** — none (root).

| Topology contract | Seed ruling and cost |
|---|---|
| Kernel boundary and ABI | [ESTIMATE, seed source] one fused launch per nonempty call, direct BF16 destination writes, zero global scratch and zero TMEM. Use CTA-local reductions and affine feeds. |
| Layout and ownership | [ESTIMATE, seed source] an aligned owner uses the full-row or split-output native family, or the exact-width Triton family for packed independent rows. The stride-aware Triton family covers inputs outside aligned dispatch. A split owner retains only its own output span for writeback. The other span's FP32 values expire after the statistic contribution. A full-row owner covers the reduction and writeback in one CTA. |
| Issue order and live set | [ESTIMATE, seed source] row prefetch may precede the programmatic dependency wait on the existing PDL routes. Dependent input reads follow that wait. The reduction keeps the active row's output-owned values and FP32 partials live, with weight values until the epilogue. Neither route carries a row fragment past writeback. Cross-kernel statistics, tensor-MMA stages and an operand pipeline are absent. |
| Resource evidence | [MEASURED, GB300 job 1795799404, exact seed hash] the capture recorded the launch and shared-memory footprint in Worked Example with zero local load/store sectors. Recheck the actual resource use on the delivered tree. Spill or launch mismatches call for resolving the failing route before closure. |

### D0.2 Certify the exact seed schedule and live set

- **Action** — run the byte-identical D0.1 seed on GB300 through the frozen runner and capture SASS from the exact native and Triton cubins used by its completed launches. Cover every distinct dispatch specialization in Worked Example and the strided fallback. Record the probe job, tree and source hash, target architecture, cubin identity, and workload-to-kernel-symbol mapping. [VERIFY: ncu-direct] Use the probe's direct register and local-memory readings for the compiled footprint and its verdict for evidence completion. Keep the SASS transcription in the probe report.
- **Purpose** — close D0.1's schedule and live-set evidence gap before M1. Establish the order of the upstream dependency wait, partial publication and consumption, and destination writeback together with the register cost at each point.
- **Trigger condition** — D0.1's launch evidence exists and the matching binaries have no instruction-order and register-liveness report. [ESTIMATE, seed source] Test the schedule in the table against the compiled paths.
- **Cost** — one evidence delivery on the existing seed. For each applicable segment and kernel path, record the instruction address range, coexisting fragments and peak simultaneously live non-accumulator general-purpose registers in 32-bit words per thread. Trace definitions to last uses along reachable paths and use the maximum over the segment as its cap. Label each observed cap `[MEASURED, GB300 probe job <id>]`. Count live input and weight fragments, address and conversion temporaries, and published or reloaded partial fragments when live. Exclude only the registers carrying active FP32 statistic accumulators at each instruction. Report the compiler's total register allocation and local-memory footprint alongside the caps. A spill or unresolved liveness interval needs a segment-level diagnosis before closure. Apply the B200 resource envelope in §0.
- **Depends on** — ⇐ D0.1.

| Segment | Exact-seed probe evidence |
|---|---|
| Dependency wait and input reads | On PDL routes identify the wait for the upstream input producer, any preceding prefetch or dependent-grid launch signal, and the first input read that consumes the produced data. Name the live address, prefetch and input fragments across the wait. Record the absent wait on non-PDL routes. |
| Reduction and partial publication | Follow the row statistic through the last local contribution into partial publication. Identify the resident output-owned input fragments and the last use of any input span used only for the statistic. Record the publication instruction and its shared-memory access form where present. |
| Partial consumption | Identify the ordering instruction or dependency between publication and the first consuming read or shuffle. Follow the consumed fragments into the completed row statistic and account for their coexistence with the retained inputs and any weight data. Record which paths use a CTA-local exchange and which keep partials in registers. |
| Conversion and writeback | Follow the completed statistic through normalization, BF16 conversion and the destination store. Record coexisting fragments and where their live ranges end, including the last use of the FP32 source of each converted fragment. |

#### M0-gate

- [ ] **Entry** — the current lineage holds a passing whole-machine smoke probe. Lower and complete the real `run` launch for each official shape under the frozen runner, and exercise the strided route as a launch self-check. Synchronize each dispatch and record `PROBE PASS max_diff=n/a` with the job and tree.
- [ ] **Correctness** [VERIFY: correctness] — require the frozen judge to pass all eight card workloads on this tree, including odd tails and the PDL routes. Recheck the coverage achieved by [MEASURED, official B200 submission 106230] and check both locally compiled SM103 and exported SM100 compatibility.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — launch capture in the smoke probe must match the exact-seed grid, block size and shared footprint in Worked Example across the full card. Require one completed kernel per invocation [MEASURED, GB300 job 1795799404]. Check cluster size and PDL launch attributes against the seed dispatch table and check B200 resource and cluster capability limits from §0. Record actual launch geometry and attribute evidence from the probe.
- [ ] **Seed schedule evidence** — require a D0.2 GPU probe verdict of `PROBE PASS max_diff=n/a` on the exact seed before closing M0. The job report must identify the captured launch binaries and substantiate the order, coexisting fragments and measured non-accumulator cap for every applicable segment. A missing dispatch, unresolved order or missing cap fails this check.

### D1.1 Remove the duplicated small-batch row statistic

- **Action** — select the existing full-row ownership family for the selected underfilled split-row shapes, with one CTA owning each complete row, and preserve seed placement and dependency settings on those shapes.
- **Purpose** — reduce the number of complete row reductions per row and shorten the B200 input-load and reduction critical path.
- **Trigger condition** — the seed dispatch assigns multiple output owners to each selected row and each owner calculates the full statistic. Test the target workloads in Worked Example independently of the queued medium-batch ownership trial.
- **Cost** — [ESTIMATE] less duplicate input work and fewer CTAs, at the cost of wider per-CTA reduction fan-in and fewer simultaneously schedulable owners. Use the full-row thread count, shared limit and existing cluster opt-in predicate in Worked Example. The hypothesis is falsified if the ownership probe confirms the expected reduction count and isolated official B200 readings show no benefit on the selected workloads.
- **Depends on** — ⇐ D0.1.

### D1.2 Reduce small-batch placement granularity

- **Action** — tune the cluster size on the selected split-row workload while retaining seed ownership, CTA geometry, arithmetic and shared-memory reservation.
- **Purpose** — test whether smaller placement groups shorten B200 wave dispatch and completion latency for the seed's widest cluster.
- **Trigger condition** — the seed dispatch uses a wide placement group on the selected underfilled workload and the run ledger has no isolated B200 reading for this placement change.
- **Cost** — [ESTIMATE] smaller clusters may improve scheduling flexibility or worsen placement locality. Apply the portable cluster bound and the fixed reservation in Worked Example. The hypothesis is falsified if a probe confirms the requested cluster geometry and official B200 timing on the changed workload fails to improve.
- **Depends on** — ⇐ D0.1.

### D1.3 Tune independent-row packing at large batch

- **Action** — vary the number of independent rows per exact-width Triton CTA while retaining each row's FP32 reduction, exact feature coverage, and tail-masked writeback.
- **Purpose** — reduce per-row CTA dispatch overhead and amortize the weight fetch on B200's large-bandwidth workloads.
- **Trigger condition** — use the large aligned route when the baseline pack already exposes many waves. Check the larger pack first, with the single-row pack as the occupancy control.
- **Cost** — [ESTIMATE] wider packing lowers grid work and ideal weight requests but can reduce resident CTAs and increase live registers. Use the row-pack and block bounds in Worked Example. Require actual compiler resource and spill evidence under §0. Reject the mechanism hypothesis if verified grid changes and spill-free lowering fail to improve isolated official B200 timings on the large workloads.
- **Depends on** — ⇐ D0.1.

#### M1-gate

- [ ] **Correctness** [VERIFY: correctness] — the frozen full-card judge passes on the selected tree. Keep the confirmed B200 seed available while candidates are evaluated.
- [ ] **Mechanism-verification line** — use GPU launch and ownership probes versus the exact-seed readings in Worked Example. For D1.1 check that launched useful CTAs and complete reductions per selected row fall from two to one [ESTIMATE, ownership arithmetic]. For D1.2 check the actual cluster-dimension change while grid and block size match the seed. For D1.3 check grid `ceil(B / rows_per_CTA)`, complete coverage and masked tails. Check compiled resource metadata on every tested tree. Attribute gains only after the relevant mechanism is observed.
- [ ] **Performance** — [MEASURED, frozen board reference] full-card `device_median_ms ≤ 0.01593172598755206 ms` in the device window as a health check. This catches loss of reference parity and allows progress toward the tighter §0 stop line. Record same-window timings per workload. For candidate selection use full-coverage official B200 SOL and per-workload timings against the corresponding B200 base. B300 readings certify correctness and mechanism.

## 4. Known dead ends

The current lineage has no measured student iteration. The following results are from earlier campaign runs.

| Prior evidence | Reuse rule |
|---|---|
| [MEASURED, official B200] prior-run `D0.1+D0.2` bundle in submission 106708 scored 0.813159 with all eight workloads timed, against seed 106230 at 0.829062. The prior student ledger describes a fused Triton conversion with unclustered launches and changed block sizes. | Attribute the loss to the combination. Isolate each new trial and consult recent variants and `prior/B200_CAMPAIGN.json` before repeating a mechanism. |
| `prior/B200_CAMPAIGN.json` records submission 107412 queued for the previously tested medium-batch ownership variant. | Keep the medium workload on the seed path in this milestone's independent trials. |

## 5. Global correctness / performance gate

- **Correctness** — preserve the frozen SOL-ExecBench random inputs, output types, stream and integrity checks. [ESTIMATE, frozen judge settings] finite output, nonzero output for a nonzero reference, and at least `0.99` of elements satisfying `abs(error) ≤ 0.01 + 0.01 × abs(reference)` per official output. The frozen evaluator has authority over the verdict.
- **Signal health** — require full workload coverage, the single-call device timer basis, and the geometric mean over the card. Missing timing activity or a missing workload invalidates the score comparison. Keep the locked clocks and evaluator unchanged.
- **B200 result** — compare each distinct eligible candidate with the preserved official B200 base. Use the best confirmed full-coverage source for the campaign and compare with the public leader listed in §0. Recheck the campaign ledger before scheduling additional work.

## 6. Rules

- **Delivery** — any sub-step granularity is allowed under the DAG. Deliver M1 hypotheses in separate decision commits for attribution. File every gate as its own row. Build sub-steps use compile and probe self-checks and are recorded as `NEUTRAL`. After green, measure every delivery with the frozen evaluator and preserve the performance watermark outside noise. Gate rows may reuse the same tree's existing KEEP reading. For any bundle record the budgets and knobs shared and join the decision IDs with `+`. A bundle result belongs to the bundle.
- **Build failure** — mount a new launch-risk mechanism one at a time with a smoke probe. If the same bundle FAILs twice in a row, unbundle it and temporarily use a conservative form to get first green, then restore independent mechanisms one at a time. Mark the temporary delivery with `[PLACEHOLDER: <id> → <real form>]` and the restoration with `[RESTORED: <id>]`. Clear placeholders before closing a gate.
- **Evidence and allowed sources** — attach `[MEASURED, job/submission]` to observed numbers and `[ESTIMATE]` with a source or derivation to analytic claims. Read the shipped `kernel.py`, frozen card, `prior/`, campaign ledgers, approved Triton hardware KB and permitted public documentation. Oracle or withheld reference implementations and competitor implementation bodies are outside the read set. Use prior implementations subject to their provenance and license. Reject copied online code or any kernel implementation body in the milestone, and keep certification code within the probe/KB rules.
- **Gate ruling** — record clean PASS in one line with measured job evidence. For DEFERRED require measured reachability of the reference within the same resource envelope, measured insensitivity to local levers with a mechanism explanation, and a named later gate with a falsifiable receiving mechanism. Rule the deferred line finally at that gate. Use runtime N/A only to remove a structurally inapplicable line. A mechanism miss blocks whole-gate closure until attributed and ruled.
- **INFEASIBLE** — compare metric by metric against the reference within the same resource envelope. The driver stops through meta's `cause_class: INFEASIBLE` only with a BLOCKED reachability judgment and [ESTIMATE, policy threshold] `floor_opt > 1.20 × target`. Keep applicable gate lines ruled and fix actionable misses within their owning phase.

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

- [ESTIMATE, fixed card inputs and seed source] `H=1536`, BF16 inputs and output, aligned vector path requires contiguous tensors and 16-byte alignment. The aligned native family covers `B ≤ 1024`. The general small split route covers `B ≤ 128` after the two special PDL dispatches shown below. The medium native route packs two full rows per CTA. The large Triton route packs two rows per CTA with three exact 512-element spans per row. The strided route uses one row per CTA with four warps and a masked 2048-element tile. All are seed starting values.
- Workload and timing columns come from `eval/leaderboard/problem.json` [MEASURED, frozen B200 board rows]. Launch and shared-memory columns come from [MEASURED, GB300 job 1795799404, SHA-256 matched to official seed 106230]. Cluster width and PDL columns are [ESTIMATE, seed launch arguments].

| Workload | B | `T_b` ms | `T_SOL` ms | CTA grid × threads | Static + dynamic shared bytes per CTA | Cluster CTAs | PDL |
|---|---:|---:|---:|---:|---:|---:|---|
| wl0 | 7 | 0.0099045 | 0.0004 | 14 × 96 | 192 + 49152 | 7 | off |
| wl1 | 1 | 0.00992 | 0.0004 | 2 × 96 | 192 + 0 | 2 | on |
| wl2 | 32 | 0.009968 | 0.0004 | 32 × 192 | 384 + 49152 | 8 | on |
| wl3 | 18 | 0.009984 | 0.0004 | 36 × 96 | 192 + 49152 | 9 | off |
| wl4 | 539 | 0.014192 | 0.0008 | 270 × 384 | 768 + 49152 | 2 | off |
| wl5 | 14521 | 0.059472 | 0.012 | 7261 × 64 | 0 + 16 | 1 | off |
| wl6 | 11949 | 0.050369 | 0.01 | 5975 × 64 | 0 + 16 | 1 | off |
| wl7 | 64 | 0.0099845 | 0.0005 | 128 × 96 | 192 + 102400 | 16 | off |

| Trial | Scope, expected mechanism and B200-safe bounds |
|---|---|
| D1.1 | [ESTIMATE, ownership and launch arithmetic] `B=7,18` only. Use 192 threads and one CTA per row, vs 96 threads and two CTAs per row in the seed. Preserve cluster widths 7 and 9 with 48 KiB dynamic reservation and PDL off. The native full-row static exchange is 384 B per CTA, so shared memory alone allows at most four resident CTAs per SM. Confirm the runtime cluster limit for width 9. The useful CTA grid falls from `14,36` to `7,18` and remains divisible by the seed cluster widths. At most about 5% and 12% of the 148 B200 SMs, respectively, can receive one CTA from those trial grids. |
| D1.2 | [ESTIMATE, placement arithmetic] `B=64` only. Compare cluster widths 8 and 4 against seed width 16. Keep 128 CTAs × 96 threads and the seed's 100 KiB dynamic plus 192 B static reservation, which caps shared-memory residency at two CTAs per SM. Use opt-in shared memory. PDL stays off. |
| D1.3 | [ESTIMATE, row-pack arithmetic] `B=14521,11949` only. Try 4 rows with 4 warps per CTA, and 1 row with 1 warp per CTA as the control, against 2 rows and 2 warps. Expected grids are `3631,2988` for pack 4 and `14521,11949` for pack 1. Keep groups unclustered and use at most 128 threads and 48 KiB total shared per CTA. No extra workspace or TMEM. Record allocation-rounded occupancy and spill counts. With ideal within-CTA weight reuse, moving from pack 2 to pack 4 roughly halves the number of weight-vector requests. The minimum unique BF16 tensor traffic `2H(2B+1)` bytes stays fixed, so fewer requests are a hypothesis about CTA-level reuse and dispatch overhead. Check both odd tail sizes. |
