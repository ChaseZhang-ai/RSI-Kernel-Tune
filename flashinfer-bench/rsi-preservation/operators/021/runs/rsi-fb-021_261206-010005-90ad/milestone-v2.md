# rsi-fb-021 milestone

## 0. Problem statement and target

target_ms: 0.0011047816
target_window: device

Implement BF16 RMSNorm with a shared weight vector for the frozen SOL-ExecBench group in the Worked Example. The objective is first place on the official B200 leaderboard. The local device gate uses the geometric mean of per-workload CUPTI kernel-span medians. The official aggregate is the mean of the per-workload SOL scores, so review that score alongside the local gate. See `eval/leaderboard/problem.json` and `eval/leaderboard.py`.

- **ARCH_REF, timing anchor** — SOL-ExecBench board scoring baseline T_b, **0.007630718620647171 ms** device geomean on B200 [MEASURED, `arch_baseline.json`, job ID unavailable]. This is the source of the parity rung. The explicitly configured device threshold above comes from `task.toml` and the driver's governor ledger. It equals the rounded geomean of the card's per-workload board T_SOL readings and corresponds to about **6.907×** T_b throughput [ESTIMATE, divide the measured T_b geomean by the configured target]. Preserve the explicit threshold.
- **REF_BASELINE, product comparison** — preserved Gluon seed, **0.0044 ms** device geomean [MEASURED, job 1796485867, `ref_baseline.json`]. The **0.0226 ms** e2e geomean from that job is available for host-side diagnosis [MEASURED, job 1796485867]. Compare student device time with the device reading.
- **Architecture source** — `flashinfer-bench/021_rmsnorm_h128/submission.py`, whose body matches the staged `prior/kernel.py`. Use the repository seed as the starting implementation. The board timing record and seed record both lack per-kernel NCU data. The architecture's starting values come from the oracle source, and student conformance uses GPU probes and Triton compiler metadata. The timing records certify timing only.
- **Hardware** — NVIDIA B200, compute capability 10.0 (SM100), warp width 32, 64 Ki 32-bit registers per SM, 255 registers per thread maximum, 228 KiB shared memory per SM and up to 227 KiB addressable per CTA [ESTIMATE, vendor hardware envelope]. NVIDIA lists 126 MB L2 for the GB200 GPU and up to 8 TB/s per B200 GPU as an HBM upper envelope [ESTIMATE, vendor specs]. This design uses SIMT FP32 and has no MMA atom. [NVIDIA Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) · [NVIDIA HGX hardware reference](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/components/index.html)
- **Timed window** — `window.toml` gives both calls the same inputs and output boundary. The student writes the supplied destination in a single call. The GPU window starts at the first kernel and ends at the last. The window ledger lists no priced rebuild segments or preprocessing launches. Use the same raw device window for the gate and KEEP.
- **Evaluator** — `gpu_entry.sh` runs `eval/bench.py` for correctness and device timing. The definition's eager PyTorch implementation is the numerical golden. The board's T_b and T_SOL values are frozen card data.

## 1. Problem contract (Math Spec)

Let `B` be the row count and `H` the fixed hidden width. `hidden_states` and `output` are contiguous row-major BF16 tensors of shape `[B, H]`. `weight` is a contiguous BF16 vector of length `H` applied independently to every row. The destination-passing entry is `run(hidden_states, weight, output)` and fills the supplied output without altering either input. An empty input has no output elements.

For each row `r`, its mean square is the sum of the squares of its `H` input elements divided by `H`. Its inverse RMS is the reciprocal square root of that mean square plus the fixed epsilon in the Worked Example, with epsilon inside the root. Each output element is the corresponding input times that inverse RMS times its column weight. Use FP32 for the reduction and arithmetic through the weight multiplication, then round the final value to BF16. Each row has its own statistic. There is no centering, bias, or weight contribution to the statistic.

## 2. Decision DAG + phase order

**M0 → M1.** M0 freezes the fused register-resident row topology and its starting launch geometry. M1 prices the source's vector access and full/partial specialization within that topology.

- Foundation — D0.1 → D0.2 → D0.3 → D0.4. D0.2 ⊗ D0.3 is a benefit companion group because the rows-per-CTA tiering only pays off once the corresponding warp-local column mapping and reduction land.
- Refinement — D1.1 depends on D0.3 and D0.4. D1.2 depends on D0.4 and uses the retained access choice from D1.1 as its control. This order isolates width/alignment from predication.
- M0 build order — establish the DPS and FP32 contract on the existing seed lineage, mount the paired tile and row reduction, then mount the aligned/full and guarded access cases. With a conforming seed these steps are checks against existing forms. Use the actual forms and compile and probe each delivered slice. Sync the real launch in a whole-machine smoke before submitting M0. Smoke any high-risk runtime mechanism individually if a repair introduces one.

## 3. Decision details

### M0 — Fused row architecture

Deliver a direct launch in which each CTA owns its contiguous row interval and finishes those rows locally. The launch table, reduction ownership and memory paths together fix the cost of each row.

#### D0.1 Fuse the per-row statistic and weighted output

- **Action** — Keep the entire RMSNorm in one launch for a nonempty batch, with a single FP32 statistic per row, an FP32 weight multiply and a final BF16 store. [VERIFY: correctness]
- **Purpose** — Keep the input fragment live for reuse and avoid a second input pass or a global statistics buffer.
- **Trigger condition** — Every admitted nonempty shape. An empty batch returns without launch.
- **Cost** — Each row keeps its input through its own reduction and consumes one column-weight view broadcast over the CTA's rows. The intermediate ABI is empty. Reject an external inverse-RMS tensor or transformed weights because the source uses local FP32 and the timed call accepts the original BF16 weight. The inverse width and epsilon are kernel constants. The source performs no host folding or preprocessing of inputs.
- **Depends on** — none ⇒ D0.2

Source basis is oracle lines 23–42 and 45–48. [GATHER: none] All three addresses are affine in the row or column coordinate. Expected launch footprint is `kernel_count == 1` for a nonempty DPS call and zero for empty [ESTIMATE, source call structure]. Count the call itself with test inputs and destination already prepared.

#### D0.2 Place complete rows in tiered CTAs

- **Action** — Use the oracle's rows-per-CTA and warp-count dispatch in the Worked Example. Map the single grid axis to consecutive row intervals, with full hidden width in each tile. [VERIFY: correctness]
- **Purpose** — Provide finer row coverage for small batches and more reuse of the loaded weight within a CTA for larger batches.
- **Trigger condition** — Select the fixed tier by runtime row count and take its exact starting dimensions from the source dispatch.
- **Cost** — CTA count is the ceiling of row count divided by the row tile. Block size is warp count times warp width [ESTIMATE, dispatch and launch shape]. A CTA whose interval extends past the batch still launches and D0.4 guards its invalid rows.
- **Depends on** — ⇐ D0.1 ⊗ D0.3 ⇒ D0.3

Source basis is oracle lines 19–27 and 45–62. Probe the actual selected grid and block at every tier and verify disjoint, complete valid-row ownership. The mapping is ordinary row enumeration. There is no residency-driven CTA reorder.

#### D0.3 Keep each reduction and epilogue within its owning warp

- **Action** — Use a column-fast blocked tile, contiguous column values within a lane, a contiguous subgroup of lanes for each complete row, and warp distribution only along rows. Reduce across the hidden axis inside the owning warp. [VERIFY: correctness]
- **Purpose** — Couple coalesced accesses to a warp-local row reduction. D0.2 ⊗ D0.3 realizes its benefit when D0.3 completes the mapping and consumes the tiles from D0.2.
- **Trigger condition** — Each tile chosen by D0.2. Start with the source vector-layout value in the Worked Example, tunable, measured round by round in M1. The source lane assignment is the M0 starting arrangement.
- **Cost** — The column subgroup uses hidden width divided by the layout vector in lanes. The remaining bits of the lane index select different rows. The row reduction uses local sums and subgroup exchange, with zero shared buffers and zero cross-warp handoffs [ESTIMATE, oracle lines 19–26 and 34–42]. Layout vector width is an element assignment per lane. The width of a memory instruction is decided by lowering and proven alignment.
- **Depends on** — ⇐ D0.2 ⊗ D0.2 ⇒ D0.4 D1.1

[SYNC: none] [PHASE: none] Warps own independent rows and there is no producer warp or multi-consumer phase protocol. **Intermediate consumption-path ledger** — none. There is no MMA-to-MMA edge. **Shared-memory inventory and exchange atoms** — empty, so there are no shared write/read atoms or swizzles to transcribe. The relevant exchange is the warp-local scalar reduction.

The issue order and live set follow oracle lines 28–42, with one tile and no async wait or prologue. The reduction waits on the current tile's input through normal data dependence. The output waits on that same tile's inverse RMS and weight.

| Segment | Allowed live state and budget |
|---|---|
| Load and square-sum | Weight column fragment and the current tile's FP32 input stay live. Square contributions feed the local sum and die there. Widening ends the corresponding BF16 input and weight live ranges as their values are consumed. No other tile or intermediate is carried. |
| Scale and store | The reduction leaves one inverse RMS per row. The lane consumes input and weight in the two multiplies. Once a lane's values are scaled they can die at the BF16 pack and store. Keep the reduction temporaries out of this segment. |
| Over budget | First trim duplicate loaded/converted values, then shorten square, address and output temporaries. If the real form still spills, report the compiled allocation and the failing tier to meta for an M0 review. |

The Worked Example accounts for per-lane logical payload and a register occupancy reference point. Budget any compiler temporaries within the hardware register cap and require zero spills. This budget is for the actual specialization and leaves allocation to the compiler.

#### D0.4 Specialize full tiles and guard incomplete rows

- **Action** — Select the unmasked input/output access form when the batch is divisible by the CTA row tile. On the partial specialization, mask invalid rows on the input and output, use zero fill for invalid input rows, and keep the full in-range weight vector available in both paths. [VERIFY: correctness]
- **Purpose** — Keep the common full-shape path free of per-access tail predicates and preserve all destination bounds for partial shapes.
- **Trigger condition** — Batch divisibility at dispatch. Keep batch extent runtime for addressing and use the full-shape flag as a compile-time choice. Use the source's address mapping and default cache policy.
- **Cost** — A full/partial specialization key costs another compiled variant. Partial loads and stores predicate uniformly at row granularity. Do not promise vector alignment for an address unless its base and offsets establish it.
- **Depends on** — ⇐ D0.2 D0.3 ⇒ D1.1 D1.2

Source basis is oracle lines 14–16, 28–36 and 39–62. [EXPR: A=gl.load(mask=..., other=0), gl.store(mask=...) and FULL: gl.constexpr | B=tl.load(mask=..., other=0), tl.store(mask=...) with a tl.constexpr specialization | C=->] Print the active full/partial specialization and the actual load/store form in the job. Certify both forms with the bounds probe. The oracle uses an identity permutation ahead of widening to preserve the distributed type on its toolchain. Preserve the distributed mapping across conversion and use a GPU check if changing the formulation.

### M0 Gate

- [ ] **Entry, whole-machine smoke** — certified `PROBE PASS max_diff=n/a` from lowering and synchronizing the real DPS launch across the Worked Example shapes. This establishes launch completion.
- [ ] **Correctness** — official numerical and output-contract PASS on the full group per §5. [VERIFY: correctness] D0.1, D0.3, D0.4. A bounds/coverage probe also checks identical alignment-independent semantics and untouched guard elements around the destination.
- [ ] **Architecture conformance** — GPU launch probe verifies D0.1 and D0.2. Observe one kernel per nonempty call, no kernel for empty, and the exact grid/block pairs in the Worked Example. Obtain the launch count from a synchronized launch trace scoped to the call and check grid/block from the actual Triton launch. Check D0.4 on the full and partial specializations using the job's compiled variant identity. [ESTIMATE, oracle lines 19–32 and 39–62, student PROBE PASS required]
- [ ] **Mechanism-verification line** — D0.3 compiled kernels report shared allocation equal to **0 bytes** and no spills. Read and assert the real Triton launch's compiler metadata (`metadata.shared`, `n_spills`) in the B200 probe. Record `n_regs` and require it to stay within the B200 register cap. Check every live specialization. This distinguishes the register-local row reduction from a shared scratch or spill path. [ESTIMATE, one warp owns an entire row, neither staging nor cross-warp exchange is in the source, and D0.3's live fragments are bounded as in Worked Example]
- [ ] **Ruling** — rule each item using the four states in §6. These are starting-configuration predicates applied once at M0 closure. A mismatch in launch or buffer topology returns to the upstream M0 decision. If a mechanism line is ever deferred under §6, its receiving gate must test the named lever and treat a nonresponse as falsification. The launch and resource predicates above have source and analytical anchors because neither timing archive contains a measured launch/resource signature.

### M1 — Price vector access and tail specialization

Keep row ownership and fusion intact. Tune the vector layout in the existing family, then test where the source's full/partial distinction is applied in tail-bearing shapes.

#### D1.1 Price vector layout and provable alignment

- **Action** — On the aligned streaming path compare the source's two vector-layout values from the Worked Example at fixed tile, warp count, mask semantics and cache policy. If lowering is narrow despite legally aligned buffers, price truthful alignment/contiguity information in a separate A/B at the retained layout.
- **Purpose** — Reduce issued memory instructions while balancing the number of lanes in a row reduction and preserving enough register capacity for latency hiding.
- **Trigger condition** — Start on the largest aligned streaming tier. Use the two tail-bearing streaming workloads to check transfer to the masked path. Use alignment information only when the base alignment and row/column offsets prove it. Test unaligned-but-legal views on the general path.
- **Cost** — A wider lane assignment changes the subgroup width and the mix of element fragments and row scalars live per lane. Alignment specialization can add dispatch and compile variants. Keep tile geometry and memory ordering fixed. Record global instruction widths for input and output separately, along with shared allocation and spills.
- **Depends on** — ⇐ D0.3 D0.4 ⇒ D1.2

[EXPR: A=VECTOR: gl.constexpr, gl.multiple_of, gl.max_contiguous | B=tl.multiple_of, tl.max_contiguous at the same fixed tile geometry | C=->] Print the compiled vector and alignment choice inside the job. Inspect load/store widths for the actual aligned specialization. Start with the oracle values and keep a candidate only when the expected access change appears, the guard probe passes, and cold-L2 device gains survive the full-group KEEP rule. Keep the incumbent for a loss or a tie within noise. Use `hw_kb/triton/sm100/masked_vector_load_store.md` for interface guidance and certify the effect on B200.

#### D1.2 Keep full interior accesses unpredicated on tail-bearing shapes when profitable

- **Action** — A/B the source's launch-wide masked specialization against a CTA-uniform full-interior branch and a masked partial CTA in the same launch. Carry the winner from D1.1 into both sides.
- **Purpose** — Test whether removing X/Y predicates and restoring wide accesses on interior tiles repays the branch and code duplication.
- **Trigger condition** — A shape with many complete row tiles and a partial last tile. Keep the source's all-full specialization for divisible shapes.
- **Cost** — One uniform branch for the partial launch and potentially larger compiled code. The tail zeros masked input and leaves out-of-range destinations untouched. Both branches keep the original row mapping, local reduction and launch count.
- **Depends on** — ⇐ D0.4 D1.1

[EXPR: A=gl.load(mask=...), gl.store(mask=...), CTA-uniform if | B=tl.load(mask=...), tl.store(mask=...) with the same CTA-uniform predicate | C=->] In the probe, print the compiled variant and distinguish the interior and tail access paths. Verify clean bounds, then compare cold-L2 CUPTI timings on the two partial workloads and review the full group. Keep the source form if the intended access change is absent or the gain fails to repeat beyond noise. This closes the planned search. A remaining gap needs a meta diagnosis and milestone amendment.

#### D1.3 Preserve blocked lane ownership through FP32 widening

- **Action** — A/B a layout-preserving path that keeps each lane's BF16 input fragment and column weight slice in their D0.3 ownership through FP32 widening, reduces each lane's full column fragment locally before exchanging row partials within the owning subgroup, and returns the row scale to the same lanes for the weighted output.
- **Purpose** — Preserve the lowering that supports wide aligned accesses and a warp-local reduction. Matched grid and block sizes, zero shared memory and zero spills can coexist with fragmented global accesses [MEASURED, job 1796495076, paired small-path probe in Worked Example].
- **Trigger condition** — Run the seed comparison when the compiled small path differs in access grouping or reduction mapping despite matching launch geometry. Compile the candidate at the D0.3 starting layout and D0.4 mask settings as the probe control, before opening any new D1 vector or predication comparison. Use the retained D1 entry as the incumbent for the device KEEP comparison.
- **Cost** — The candidate carries the widened per-lane fragment until scale application and uses subgroup shuffles for row partials. Verify the real variants for zero spills and shared allocation, and preserve bounds for partial tiles and legal offset views. The performance contribution of preserving the layout alone remains an [ESTIMATE] until isolated on the retained entry.
- **Depends on** — ⇐ D0.3 D1.2

Run a same-job B200 probe against the supplied `prior/kernel.py` entry in place using the samples in the Worked Example. Match the compiler, launch geometry, legal alignment and full/partial setting when comparing starting forms. In the compiled layout IR, trace the input's blocked and weight's column-slice lane ownership from load across widening, the row reduction and the result broadcast. Require the input mapping to survive widening and the row exchanges to stay inside the owning subgroup. Compare the compiled global load widths and sites by input and weight, output store widths and sites, and the ordered reduction shuffle stages against the seed. The aligned small paths should recover the seed's access grouping or a lowering with at least the same per-pointer access width and no extra load or store sites, with equivalent within-row shuffle stages. Report PTX and available SASS in the probe evidence. Require a fresh GPU probe verdict on the candidate with §5 correctness and guard checks.

For streaming, repeat the compiled check at matching starting settings separately on the all-full and partial-launch specializations. For the retained D1 settings, record the actual lane mapping, access widths, predicates and subgroup shuffle sequence for each specialization, distinguishing the unpredicated interior and masked tail if the CTA branch is present. Judge these paths against their own layout and mask settings. Use full-group CUPTI device timing under §5 to settle KEEP.

### M1 Gate

- [ ] **Correctness** — §5 PASS on the whole timed group and certified full/partial and offset bounds probes. Preserve the M0 topology and record any lever-dependent metadata drift.
- [ ] **Mechanism-verification line** — D1.1 aligned specialization shows coalesced vector lowering for both X and Y, with at least one multi-element global access site in each direction [ESTIMATE, a contiguous lane chunk covers multiple BF16 values with legal alignment per Worked Example]. A retained D1.2 branch must remove the row-bounds predicate from the full interior X/Y accesses and retain it on the partial CTA; verify those paths in the compiled output and the GPU bounds probe. For PTX evidence, report vector or packed access width for each exercised pointer and correlate the branch with its specialization. Require zero spills in the kept specializations [ESTIMATE, D0.3 resource account]. An A/B loss can leave the incumbent in place, with the winning form's own mechanism verified. A timing pass with failed mechanism evidence requires attribution and a line ruling before closure.
- [ ] **Performance ladder** — first compare to board parity of **0.007630718620647171 ms** on the device [MEASURED, ARCH_REF `arch_baseline.json`, job ID unavailable]. This is the early health rung and admits candidates that match T_b while missing the configured goal. Closing performance line is the full-group device geomean **≤ 0.0011047816 ms** [ESTIMATE, the configured device threshold, rounded geomean of board T_SOL and equivalent to about 6.907× measured ARCH_REF throughput]. Record the posted-board objective and the local SOL score separately.
- [ ] **Final ruling** — issue PASS or a final evidenced INFEASIBLE ruling on any carried line. A missed target after the enumerated A/Bs routes to meta with the per-tier time, lowering and resource evidence.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| | | | |

## 5. Global correctness / performance gate

The SOL-ExecBench evaluator checks every workload against the definition's eager FP32 math with a final BF16 cast. For ordinary finite values its default match is absolute error ≤ `0.01 + 0.01 × abs(reference)` at ≥ `0.99` of elements per output per round [ESTIMATE, evaluator constants in `eval/leaderboard.py` and no workload tolerance override in `problem.json`]. The evaluator also checks output shape, dtype and finite-value sanity. Every workload must pass and produce a valid device timing. Test partial and full tiles, boundary rows, zero and small inputs, signed or zero weights, and independently offset contiguous buffers. On the guard probe, compare against the definition and check the guard elements beyond the destination interval.

Use locked B200 cold-L2 CUPTI kernel spans. Compare per-workload medians, their geomean for the local gate, and the mean SOL score for ranking. Compare against the preserved seed's device number as a product metric. A scoped run can isolate a tier, while full-group correctness and timing settle KEEP and closure.

| Symptom | First checks, in order |
|---|---|
| Launch or correctness failure on a partial tile | Verify the actual final program's row interval and both masks, then column/weight mapping, FP32 epsilon placement and the final cast. |
| Tiny shapes slow while streaming shapes are healthy | Check dispatch/tile selection, direct launch count and CUPTI window, then redundant lane work and actual load width. |
| Streaming shape slow with clean math | Inspect input and output access width and base alignment, then tail predication, then register use/spills and eligible occupancy. Compare the large full tiles and the two partial shapes separately. |
| Barrier stalls reported in an optional diagnostic | First verify that the reduction has stayed warp-local and check for an unintended cross-warp conversion or shared scratch. The source has no asynchronous wait targets. Barrier share is advisory. |
| Device time improves with a missing mechanism reading | Check the timing basis and scoped workload coverage, then attribute which path changed before ruling the mechanism line. |

## 6. Rules

- **Delivery** — choose any slice or whole bundle consistent with the DAG. Join bundled IDs with `+` and record shared tile, register and launch knobs. A bundle gets one reading and one verdict. If reverted, record the composite ID as the dead end and retry members unbundled first. A split benefit companion records `part k of n` in the first sentence of each change, with `n ≤ 4` under the driver protocol. Settle benefit when the group completes. Before green, build commits are NEUTRAL and use compile and GPU probe self-checks. After green, each change gets one whole-machine measurement and must preserve correctness. KEEP must preserve the device-time watermark beyond the measurement noise floor (approximately ±1%, per template B and A.6 [ESTIMATE, harness policy]). File a gate row separately. A successful delivery may request a separate gate row with `[CLOSES: M<k>-gate]` and the same measured tree.
- **Build failure** — if the same bundle FAILs whole-machine twice in a row, unbundle it. A temporary conservative access or reduction form is permitted only as that failure response. Record `[PLACEHOLDER: D<x>.<y> → <real form>]` at delivery and `[RESTORED: D<x>.<y>]` when the real form is restored. Clear the ledger before submitting the M0 gate. Mount high-risk runtime changes independently with smoke coverage.
- **Evidence** — cite `[MEASURED, job N]` for job data and `[ESTIMATE]` plus a derivation or the named source for analytical bounds and expectations. Quote the timing window, scope and source with each performance reading. Treat compiler allocations as observations and verify actual budget and spills. Freeze the signature and resource topology at M0 closure. M1 tunes the declared levers.
- **Four-state ruling** — PASS records a single line with its evidence and job. N/A removes a runtime-discovered structurally inapplicable line. DEFERRED requires reachability in the same resource envelope, measured nonresponse to local levers with a mechanism explanation, and a named receiving milestone and decision. Include the receiver's falsification clause: if it still fails to move the metric, rule it finally there and return a falsified topology to meta. Use first-principles reachability only when reference evidence is absent and state its weaker basis. Correctness, structural completion and metrics owned by the current milestone stay with it. Each hop needs fresh evidence. The last structural gate closes every carried line or gives a final INFEASIBLE ruling with the metric-by-metric comparison.
- **INFEASIBLE** — assemble the comparison and counterproof before requesting `cause_class: INFEASIBLE` through meta diagnosis. The driver requires reachability BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, driver policy]. A metric achieved by the reference in the same resource envelope is evidence for continued diagnosis. Exhaustion of this graph below target goes to meta for repair.
- **Source use and L0** — the oracle, `prior/`, the staged workspace seed, card harness and `hw_kb/triton/sm100/` are open to read. Other architecture KB trees are outside this task's read set. Keep implementation bodies out of the milestone. Adapt local reference code only where its licence permits and retain attribution. The staged prior's manifest says its licence is unknown, so use it in place as the supplied incumbent and verify provenance before transplanting code. Public material can inform mechanisms in your own words. Reject online code copying into the milestone, KB or GPU probes, and certify proposed mechanisms with GPU evidence. Use the canonical harness and its integrity checks.

### B. Tightness rules for performance metric lines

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

**Frozen scope** — `H = 128`, epsilon `1e-6`, BF16 input/weight/output [ESTIMATE, definition constants in `eval/leaderboard/problem.json`]. Below, `R` means rows per CTA and `V` is contiguous column elements assigned per lane. Dispatch values are source transcription from oracle lines 19–27 and 45–62 [ESTIMATE, source-derived configuration, GPU conformance pending]. All tiers span all 128 columns.

| Row count B | R | num_warps | V at M0 | Lanes per row | Rows per warp in one layout beat |
|---|---:|---:|---:|---:|---:|
| 1–512 | 4 | 2 | 16 | 8 | 4 |
| 513–4,096 | 8 | 4 | 16 | 8 | 4 |
| 4,097–131,072 | 32 | 2 | 8 | 16 | 2 |
| >131,072 | 16 | 4 | 8 | 16 | 2 |

Rows per warp in the table describe the elementary blocked layout. A tile larger than one layout beat repeats in the row direction and a tile smaller than a beat can have redundant lanes/warps. The source uses the column axis as the inner order, puts every warp on the row axis and uses the same lane layout for input, reduction and output. For D1.1, the only initial vector-layout candidates are **8 and 16** [ESTIMATE, source values used in its existing configurations]. Hold R and `num_warps` fixed. There is no software pipeline or stage-depth lever in this source.

| Workload | B | R | CTA threads | Grid x | Valid rows in a partial CTA |
|---|---:|---:|---:|---:|---:|
| wl0 | 192 | 4 | 64 | 48 | full |
| wl1 | 24 | 4 | 64 | 6 | full |
| wl2 | 32 | 4 | 64 | 8 | full |
| wl3 | 4 | 4 | 64 | 1 | full |
| wl4 | 1,088 | 8 | 128 | 136 | full |
| wl5 | 136 | 4 | 64 | 34 | full |
| wl6 | 2,528 | 8 | 128 | 316 | full |
| wl7 | 316 | 4 | 64 | 79 | full |
| wl8 | 520,128 | 16 | 128 | 32,508 | full |
| wl9 | 65,016 | 32 | 64 | 2,032 | 24 |
| wl10 | 396,256 | 16 | 128 | 24,766 | full |
| wl11 | 49,532 | 32 | 64 | 1,548 | 28 |
| wl12 | 2,048 | 8 | 128 | 256 | full |
| wl13 | 256 | 4 | 64 | 64 | full |

[ESTIMATE, card workload values and oracle call-site geometry] Grid and block are one-dimensional with unit y and z. Threads per CTA equal 32 times the warp count and grid x is `ceil(B / R)`. Smoke and correctness cover all listed shapes. Use wl8 and wl10 to diagnose full-shape streaming, wl9 and wl11 for masked/interior A/Bs, and wl3 and wl1 to detect launch-dominated regressions. The lower-tier grid widths can leave many SMs unused by design.

**D1.3 compiled comparison.** [MEASURED, job 1796495076, `d03_compiled_layout_pair`] On both wl0 and wl3 the seed emitted four 128-bit PTX global load sites and two 128-bit store sites. The student emitted eight 64-bit load sites and four 64-bit store sites. Both had three butterfly shuffle stages. The paired seed/student device-time ratio was 0.91577 over these two workloads. Compare the all-full streaming sample wl8 and the partial-launch samples wl9 and wl11 separately. Their seed/student ratios of 0.82938, 0.81648 and 0.83190 compare whole entries with different D1 settings and leave the isolated lowering gain unmeasured.

**Live payload.** [ESTIMATE, oracle layout and per-thread ownership] The widest logical live input fragment among these starting tiers is the 32-row, 2-warp tile, which has 4,096 row elements divided among 64 lanes, or 64 FP32 X words per lane. There are up to 8 FP32 W words and 8 row scalars per lane in that tier. Budget 80 logical 32-bit payload words there plus compiler address, reduction scratch and pack temporaries. A transient packed/result value should replace dead input as scaling completes. At 128 registers per thread, a 65,536-register SM can hold up to 16 warps by register arithmetic alone [ESTIMATE, divide by 32 lanes × 128 registers, before other limits]. Use this as an occupancy diagnosis point. The gate uses the vendor cap of 255 registers per thread and no spills. No shared-memory allocation is budgeted.

**Traffic and residency.** [ESTIMATE, data types, shape and vendor limits] Each valid row reads 256 B of X and writes 256 B of Y. Unique weight traffic is 256 B per call. A CTA can load its 256 B weight vector once logically and broadcast it across R rows. The compulsory payload is `512 B × row_count + 256 B`. About 513 scalar arithmetic ops per row before the reciprocal-square-root cost give about 1 FLOP/B, below even a clock-adjusted B200 SIMT ridge estimate of about 7 FLOP/B (148 SMs × 128 FP32 lanes × 2 FLOP/FMA × 1.5 GHz divided by 8 TB/s). The largest two shapes move about 266.3 MB and 202.9 MB and imply streaming floors near 33.3 µs and 25.4 µs under the optimistic bandwidth envelope. X and Y are single-use within the call even where their footprint exceeds L2. The only reused working set is the 256 B weight, which fits readily. There is no dominant reread amplification for CTA dispatch order to remove. Small shapes have so little payload that launch and underfill can dominate despite the low arithmetic intensity.

**Access alignment.** [ESTIMATE, BF16 size, layout and card allocator] Each row advances the base by 256 B, so a 16-byte-aligned row base can feed contiguous groups of eight BF16 values where the lane mapping and mask allow it. A group of sixteen BF16 values can lower as multiple accesses. The card's shifted timing pool uses a 256 B alignment step per `eval/leaderboard.py`. Independently offset views outside that allocator can weaken alignment, so use a truthful general path and include them in bounds probes. A launch-only fallback from CUPTI to a different timer is useful for diagnosis; certify the performance rung on the declared CUPTI window.
