# 025_rmsnorm_h4096 milestone

## 0. Problem statement and target

- Operator: destination-passing RMSNorm. Workloads and board inputs are frozen in `eval/leaderboard/problem.json` and enumerated in Worked Example.
- Architecture reference: SOL-ExecBench board baseline `T_b` in `arch_baseline.json`, device geomean 0.014883222483670928 ms [MEASURED, B200 board baseline]. The archive has no NCU signature. The definition’s eager PyTorch reference is the correctness golden. Run the card through `gpu_entry.sh` and `eval/bench.py`.
- Hardware: NVIDIA B200 (SM100, 148 SMs) is the official target. Nominal peaks are 8 TB/s HBM bandwidth and 5 PFLOPS dense FP8 tensor throughput [ESTIMATE, hardware ceilings from `target/B200.json`]. The seed’s reduction uses FP32 CUDA cores. Use the existing GB300 runner (SM103) for local launch and correctness checks under the B200 limits in `prior/HARDWARE.md`.
- Overall goal: improve on the board baseline and reach the official B200 leader with full workload coverage. The run governor’s device threshold is 13.50% of the archived reference geomean [ESTIMATE, configured target divided by `T_b`].

target_ms: 0.0020090193
target_window: device

The threshold is the existing governor setting [ESTIMATE, run target]. The independent official SOL goal and seed readings are in Worked Example.

## 1. Problem contract (Math Spec)

- Interface: `run(hidden_states, weight, output)` writes the preallocated output on the current stream. Inputs stay intact.
- With batch extent B and hidden extent H, `hidden_states` and `output` are BF16 matrices of shape `(B, H)`. `weight` is a BF16 vector of shape `(H,)` broadcast over rows. Preserve the seed’s strided input and output support.
- For row r, let `m[r] = sum_j(float32(hidden_states[r,j])²) / H`. The result is `BF16((float32(hidden_states[r,j]) / sqrt(m[r] + epsilon)) * float32(weight[j]))`, with FP32 normalization and weighting before BF16 rounding. The card fixes epsilon in Worked Example.

## 2. Decision DAG + phase order

| Phase | Decisions | Goal and dependency |
| --- | --- | --- |
| M0 | D0.1 → D0.2 → M0-gate | Establish the exact official seed as the runnable foundation. Verify its dispatch and numerical contract on the priority workload, then complete its reduction topology record before accepting the same source on the whole group. |

## 3. Decision details

### D0.1 Validate the exact official seed [VERIFY: correctness]

- **Action** — Validate the existing `kernel.py` byte-for-byte against the official seed digest in Worked Example and exercise it through the frozen DPS entry point. Run the priority workload’s synchronized launch first, then its scoped board correctness check. Complete smoke coverage for the remaining workloads before filing the gate.
- **Purpose** — Establish a reproducible foundation with the seed’s known workload coverage and collect a specific failure stage if the earlier runtime symptom recurs.
- **Trigger condition** — The lineage has no correctness or timing reading and the campaign’s latest trial has a workload-specific runtime failure. Start with the priority case in Worked Example and retain the exact seed as the comparison point.
- **Cost** — GPU smoke and scoped correctness precede the full evaluation. The seed uses a fused row-local FP32 reduction and BF16 writeback with no inter-kernel tensor or native workspace. The singleton dispatch repeats the full row reduction across disjoint output partitions. The native dispatch retains activation values through its intra-CTA reduction rendezvous and uses shared scratch for warp partials. The generic Triton dispatch handles large batches and the seed’s unsupported native layouts or devices. See Worked Example for source-derived launch parameters.
- **Depends on** — None. Use the existing seed and board harness.

- Topology adjudication: the intermediate MMA consumption-path ledger is empty. [SYNC: none] applies to cross-role supply. Native warp partials use a single intra-CTA reduction rendezvous. [GATHER: none] applies to the affine row and weight accesses. [PHASE: none] applies to the row reduction. The CTA grid maps directly to rows or output partitions and uses no persistent scheduling or tensor memory.

### D0.2 Complete the seed reduction topology record [VERIFY: correctness]

- **Action** — Record the issued reduction order and the paired live-fragment and non-accumulator working-set ledger for each existing dispatch from a probe of the digest-verified seed. Tie both readings to the cubin actually used by the synchronized launch. Use the segment boundaries and representative workloads in Worked Example.
- **Purpose** — Complete D0.1’s topology evidence before M0 closes. The issue order identifies the arithmetic and memory work that overlaps each reduction segment. The live-fragment ledger accounts for the cost of that overlap.
- **Trigger condition** — D0.1 has validated the seed and M0 still lacks the paired topology readings. Reuse a same-seed GPU reading when it identifies the dispatch, cubin, and workload.
- **Cost** — Evidence collection only. Include the permitted coexistence set and the peak non-accumulator GPR words per lane for each segment. BF16 output packing must end the corresponding weighted FP32 product’s live range. If a cap is exceeded or spills appear, first verify the cubin and segment boundaries, then reconcile the FP32 reduction live ranges with the local-memory counters. A confirmed excess falsifies the recorded budget and keeps the topology line open for meta adjudication.
- **Depends on** — ⇐ D0.1. Use its validated seed and launch evidence.

### M0 Gate

- [ ] Whole-machine smoke certificate [VERIFY: correctness]. At each real workload shape, the seed lowers and completes its launch on the current stream. Start with the priority workload. Synchronize before recording its launch result and retain the GPU job’s `PROBE PASS max_diff=n/a` with workload coverage. Output comparison belongs to the subsequent board check.
- [ ] Priority correctness [VERIFY: correctness]. After the priority launch, run the existing board judge scoped to that workload as specified in Worked Example. Require the judge’s correctness PASS. If it fails, record the failing stage, workload UUID, and actual error before proceeding.
- [ ] Architecture conformance [VERIFY: correctness]. Match `kernel.py` to the seed digest and verify the frozen destination, output dtype and shape through the board judge. A digest mismatch invalidates the seed comparison.
- [ ] Mechanism-verification line [VERIFY: correctness]. The launch probe confirms the priority workload takes the generic Triton row dispatch and completes with the launch footprint in Worked Example. Require successful dispatch for the entire reference workload group [MEASURED, `arch_baseline.json` group and official seed coverage in `prior/B200_CAMPAIGN.json`]. Any missing launch fails this line. Use the probe verdict for launch evidence because the reference archive has no NCU signature.
- [ ] Reduction topology conformance [VERIFY: correctness]. Require D0.2’s GPU probe verdict with a paired issue-order and live-set reading for every dispatch in Worked Example. The compiled schedule and fragment sets must match that record, with non-accumulator usage within each segment cap and zero spill load/store sectors. Keep the SASS transcription in the probe report.
- [ ] Full-workload correctness and coverage [VERIFY: correctness]. Submit `M0-gate` as a separate row with the unscoped card evaluation. Require every reference workload to pass the frozen judge and produce a device timing. Record the whole-group device geomean for the run. M0 closure is based on correctness, architecture and launch evidence.

## 4. Known dead ends

- Official trial 107435 returned `RUNTIME_ERROR` on the priority workload and timed only 13/14 workloads [MEASURED, `prior/B200_CAMPAIGN.json`]. The grader supplied no error detail. Attribute the failure only when a probe captures the failing stage or error.

## 5. Global correctness / performance gate

- Keep the card’s inputs, correctness tolerances, integrity checks, workload order for the unscoped run, and clock lock. The unchanged `eval/leaderboard.py` judge is authoritative. A scoped result is diagnostic evidence. The gate requires the entire reference group.
- Record `device_median_ms` as the geometric mean of the fixed group under the card’s single-call, L2-flushed CUPTI kernel-span window. Compare the device geomean with §0 and report official B200 SOL independently. Use local GB300 launch and correctness results as development evidence and official B200 results for SOL ranking.

## 6. Rules

- Deliver D0.1 as a validation record with probe evidence. The existing `kernel.py` must match the seed digest throughout. Keep the `M0-gate` acceptance row separate. Build substeps use compile and probe self-checks. After green, use the driver’s measured KEEP/REVERT rule and reuse a same-tree reading when the driver allows it. Bundle records share their decision IDs, resource budgets and knobs, and are accounted for as one reading.
- Record measured assertions with `[MEASURED, job …]` or the named archive. Label analytic or source-derived expectations `[ESTIMATE]` and give the basis. Mount new high-risk launch mechanisms individually with a smoke check. If the same bundle fails whole-machine evaluation twice, unbundle before retrying and track any temporary form with `[PLACEHOLDER: …]` and `[RESTORED: …]`. Clear all placeholders before gate closure.
- Freeze the DPS signature and topology at M0. Apply B200 limits to local checks and later tuning, including concurrent CTA resources and `FK_TARGET_SMS` for any SM-count-scaled launch or allocation.
- L0 and provenance: workspace `kernel.py`, the frozen card, campaign records, licensed prior materials and certified `hw_kb/` entries are permitted inputs. Keep oracle and prohibited reference paths outside student access. Check a prior implementation’s license before taking any code. Reject copied online code or implementation-body disclosure in a milestone, probe, or KB entry. The existing seed is validated in place.
- Gate rulings: PASS records one line with job evidence. DEFERRED requires measured reference reachability at the same resource envelope, measured local nonresponse with a mechanism explanation, and a named later receiving gate with a falsifiable lever. Correctness and structural completion are required at their own gate. Remove a runtime-discovered structurally inapplicable line as N/A. For INFEASIBLE, give the metric-by-metric reference comparison and the required reachability counterproof to meta. Close all deferred lines by the final structural gate.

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

- Frozen card constants and cases from `eval/leaderboard/problem.json`: hidden extent H = 4096, epsilon = 1e-5, and the following BF16 workload group. The batch sizes are defined by the card.

| Workload | Batch size | Workload | Batch size |
| --- | ---: | --- | ---: |
| wl0 | 7 | wl7 | 16 |
| wl1 | 1 | wl8 | 10827 |
| wl2 | 34 | wl9 | 8804 |
| wl3 | 170 | wl10 | 63 |
| wl4 | 14418 | wl11 | 79 |
| wl5 | 11832 | wl12 | 14509 |
| wl6 | 64 | wl13 | 15 |

- Seed fingerprint [MEASURED, SHA-256 of `kernel.py` and official campaign record]: `2686d9d2a4cf13114fd6f47d63c36952398dbeed2ecde12d55e12f742fdfbd00`. Official B200 submission 106242 achieved SOL 0.715703 and device geomean 0.007651 ms across 14/14 workloads [MEASURED, official seed]. The campaign leader is SOL 0.904060 [MEASURED, `prior/B200_CAMPAIGN.json`].
- Priority workload `wl5`, batch 11,832, UUID `cfddc087-69e0-4acb-a945-8cc6dff8afcf`. The seed timed it at 0.035280 ms [MEASURED, official seed]. Use its real card shape for the first smoke launch. Then run `FK_LB_WORKLOAD_SCOPE=wl5 bash gpu_entry.sh correctness` for its board correctness precheck with the same seed. Clear the workload scope for `M0-gate`.
- Expected launch footprint [ESTIMATE, derived from the exact seed’s dispatch and launch parameters]: `wl5` has a single Triton kernel, a grid of 11,832 CTAs, one full row per CTA and 4 warps per CTA. The native path applies to nonempty batches of at most 256 on compute-capability major 10 with contiguous tensors and 32-byte-aligned pointers. It starts with 256 threads per CTA, 16 elements per lane and 8 FP32 warp partials per CTA (32 bytes of source-declared scratch). The singleton native grid has 8 output partitions. Other native batches have one CTA per row. The generic path uses the card’s actual tensor strides. An empty batch returns without a launch.

### Seed reduction topology

- Seed topology evidence [MEASURED, GB300 job 1795811134]. The native row path on `wl0`, native singleton path on `wl1`, and generic Triton path on `wl5` each completed a synchronized launch. The job records the seed and cubin digests, segment PCs, and `PROBE PASS max_diff=n/a`. Nsight Compute measured zero local-memory load and store sectors on each path. Issue order and liveness below come from disassembly of the launched cubins. The probe covers the card’s contiguous specialization.
- Count non-accumulator working set in 32-bit GPR words per lane. Count address and elementwise temporaries. Exclude live FP32 square and reduction partials through row-sum finalization. Count the inverse RMS when it becomes an epilogue operand. Take the maximum at any instruction in the segment, including its operands and destinations. Record the compiler’s allocated registers separately for the hardware residency check.

| Segment | Native row and singleton issue order and live fragments [MEASURED, job 1795811134] | Generic Triton issue order and live fragments [MEASURED, job 1795811134] |
| --- | --- | --- |
| Lane fold before the first warp shuffle | The activation load issues before the output-owner weight load. Widening and packed FP32 square accumulation follow both loads. Packed and widened activation, packed weights and addressing coexist with the square partials. | Activation loads and widening feed a lane-local FP32 square fold. Packed and widened activation and addresses coexist with the lane’s FP32 partials. |
| Warp fold through the first CTA rendezvous | XOR shuffles and adds at offsets 16, 8, 4, 2, 1 reduce the lane partials. Warp leaders publish partials to shared scratch. Packed and widened activation, output-owner packed weights and address temporaries stay live through the fold. | The same shuffle offsets reduce lane partials. Warp leaders publish partials to shared scratch. Widened activation and address temporaries stay live through the fold. |
| CTA merge through inverse RMS | Output owners read the warp partials with vector shared loads and combine them before inverse RMS. Packed and widened activation, packed and widened weights, and address temporaries coexist with the merge. Weight widening starts before the merged statistic is ready. | A subset reads the warp partials with scalar shared loads, reduces them at shuffle offsets 2 and 1, and publishes the row sum. After the second rendezvous, the first weight load issues before the scalar row-sum broadcast load and inverse RMS. Widened activation, early weight data and addresses coexist with the reduction or inverse RMS. |
| Normalization, packing and stores | Inverse RMS, activation and weight fragments, weighted FP32 products and packed BF16 output coexist during writeback. Only the partition owner writes in the singleton path. | Inverse RMS, activation and streamed weights coexist with the FP32 products and BF16 packs during writeback. |

| Dispatch [MEASURED, job 1795811134] | Lane fold cap | Warp fold cap | CTA merge cap | Writeback cap |
| --- | ---: | ---: | ---: | ---: |
| Native row (`wl0`) | 28 | 27 | 30 | 30 |
| Native singleton (`wl1`) | 29 | 29 | 30 | 30 |
| Generic Triton (`wl5`) | 41 | 43 | 44 | 49 |
