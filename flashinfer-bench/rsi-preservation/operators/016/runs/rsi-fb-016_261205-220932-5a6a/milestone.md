# SOL kernel 225 / operator 016 milestone

## 0. Problem statement and target

Tune ragged bottom-right causal grouped-query prefill attention in Triton for NVIDIA B200 (SM100). Start from `tasks/rsi-fb-016/leaderboard/card/kernel.py`. The definition reference in `eval/leaderboard/problem.json` is the equivalence judge for the 15 frozen card workloads [card definition]. The warmstart has no separate optimized oracle.

- target_ms: 0.000109712 [ESTIMATE, inherited task waypoint]
- target_window: device
- Recorded B200 board score: 0.950865 [MEASURED, public board snapshot in `prior/B200_EVIDENCE.json`]

Runtime correctness of the repair, its B200 latency, the stage-depth speedup, and any gain over the recorded board score remain unverified. No official evaluation is available for either decision.

## 1. Problem contract (Math Spec)

Preserve the exact DPS signature `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)`. Write BF16 attention output and FP32 base-2 log-sum-exp directly into the supplied buffers. The operator has 32 query heads, 4 KV heads, and head dimension 128 [card definition]. Query head `h` uses KV head `floor(h / 8)` [derived from the head counts].

Take independent query and KV bounds from the respective offset arrays. Within a sequence, query position `i` can attend to key position `j` when `j < i + 1 + n_kv - n_q`. Apply `sm_scale` to the QK dot products, softmax the eligible logits, and reduce the values using those weights. LSE is the natural-log log-sum-exp of the scaled, masked logits divided by `ln(2)`. Preserve FP32 softmax state and accumulation and the BF16 probability cast on MMA paths. Honor independent strides and repeated offsets.

Empty query slices have no output rows. Empty KV slices produce zero output and negative-infinite LSE. Fully masked rows with nonempty KV produce NaN output and negative-infinite LSE, matching the definition reference.

## 2. Decision DAG + phase order

`M0: D0.1 → D0.2 → M0-gate → M1: D1.1 → M1-gate`

The decision edge is `D1.1 ⇐ D0.1`. `M0-gate` must pass and establish a measured B200 baseline before D1.1 begins. The repaired packed route at its seed depth is the control for the paired experiment.

The original dispatch emitted 15/18 SM100 cubins with stock Triton 3.5.0 [MEASURED, card compiler preflight]. Descriptor bypass emitted 18/18 [MEASURED, offline B200-target compilation]. These results establish compile coverage only.

The first B200 NCU preflight ended with `ModuleNotFoundError: No module named 'packaging'`. The job-local Python path exposes the B200 host’s existing system `packaging` to `safetensors.torch`. Use compiler artifacts and available launch evidence for attribution while NCU is unavailable. The verified B200 clock lock and actual CUPTI device timing are required at both gates.

## 3. Decision details

### D0.1 Gate descriptor routing on host compiler capability

- **Action** — Check once on the host whether the installed `TensorMemoryLayout` supports `col_stride`. Make `_descriptor_eligible` return false when support is absent or uncertain. Let the existing dispatch select `_packed` for the affected large inputs and preserve the short routes. Retain the descriptor path for supported eligible inputs, the existing compiler and runtime fallback, all eligibility and launch guardrails, and the seed's kernel bodies and launch settings.
- **Purpose** — Avoid compiling the unsupported descriptor specialization with stock Triton.
- **Trigger condition** — Apply the cached capability result with the existing input and device predicates. A failed or inconclusive capability check selects the existing packed fallback.
- **Cost** — One host capability check. The device latency effect of routing large inputs through `_packed` is unknown [ESTIMATE].
- **Depends on** — ⇒ D1.1.
- [VERIFY: correctness] Use the full frozen-card evaluator and compare supplemental legal ragged variants against the definition reference.

For the repaired stock-Triton packed route, [SYNC: none] records the absence of an explicit cross-role supply handoff. [GATHER: none] records affine tile loads within ragged sequence bounds supplied by the offset arrays. [PHASE: none] records the absence of staggered same-role consumer warpgroups. The routing repair inherits the seed's data flow and resource topology.

### D0.2 Record the M0 consumption paths and exchange atoms

- **Action** — Record the operand path for each MMA consumer and both access atoms of each shared-memory exchange in the D0.1 control.
- **Purpose** — Establish the operand and exchange topology at seed depth so the paired staging experiment has a route-matched control.
- **Trigger condition** — After the capability repair, collect evidence at the seed settings before the packed-stage trial. Cover each reachable dispatch route and each distinct lowering and consumer path within it. Record the empty-query host return as no launch. Use a supported compiler and eligible input for the descriptor route. If the gate environment cannot launch that route, record the capability evidence and rule N/A for that environment only.
- **Cost** — Probe and disassembly work only. The ledger records shared-buffer ownership and lifetime and the register or tensor-memory residency already present in the control.
- **Depends on** — ⇐ D0.1.
- **Verification** — Request a route-matched B200 probe. Record the job, compiler, launch symbol, specialization and relevant SASS ranges. Trace each MMA operand to its producer and storage space and match both sides of each exchange by buffer and data flow. Correlate accumulator and operand orientations with the lowered layout. The probe verdict is the gate evidence.

**Intermediate consumption-path ledger.** The rows below transcribe the probe notes in `prior/kernel.py` [MEASURED, GB300 launches and B200-target disassembly as reported by the prior]. Confirm them on the applicable repaired B200 control.

| Route and consumer | Accumulator orientation → consumer operand orientation | Ruling, basis and falsification |
| --- | --- | --- |
| `_one_key`, `_tiny` | None | Reduction routes. A matrix instruction in the matched specialization would falsify the no-MMA ruling. |
| `_single_sequence`, PV A | QK owns query rows on M and keys on N. PV A owns the same query rows on M and contracts the key axis. | [SOURCE: smem] Softmax produces BF16 probabilities. The matrix store/load pair changes lane ownership before the HMMA register operand. A direct lane-preserving fragment with no shared round trip would falsify this ruling. |
| `_packed` HMMA, PV A and loop-carried C | QK owns packed query rows and heads on M and keys on N. PV A takes the same M and contracts keys. PV C keeps the output orientation through rescaling and the next update. | [SOURCE: smem] for PV A, whose lane assignment changes through the matrix exchange. PV C stays in registers through rescaling. A direct lane-preserving A path or shared staging of C would falsify the corresponding claim. |
| `_packed` TCGEN05, PV A and loop-carried C | QK scores have packed query rows and heads on M and keys on N. PV A takes the same M and contracts keys. PV C keeps the output orientation. | [SOURCE: TMEM] Scores reach register softmax through `LDTM`. `STTM` writes BF16 probabilities into a distinct tensor-memory A tile that `UTCHMMA` consumes directly in the full and masked paths where emitted. PV C is tensor-memory resident across updates with register rescaling. A shared descriptor for PV A or a different accumulator path would falsify the corresponding claim. |
| `_gluon_long` descriptor, PV A and loop-carried C | QK scores have packed query rows and heads on M and keys on N. PV A takes the same M and contracts keys. PV C keeps the output orientation. | [SOURCE: TMEM] `LDTM` feeds softmax, `STTM` writes the separate BF16 probability tile, and `UTCHMMA` takes tensor-memory A in the loop and drain. PV C stays in tensor memory between updates with register rescaling. A shared descriptor for PV A or a different accumulator path would falsify the corresponding claim. |

**Shared-memory exchange ledger.** Access atoms below come from the same prior probe notes [MEASURED, B200-target disassembly as reported by the prior]. Keep rows separate when a specialization emits a different pair. Record the producer, consumer, and lifetime of any additional exchange found in route-matched SASS.

| Route | Exchange and users | Write atom | Read atom |
| --- | --- | --- | --- |
| `_single_sequence` and `_packed` HMMA | Q and K feed QK A and B | `STS.128` | `LDSM.16.M88.4` |
| Same HMMA routes | V feeds PV B | `STS.128` | `LDSM.16.MT88.4` |
| Same HMMA routes | BF16 probability tile passes from softmax to PV A | `STSM.16.M88.4` | `LDSM.16.M88.4` |
| Same HMMA routes | Row max and sum are exchanged across lanes before PV | scalar `STS` | scalar `LDS` |
| Same HMMA routes | Output layout exchange feeds the epilogue | `STSM.16.M88.4` | `LDS.128` |
| `_packed` TCGEN05 | Q feeds QK A | `STS.128` | `UTCHMMA` shared descriptor |
| `_packed` TCGEN05 | K and V supply QK B and PV B in full and masked paths where emitted | `LDGSTS` | `UTCHMMA` shared descriptor |
| `_packed` TCGEN05 | Output layout exchange feeds the epilogue | `STS.128` | `LDSM.16.M88.4` |
| `_packed` TCGEN05 | LSE layout exchange, where emitted | `STSM.16.M88` | `LDSM.16.M88` |
| `_gluon_long` descriptor | Q supply feeds QK A | `UTMALDG.4D` | `UTCHMMA` shared descriptor |
| `_gluon_long` descriptor | K and V supply QK B and PV B | `UTMALDG.3D` | `UTCHMMA` shared descriptor |
| `_gluon_long` descriptor | Cross-warp rescale predicate | scalar `STS` | scalar `LDS` |

### M0 Gate

- [ ] **Mechanism-verification line** — Verify host capability and route selection with dispatch and compile or launch evidence. On stock Triton, descriptor-ineligible large cases take `_packed`, short cases use their existing routes, and the preflight reproduces 18/18 compile coverage [MEASURED, offline descriptor-bypass preflight]. Check supported and inconclusive capability outcomes and obtain the native launch smoke evidence before submitting the gate.
- [ ] **Mechanism-verification line** — Require a B200 probe PASS for D0.2 with [MEASURED, job …] evidence for each applicable route. Each active MMA consumer must have a traced operand source, and every shared exchange must have both atoms identified on the matching specialization. Use the verdict and route-specific evidence, including the no-MMA rulings. A missing trace or contradiction keeps this line open until resolved on the seed-depth control.
- [ ] [VERIFY: correctness] Require an actual PASS from the unchanged evaluator on all 15/15 card workloads on B200 [card workload count]. Compare both outputs against the definition on supplemental legal ragged variants with unequal lengths, repeated offsets, and strided views. Include empty KV and fully masked rows, and check their expected NaN and infinity positions.
- [ ] Record the repaired baseline on actual B200 with a verified card clock lock and valid CUPTI device spans over the full card. M0 closes only when the mechanism, correctness, clock, and timing evidence are present. Its performance deliverable is the measured control for M1.

### D1.1 Reduce staging in the existing large packed bucket

- **Action** — Change only the compiler pipeline depth of `_packed` in the highest existing query-size bucket from 3 to 2 [seed setting and planned trial]. Use the M0 dispatch, tiles, warp counts, masking, and settings for other buckets.
- **Purpose** — Test whether lower shared-memory pressure improves B200 residency and reduces device latency.
- **Trigger condition** — Begin after `M0-gate` passes and its measured B200 control is available. Identify the targeted cases from the actual packed-bucket dispatch and confirm that matched control and trial runs can isolate the stage change.
- **Cost** — Shallower staging may reduce load overlap [ESTIMATE]. The prior strided B200 binary had a resource limit of one CTA per SM [MEASURED, prior B200 binary]. Residency for the new builds needs fresh evidence.
- **Depends on** — ⇐ D0.1.

### M1 Gate

- [ ] **Mechanism-verification line** — Confirm the timed B200 launches used the intended packed specialization and verify the compiled staging change from 3 to 2 [planned trial]. Compare compiler lowering and shared-memory metadata with M0. When NCU is available, compare shared-memory footprint and CTA residency on the same cases. Reduced footprint and higher residency are hypotheses [ESTIMATE]. While NCU is unavailable, use compiler artifacts to verify staging and record runtime residency as unverified. Resolve any staging or dispatch mismatch before attributing a gain to D1.1.
- [ ] [VERIFY: correctness] Repeat the full-card evaluation and supplemental ragged comparisons from M0. Any correctness failure rejects D1.1.
- [ ] Interleave M0 control and D1.1 trial runs on the targeted B200 cases with the same verified clock lock and unchanged synchronized CUPTI device timer. Compute paired control-to-trial latency ratios and their geometric-mean speedup across the targeted cases, weighting each case equally. Preserve pairing when estimating the 95% confidence interval [acceptance criterion]. Reject D1.1 if the lower bound is at or below 1.0 [acceptance criterion]. Missing or ambiguous evidence leaves the gate open. Report the full-card native reading alongside the targeted comparison for the driver's verdict.

## 4. Known dead ends

| Attempt | Observed outcome | Retry condition |
| --- | --- | --- |
| Descriptor dispatch with stock Triton 3.5.0 and no `col_stride` capability check | The descriptor route failed on the unsupported keyword [MEASURED, card compiler preflight]. | The installed API demonstrates support and the input passes the existing eligibility guards. |

## 5. Global correctness / performance gate

Use the unchanged `eval/bench.py` and `eval/leaderboard.py` with the frozen workloads and standard SOL comparison. The evaluator uses `atol = rtol = 1e-2` and a required matched ratio of `0.99` [evaluator defaults]. The card allows matching negative infinities [frozen workload configuration]. Use the definition reference's nonfinite semantics for supplemental edge cases. Preserve all precision checks, integrity checks, timing windows, and launch guardrails.

Require verified readback of the card clock lock at SM 1500 MHz and memory 3996 MHz [card configuration] and confirm `device_window_basis: cupti_kernel_span`. Record the GPU, clocks, collector, per-workload timings, full-card aggregate, and job provenance. Keep collection, synchronization, and the cold-L2 protocol identical within a pair. Accept performance claims only from measured B200 evidence. Mark unclear timings `[ESTIMATE]`. A missing lock or valid CUPTI measurement blocks performance acceptance.

## 6. Rules

- Deliver D0.1 and D1.1 as distinct changes. Submit each `M<k>-gate` as a separate native gate row with no kernel change. The native driver alone judges optimizer decisions.
- Record each evaluated commit once with its provenance. Build-phase neutral rows carry no timing claim. Label measured performance `[MEASURED, job …]` and hypotheses or uncertain readings `[ESTIMATE]`. Keep clear regressions out of the foundation. These decisions are independent deliveries. For any future declared bundle, record the composite ID and shared budgets and attribute its verdict to the whole bundle.
- Use the supplied milestone, the card's seed, definition reference and public evidence, and the native run's permitted hardware references. Exclude teacher-only archives and hidden optimized implementations. Copied hidden implementation bodies, benchmark-ID or exact-shape dispatch, evaluator edits, and validation or timing bypasses invalidate a delivery. Dispatch by compiler capability and legal input properties.
- Record a verified gate line as PASS. Use N/A only for structurally inapplicable lines. DEFERRED requires a measured same-envelope reference result, measured local non-response with a mechanism explanation, and a named receiving milestone. Resolve all deferred lines at the final gate. Correctness and structural requirements stay binary. A proven unreachable gate requires a metric-by-metric reference comparison and the driver's native `INFEASIBLE` diagnosis. If the decisions are exhausted below the waypoint, report `EXHAUSTED` to the driver.

## Worked Example

In a legal segment with 3 query rows and 2 KV rows [illustrative], the first query row is fully masked, the second sees the first key, and the third sees both keys. Pair this segment with an empty-KV segment and use strided views to exercise the reference edge behavior.

The highest existing packed bucket starts at `total_q >= 4096` [seed configuration]. For a descriptor-ineligible call in that bucket, M0 exercises the three-stage control. M1 compares it with the two-stage build under identical B200 timing conditions. The short routes and lower packed buckets serve as routing and correctness controls.
