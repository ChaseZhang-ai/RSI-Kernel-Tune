# RMSNorm milestone

## 0. Problem statement and target

- Normalize BF16 activation rows independently and apply a shared BF16 weight vector. The destination-passing Triton entry is `run(hidden_states, weight, output)`.
- Hardware is the NVIDIA B200 (Blackwell SM100) in `arch_baseline.json` and `loop.toml`. The B200 aligned wide-memory path and its stride-aware route are specified in D0.1.
- [MEASURED] The SOL-ExecBench scoring reference `T_b` is **0.009170267872262413 ms** as a device-time geometric mean of the full workload group, with basis `cupti_kernel_span` (`arch_baseline.json`). The definition reference is the numerical judge.
- [ESTIMATE] The configured goal is about **7.56×** faster than that scoring reference. The governor ledger supplies the target. M0 records the first same-window seed reading for comparison.

target_ms: 0.0012134203
target_window: device

## 1. Problem contract (Math Spec)

- Inputs are a BF16 activation matrix `X` of shape `[B, H]` and a BF16 weight vector `W` of shape `[H]`. Write BF16 outputs into the caller's `[B, H]` buffer. The weight is shared across rows.
- For each row `b`, let `s[b] = rsqrt(epsilon + sum_j(FP32(X[b,j])^2) / H)`. Write `Y[b,j] = BF16((FP32(X[b,j]) * s[b]) * FP32(W[j]))`. The definition fixes the epsilon listed in the Worked Example.
- Preserve the stride-aware behavior of the entry and the empty-batch no-op provided by the staged seed. The caller owns the output allocation and the current CUDA stream.

## 2. Decision DAG + phase order

- **M0 — Stage and certify the existing fused seed.** `D0.1 → D0.2 → M0-gate`. The launch geometry depends on the fused row statistic and output-ownership contract, so the checkpoint covers both together.
- Use the staged `kernel.py` as the M0 delivery tree. If it already conforms, record D0.1 with a notes-only checkpoint citing the seed identity and the GPU smoke/dispatch probe. Record D0.2 with the staged schedule and register evidence before submitting `M0-gate` as a separate acceptance row.

## 3. Decision details

### M0 — Fused row normalization

#### D0.1 Stage the existing Triton dispatch and fused data flow

- Action: Stage the existing destination-passing Triton seed with independent row statistics, disjoint output ownership, and a single fused launch per nonempty invocation.
- Purpose: Establish a runnable comparison tree and certify both the sharded row route and the aligned streaming route before pricing changes.
- Trigger condition: The iteration ledger has no certified starting decision. Use sharded rows for the seed's small dense regimes, row tiles for its aligned, contiguous large regime on a supported GPU, and the stride-aware row route for the other nonempty inputs.
- Cost: Sharded CTAs reread activations and repeat the full row reduction to expose parallel stores. Streaming CTAs retain packed activations and weights through the row reductions and guarded writeback, increasing the live register payload. The stride-aware route trades wide accesses for address generality.
- Depends on: None (DAG root).

**Algorithm contract.** The same launch computes the full-row FP32 statistic, applies the weight, and writes BF16 output directly. The sharded route splits exclusive output ownership along columns. Each owner reduces the entire input row. The streaming route assigns a tile of independent rows to a CTA and shares the weight tile across its rows. The strided route gives each row to one CTA. The cross-kernel intermediate ABI is empty.

**Hardware and resource topology.** CTAs own the row/shard or row tile through writeback. Threads act cooperatively, with no separate supply role. The streaming path uses aligned packed accesses and FP32 packed arithmetic. Its partial tail must use an in-range load row and suppress out-of-range stores. Activation data needed for writeback stays resident through the local reduction. Partial sums stay live up to the row reduction, and only the row scale is needed from the statistic during the epilogue. There is no explicit exchange buffer outside the compiler's CTA reduction lowering. The MMA-to-MMA intermediate consumption-path ledger is empty. The launch topology below is the fixed contract. Compiler settings in the Worked Example are seed starting values. [SYNC: none] [GATHER: none] [PHASE: none]

**Verification channel.** [VERIFY: correctness] The official judge verifies the fused numerical contract. Use the GPU dispatch probe below for the resource-topology predicate.

#### D0.2 Certify the reduction schedule and segmented live-register budget

- Action: Pair each staged route's load, reduction, and writeback order with the corresponding fragment coexistence and non-accumulator register caps in the Worked Example.
- Purpose: Verify that the reduction hands off the row scale while preserving the resident writeback payload within the staged B200 resource envelope.
- Trigger condition: D0.1 has certified the staged dispatch. Apply the segment bill to every observed row-route specialization and both aligned streaming tail classes.
- Cost: Carrying the owned activation through reduction consumes registers. Early weight issue on the row routes overlaps that payload and the reduction state. Deferred weight issue on the streaming routes shifts the weight payload to writeback. The guarded stream also carries tail-address and store-eligibility temporaries.
- Depends on: ⇐ D0.1.

**Ordered segment contract.** The segment boundaries apply per launched specialization. The order and coexistence below are transcribed from the B200 JIT binaries cited in the Worked Example.

| Segment | Sharded and stride-aware row routes | Aligned streaming route |
| --- | --- | --- |
| A — load through local square accumulation, ending before the first reduction shuffle | Issue the activation loads and accumulate local FP32 square partials. The owned activation, activation fragments still feeding the local statistic, and address temporaries may coexist with the running partials. Shards consume the other owners' fragments here. | Issue the packed activation load, accumulate local FP32 partials, and fold the packed partials before the first shuffle. The resident activation, unpacking temporaries, and addressing state coexist with the partial chains. The guarded tile uses an in-range load row. |
| B — CTA reduction, from the first reduction shuffle through reciprocal square root | Issue the shard's or row's weights during the CTA reduction. The owned activation, arriving weights, addresses, and statistic partials may coexist. The full-row statistic produces the scale consumed by writeback. | Reduce across the row while retaining the activation fragment and address state. Weight issue follows the completed scale. |
| C — writeback, after reciprocal square root through the last store | The owned activation and weight fragments, row scale, addresses, and computed or converted output fragments may coexist until their final use. Store only the owned columns. | Issue the shared weight tile and combine it with the resident activation and row scale. Weight, activation, scale, output fragments, and addressing or tail-guard state may coexist. Complete the packed store and suppress it for out-of-range rows. |

**Lifetime and spill rule.** The reduced statistic ends at scale formation. BF16 conversion ends the widened result's lifetime for each output fragment. If the live-set cap is exceeded or spill traffic appears, retire any widened result held past conversion first, then shorten addressing and unpack temporaries to their final use without changing the issue order. If either predicate still misses, record the exact specialization and segment as a contract failure. A different schedule or envelope is an [ESTIMATE] candidate pending a measured price.

**Verification channel.** Use the staged B200 binary live-range bill and dispatch probe verdict. [VERIFY: correctness] The existing judge continues to verify the reduction and writeback result. [SYNC: none] [GATHER: none] [PHASE: none]

#### M0-gate — Gate checklist

- [ ] **Entry prerequisite — whole-machine smoke certificate.** Request a GPU probe against the staged entry with preallocated BF16 destinations. Invoke and synchronize at every official shape. At a streaming-size batch, also smoke the stride-aware route with a strided view and an unaligned contiguous view. Record `PROBE PASS max_diff=n/a` when the checks succeed. Numerical comparison belongs to the closing gate.
- [ ] **Correctness** [VERIFY: correctness]. The existing SOL-ExecBench evaluator must PASS the entire configured workload group under §5.
- [ ] **Architecture conformance and mechanism-verification line (GPU probe verdict).** In the smoke job, collect a GPU kernel activity trace around one warmed invocation per official workload, with allocations and warm-up outside the capture. Compare the launched kernel family and grid/block geometry with the staged source contract in the Worked Example. Expect exact agreement, including one kernel activity per call [ESTIMATE, staged seed launch footprint]. Check both streaming tail classes and the sharded cases. The stride-aware smoke calls must dispatch the unsharded row route. A different route, launch geometry, or extra kernel activity falsifies the launch contract. Record the observed footprint and the job's probe verdict. The scoring reference supplies device time and the staged prior supplies the structural comparison, since the run has no NCU footprint.
- [ ] **Reduction schedule and live-set conformance (GPU probe verdict).** For each measured specialization in the Worked Example, have the probe identify the compiled binary selected on B200. A matching binary SHA-256 prefix reuses the staged bill. For a different prefix, read the selected binary's issue order and live ranges in the probe and compare each segment with D0.2 and its measured cap. Report fragment coexistence, peak non-accumulator live words, and whether the binary has local spill loads or stores. A mismatched order, forbidden coexistence, over-cap segment, or local spill access falsifies the contract. Record the probe verdict with the binary evidence.
- [ ] **Record the baseline comparison.** Record the complete group device-time geometric mean and its ratio to `T_b` using the same window. This is diagnostic at M0. File this gate as its own row once the smoke certificate and dispatch probe have passed.

**Gate rulings.**

| State | Ruling |
| --- | --- |
| PASS | Record the observation and its `[MEASURED, job …]` provenance in one line per passed predicate. A correctness pass alone leaves a missed mechanism line open. |
| DEFERRED | For an eligible metric, require measured reference reachability in the same resource envelope, measured local non-response with a mechanism explanation, and a named later gate whose change can falsify the explanation. Re-establish the conditions at each hop. The last structural gate must close each deferred line or obtain the final INFEASIBLE ruling. Correctness and structural conformance are binary, and M0 has no receiving gate. |
| INFEASIBLE | Give the metric-by-metric reference comparison and use the stopping rule in §6. Record the unresolved line for meta diagnosis. |
| N/A | Remove a line only if runtime evidence establishes that it is structurally inapplicable. |

## 4. Known dead ends

- The iteration ledger is empty. Iteration zero exhausted because the milestone was absent. There are no measured optimization failures in this run.

## 5. Global correctness / performance gate

- Run the card's destination-passing correctness evaluator over the full group. The harness uses allclose-style error bounds and the required matched fraction given in the Worked Example. The harness's nonfinite and all-zero-output sanity checks also apply.
- Use the workload-group geometric mean of device kernel spans for the performance comparison against the board's `T_b`. Incomplete workload timing invalidates the group reading. The goal in §0 is the run's stop threshold. The M0 performance reading establishes the candidate baseline.

## 6. Rules

- Deliver decisions in phase order and keep the signature and resource topology frozen once M0 is accepted. Build substeps use local self-checks and the driver records them as NEUTRAL before first whole-machine green. Submit the gate on its own, on the tree covered by the smoke certificate.
- After green, use the driver's measured KEEP/REVERT ruling for each independent delivery. Record decision IDs and shared resource budgets for bundled deliveries. Attribute a bundle's result to the bundle and unbundle when isolating a failure. Smoke newly introduced high-risk runtime mechanisms individually. If the same bundle fails twice, unbundle it before retrying and use the driver's placeholder ledger for any temporary form.
- Mark observed numbers `[MEASURED]` with their source and predictions `[ESTIMATE]`. Cite fixed specification constants and source settings at their point of use.
- Allowed sources are the staged student tree and its evaluation files, declared `prior/`, the milestone and run evidence, and the Triton SM100 hardware KB. The staged seed is already present in `kernel.py`. `prior/SOURCES.json` lists its license as unknown, so preserve the staged file in place and require confirmed licensing for code imported from a prior. Oracle implementation paths and withheld solution trees are off limits. The harness rejects copied implementation bodies, including public online code copied into the milestone, KB, or probes.
- INFEASIBLE requires a metric-by-metric reference comparison. A reference that meets the metric with the same resources is insufficient grounds. Stopping requires meta's `cause_class: INFEASIBLE` diagnosis with BLOCKED reachability and a certified optimistic floor above the configured policy margin.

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

- [ESTIMATE, fixed contract values from `eval/leaderboard/problem.json`] `H=2048` and `epsilon=1e-6`.
- [ESTIMATE, fixed judge settings from `eval/leaderboard.py`] An element matches if `abs(output-ref) <= 0.01 + 0.01 * abs(ref)`. The required matched fraction is `0.99` for each official workload, with the unmodified judge's sanity checks.
- [ESTIMATE, staged `kernel.py` dispatch settings] For contiguous input, weight and output, the small-batch cutoffs are `B <= 6`, `B <= 34`, and `B <= 79`, with `(shards, warps)` of `(4, 8)`, `(4, 4)`, and `(2, 4)`, respectively. Larger batches use the streaming route when each pointer is aligned to `32` bytes and the CUDA device major is at least `10`. The stream tile has `2` rows with `8` warps. Other nonempty cases use `(1, 4)` and the tensors' actual strides. The seed starts with `num_stages=1` and compiler FP fusion disabled. A warp contains `32` threads.
- [MEASURED, prior official B200 result] `prior/official-feedback.json` records submission `106629` at `7/7` timed and `0.677491` SOL. The staged `kernel.py` matches `prior/kernel.py` byte for byte. The prior result is historical evidence. Obtain the M0 reading in this run.

| Workload | Batch from definition | `T_b` ms [MEASURED, board] | Seed kernel, grid and block size [ESTIMATE, staged-source footprint] |
| --- | ---: | ---: | --- |
| wl0 | 6 | 0.005184 | `_rms_rows`, `(6, 4, 1)`, 256 threads |
| wl1 | 1 | 0.006272 | `_rms_rows`, `(1, 4, 1)`, 256 threads |
| wl2 | 34 | 0.0051045 | `_rms_rows`, `(34, 4, 1)`, 128 threads |
| wl3 | 79 | 0.005088 | `_rms_rows`, `(79, 2, 1)`, 128 threads |
| wl4 | 16254 | 0.0401125 | `_rms_stream`, `(8127, 1, 1)`, 256 threads, even tile |
| wl5 | 12383 | 0.03184 | `_rms_stream`, `(6192, 1, 1)`, 256 threads, guarded tail |
| wl6 | 64 | 0.0050565 | `_rms_rows`, `(64, 2, 1)`, 128 threads |

- [ESTIMATE, staged-source footprint] Table inputs are contiguous and aligned as specified above. The stride-aware launch grid is `(B, 1, 1)` with `128` threads.

**D0.2 B200 architecture measurement.** [MEASURED, B200 dispatch job 1796482107 and Triton 3.5.0 B200 JIT cache] The dispatch job verified the staged routes. The bill is from `nvdisasm` live-range analysis of the corresponding SM100 cache binaries, with the source SHA-256 matched to `prior/SOURCES.json`. Each cap is the segment maximum of the live per-thread 32-bit GPR words after excluding only words positively identified as square or reduction partials. Unclassified GPR words, addresses, and the row scale count toward the cap. Uniform registers and predicates are outside the GPR count. The cache binaries have no local spill loads or stores. The SOL-ExecBench scoring reference supplies the timing baseline in §0.

| Staged specialization | A cap [MEASURED] | B cap [MEASURED] | C cap [MEASURED] | B200 cubin SHA-256 prefix |
| --- | ---: | ---: | ---: | --- |
| Dense sharded, wl0 / wl1 | 12 | 9 | 9 | `6466f44c7886b04a` |
| Dense sharded, wl2 | 19 | 13 | 13 | `2ec2b7c6de735dac` |
| Dense sharded, wl3 / wl6 | 17 | 19 | 20 | `d99a48ba03a43d36` |
| Stride-aware, strided smoke view | 25 | 40 | 42 | `338f07b59755c4f4` |
| Stride-aware, unaligned contiguous smoke view | 25 | 40 | 42 | `a292a913bb23d811` |
| Aligned streaming, even tile wl4 | 24 | 24 | 29 | `36941a0bf04472f4` |
| Aligned streaming, guarded tile wl5 | 23 | 27 | 30 | `4fab24cb70f9199c` |
