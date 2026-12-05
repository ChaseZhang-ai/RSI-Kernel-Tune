# Operator 016 / SOL kernel 225 milestone

## 0. Problem statement and target

Optimize `gqa_ragged_prefill_causal_h32_kv4_d128` on B200/SM100 with stock Triton 3.5 and 3.6. Use the staged card’s frozen SOL evaluator and eager definition judge. The initialized causal-width seed scored **0.9204 and 0.9205**, with all **15** workloads passing and timed [MEASURED, campaign checkpoint before evaluator repairs].

target_ms: 0.000109712
target_window: device

The time target is the configured native task waypoint [ESTIMATE, task configuration]. The separate campaign handoff requires **mean SOL ≥ 0.943486**, the current B200 v1.1 top-ten cutoff [MEASURED, campaign checkpoint], plus the standalone parity replay in §5. Reaching either threshold leaves the other criterion in force.

## 1. Problem contract (Math Spec)

`run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` is standalone destination-passing. Write BF16 output and FP32 LSE directly into the caller’s tensors. Accept valid independent strides for Q, K, V, both offset arrays, and both destinations. Preserve offset views, padding, and the caller’s inputs.

For each request, derive Q and KV lengths independently from their respective offsets. Each Q head uses the corresponding KV head by contiguous head group. For local query row \(i\), a key \(j\) is visible iff \(0\le j<n_k\) and \(j<i+1+n_k-n_q\). Apply the supplied scale to QK, normalize over visible keys, and return the weighted V sum and base-2 log-sum-exp. Preserve FP32 score, normalization and accumulation state and the seed’s BF16 probability operand on the HMMA path. Preserve tail predicates, masked-logit semantics, and the seed’s numerical behavior, including nonfinite inputs.

Empty Q writes nothing. A request with empty KV writes zero O and negative-infinite LSE. A fully masked row with nonempty KV writes NaN O and negative-infinite LSE. Check these edge semantics separately from the frozen card judge.

## 2. Decision DAG + phase order

`D0.1 → M0-gate → D1.1 → M1-gate → D2.1 → M2-gate`

M0 establishes the exact-seed comparator. M1 decides the guarded warp-local route. M2 runs only on a retained M1 route with a provable fully visible prefix. An M1 rollback ends this branch at the exact seed. M2 rollback retains M1. Apply the campaign handoff gate to any eligible keeper.

Use M0’s repaired-harness readings for all comparisons. For route attribution, compare equivalent short specializations under the same compiler. The seed uses a multiwarp short HMMA path with shared exchanges. Establish the matching launch and lowering baseline from seed metadata and compiled artifacts. Keep representative-workload profiler data scoped to the route it actually covers.

## 3. Decision details

### D0.1 Exact seed baseline

- Action: Keep the initialized `kernel.py` byte-for-byte and record its digest. Make the first native GPU observation an ordinary full-card correctness-and-timing run. Establish a matched exact-seed repeat for the noise band. [VERIFY: correctness]
- Purpose: Establish the repaired-harness comparator and verify that the secondary timer adapter actually produces usable readings.
- Trigger condition: First decision, before any code change or auxiliary GPU probe.
- Cost: Full-card control readings. Attribute timer or clock discrepancies to the harness before attributing any change to kernel performance.
- Depends on: None.

The decision measures the existing tree. It introduces no handoff, indirect feed, or consumer schedule. [SYNC: none] [GATHER: none] [PHASE: none]

### M0 Gate

- [ ] [VERIFY: correctness] Record whole-machine launch coverage from the first ordinary full-card run. Every workload must pass both outputs and have positive CUPTI timing with the verified lock in §5.
- [ ] Mechanism-verification line [VERIFY: correctness] — `integrity.timer_consistency` reports `ok`, with positive `events_ms`, `span_ms`, and `wall_ms`, plus populated `event_overhead_ms` and `compared_events_ms`. The prior adapter-error result must resolve to valid events, CUPTI-span and wall-clock observations. Verify the scored timer, window basis and clock readback independently. An unavailable or suspicious diagnostic holds the gate for diagnosis.
- [ ] Archive both full-card records, including unrounded per-workload device medians, the device geomean, the mean SOL, the timer and compiler versions, and observed control spread.

### D1.1 Guarded warp-local short HMMA

- Action: Add one warp-local specialization inside the existing short HMMA regime. Guard on canonical strides for Q/K/V/O/LSE and any alignment the lowering requires. Use only call metadata. Keep the existing causal-width selection, query-tile ownership, fused launch, and exact seed dispatch for every ineligible call. [VERIFY: ncu-direct]
- Purpose: Eliminate CTA shared exchanges in the QK → softmax → PV → store chain. Keep QK operands, BF16 P for PV, and V in warp-local register layouts [SOURCE: RS]. The score reductions and final conversion stay within the warp. [SYNC: none] [GATHER: none] [PHASE: none]
- Trigger condition: M0 passes. The guarded specializations compile on both stock toolchains with zero shared traffic and zero spill loads or stores. Cover every enabled width, unequal lengths, causal tails, and guard misses on independent strided views.
- Cost: Higher register pressure and potentially fewer resident CTAs. Offline canonical cases compiled without shared exchanges or spills, while legal strided wide specializations spilled. Runtime correctness and speed are unmeasured. For the representative shape in Worked Example, a move from about **4.3 µs to 3.5 µs** projects roughly **+0.0011 mean SOL per eligible row** with other rows held fixed [ESTIMATE, frozen card score formula and historical seed timing]. Price the actual eligible coverage against M0.
- Depends on: ⇐ D0.1.

### M1 Gate

- [ ] [VERIFY: correctness] Both the initial full-card candidate and its byte-identical repeat pass and time the whole card. After the first full-card result, verify true guard hits, exact seed routing on guard misses, both DPS outputs, and untouched destination padding.
- [ ] Mechanism-verification line [VERIFY: ncu-direct] — On eligible calls, a single fused launch with one warp per CTA replaces the seed’s four-warp launch. `smem_static` and `smem_dynamic` are zero on the new route [ESTIMATE, seed topology and warp-local design]. Use compiled launch metadata if the default profiler samples another route.
- [ ] [VERIFY: sass-derived] Confirm HMMA register A operands (`mma_a_reg` present for QK and PV) and inspect the corresponding lowering for the BF16 P conversion and absence of shared exchanges. [VERIFY: correctness] Require zero ptxas spill loads and stores and zero local spill accesses on every enabled specialization on both compilers.
- [ ] KEEP only if both matched runs reach **0.9260 mean SOL** and beat the higher M0 score by more than the M0 score spread [ESTIMATE, route acceptance floor]. Each eligible row must improve beyond its control spread. A repeatable fallback-row slowdown beyond its control spread or a miss on any gate line means **REVERT to M0**.

### D2.1 Simplify masking over a fully visible prefix

- Action: Within the retained warp-local route, specialize the aligned prefix that is visible to every valid row of a CTA. Derive that bound from the first valid query row. Keep the existing row-dependent predicate for the suffix, retain all bounds predicates, and preserve the single launch, dot widths and normalization. [VERIFY: correctness]
- Purpose: Reduce score-mask predicate work after shared exchange has been removed. [SYNC: none] [GATHER: none] [PHASE: none]
- Trigger condition: M1 is kept, the prefix is nonempty on eligible calls, and the compiler can remove row-dependent comparisons from the prefix without adding a dot or a second softmax.
- Cost: Extra specialization or selection can consume the savings. Expect a smaller gain than M1 [ESTIMATE, predicate work only].
- Depends on: ⇐ D1.1.

### M2 Gate

- [ ] Mechanism-verification line [VERIFY: correctness] — Check compiled IR against M1. The prefix path has no row-dependent causal comparison, the suffix retains it, and dot count and launch count match M1. Test empty prefix, partial suffix, unequal lengths, fully masked rows, and tails against the definition and the retained route.
- [ ] KEEP only if two matched whole-card readings pass and time every row, both mean SOL readings beat the higher M1 reading by more than the M1 score spread, at least one affected median improves beyond its control spread, and no row regresses beyond its control spread on both runs [ESTIMATE, repeatability rule]. A mechanism, spill, correctness, or performance miss means **REVERT to M1**.

## 4. Known dead ends

- The tiny SIMT one-visible-key shortcut regressed every targeted six-token case [MEASURED, campaign checkpoint]. Keep the tiny and single-key routes outside this experiment.
- Unguarded warp-local HMMA spilled on legal arbitrary-stride specializations with wide causal tiles [MEASURED, offline compiler observations on both stock toolchains]. Those layouts use the exact seed route.
- A short CTA that grouped query heads to share K/V loads reduced grid coverage and lost on every targeted case [MEASURED, prior full-card comparison]. Leave head ownership alone in this branch.

## 5. Global correctness / performance gate

- The frozen per-output bound is `0.01 + 0.01 × abs(reference)` with matched ratio at least `0.99` unless the card specifies an override [ESTIMATE, evaluator configuration]. Keep dtype, shape, nonzero and nonfinite checks, including the card’s matching-negative-infinity allowance.
- Use the complete **15-workload** group, verified **1500/3996 MHz** SM/memory clocks, seed **200**, **10** warmups and **50** timed calls [ESTIMATE, frozen protocol]. Preserve shifted buffers, cold L2 and the single-call CUPTI span. Match the accepted CUPTI collector across controls and candidates. Record the device geomean against `target_ms` and the arithmetic mean of the frozen per-workload SOL scores against the campaign cutoff. Event and wall readings are diagnostics.
- Stage only after a local crossing of **0.943486** [MEASURED, campaign cutoff], with every workload passing and timed, followed by the required exact standalone DPS parity replay of the byte-identical candidate on the B200 v1.1 stack. Require full correctness, timing coverage, matching clocks and CUPTI protocol, and the campaign threshold on replay. Hand the verified artifact and evidence to the centralized staging owner.

## 6. Rules

- Work in DAG order under the native driver and lock. Keep each gate a separate record. A no-code row may cite an existing reading only when it identifies the exact tree and repaired harness. Use the first full-card run for initial smoke coverage and put auxiliary GPU probes after full-card timing.
- Keep one structural change per attempt. Mount any new high-risk mechanism independently. After two whole-machine failures on the same bundle, unbundle before another attempt. Record `PASS`, `DEFERRED`, `INFEASIBLE`, or structurally applicable `N/A` for each gate line. Deferral requires a measured comparable reference, a measured local nonresponse with an explanation, and a named receiving phase. Resolve all deferrals at the final structural gate. Support any infeasibility claim with a measured comparator or a derived bound and return it to meta.
- Mark measurements with their evidence and projections with their assumptions. Use the supplied seed and permitted licensed sources for original implementation. Keep dispatch independent of workload identity, test data and score. Preserve the frozen evaluator, standalone ABI and timed boundary.

## Worked Example

The card specifies **32** Q heads, **4** KV heads, and head dimension **128** [ESTIMATE, frozen definition]. For a canonical **34 × 34** short request, a **16**-row query tile gives the seed’s **16, 32, 64** causal width sequence [ESTIMATE, seed width rule]. The second query tile starts at local row **16**, so keys **0–15** form a fully visible prefix and later keys retain row-dependent masking [ESTIMATE, causal bound]. The canonical warp-local build used **148** registers per thread with zero spills on both stock compilers [MEASURED, offline compilation]. Treat the register count as an observation and use the same exact seed fallback for a noncanonical view.
