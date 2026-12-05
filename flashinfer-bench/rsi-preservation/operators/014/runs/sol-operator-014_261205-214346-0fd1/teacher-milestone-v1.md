# sol-operator-014 milestone

## 0. Problem statement and target

- Operator — batched causal grouped-query prefill over a paged K/V cache, with destination-passing attention output and base-two log-sum-exp.
- Hardware and language — NVIDIA B200 (SM100), Triton. Use the frozen SOL-ExecBench card and its clock and device-window contract.
- target_ms: 0.0000687179
- target_window: device
- Stop threshold — configured by the task and recorded in the governor ledger. The equivalence judge is the full-card geometric mean of per-workload device medians in the board's cold-L2, single-call CUPTI kernel-span window.
- Reference — [MEASURED, frozen board T_b in arch_baseline.json] 0.8024390242047663 ms device geomean. Use this value for the device comparison. The definition's eager reference supplies the correctness answers.

## 1. Problem contract (Math Spec)

- Interface — `run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)`. The frozen card supplies tensor shapes, dtypes and scalar arguments. Write both destinations in place.
- For each request, its two indptr intervals define its query sequence and logical K/V page sequence. For zero-based local query position `i`, query length `Q` and K/V length `K`, the visible prefix length is `clamp(i + 1 + K - Q, 0, K)`. Resolve each visible logical position through `kv_indices`. Contiguous groups of query heads share their corresponding K/V head.
- For a nonempty prefix, form scores `sm_scale * dot(q, k)` over the visible keys. Output is the BF16 softmax-weighted sum of V. LSE is FP32 `logsumexp(scores) / ln(2)`. An empty prefix has exact zero output and negative-infinity LSE. A request with no query rows owns no writes.

## 2. Decision DAG + phase order

- M0 — establish a runnable, fully covered direct-gather seed. Resolve row ownership first, then verify the paged feed and numerics on that ownership. The gate binds the choices to the same destination-passing tree.
- Build order — D0.1 → D0.2 → D0.3 → M0-gate. D0.1 is the first eligible decision on the starting tree.
- Reference observability — the board supplies device timings and the mathematical reference. The architecture baseline has no NCU metrics and NCU preflight failed at import. Use the correctness and compiler-resource probes below for M0.

## 3. Decision details

### M0 — first runnable architecture

#### D0.1 Cover all query rows [VERIFY: correctness]

- **Action** — Start from the checked-in `kernel.py` and make the existing direct-gather path own and write both destinations for every valid query/head, including empty causal prefixes.
- **Purpose** — Establish whole-card launch coverage and exclusive ownership of the two outputs.
- **Trigger condition** — Start here on the seed tree. Submit a launch probe through `PROBE_REQUEST: notes/<name>.py` using the frozen workload views and input/output helpers in `eval/leaderboard.py`. Begin with the historical failure listed in the Worked Example, then exercise the whole card. Synchronize after each call and record the workload and error class. If a CUDA launch or illegal-access error reproduces, use the student's sanitizer probe workflow on the smallest reproducer before changing code. Check request boundary lookup, masked addresses and coverage of both destinations. Repair the evidenced failure in the existing path and repeat the smoke. If the seed already passes, record the result and carry the existing ownership into the gate.
- **Cost** — Work for empty rows consists of stores to both destinations. Sparse ownership also consumes request-boundary lookups and predication. The smoke costs a GPU job and exercises each real launch.
- **Depends on** — None.
- **Ownership contract** — Sparse active work assigns a visible query and K/V-head group to one owner. Empty-row tiles cover exactly the complementary set and write both sentinels. Dense tiles stay within one request and one K/V-head group. Keep singleton paths under the same row contract. Derive dispatch from input dimensions and request metadata.

#### D0.2 Retain the direct paged feed and launch topology [VERIFY: correctness]

- **Action** — Keep one destination-writing launch per nonempty call, with CTA-local direct indexed K/V reads and the seed's sparse, dense and singleton tile families.
- **Purpose** — Preserve the seed's stationarity and launch structure while covering the card's distinct work regimes.
- **Trigger condition** — Apply to every supported request shape. Confirm the corrected ownership reaches the expected branch using the branch settings in the Worked Example.
- **Cost** — Direct reads pay page-index dependency latency and can reread overlapping K/V from different query tiles. Dense tiling increases compiler-allocated shared memory and live accumulators. Empty clearing trades grid work for contiguous destination stores.
- **Depends on** — ⇐ D0.1.
- **Resource topology** — Active work keeps a query/head tile resident across its visible key tiles. Each CTA reads the page IDs for its current operand tile, then issues K and V reads through those IDs. Lanes cooperate within the tile and independent CTAs provide latency hiding. There is no software-managed inter-CTA workspace, producer ring or explicit cross-role handoff. Triton owns any operand staging and dot layout. Check actual launch resources against B200 limits using launched specializations and compiler metadata. The dense offline observation in the Worked Example is a comparison point for diagnosing resource drift.
- **Indirect feed** — [GATHER: serial] for both K and V. The page-index load precedes the dependent operand reads in each tile, with parallel lanes across that tile. Request-interval lookups likewise remain on the current tile's address path. Independent CTAs cover part of that latency.
- **Handoff and consumer phase** — [SYNC: none] [PHASE: none]. The CTA has a cooperative consumer with no dedicated cross-role supply or staggered consumer warpgroups.

#### D0.3 Bind the numerical and destination contract [VERIFY: correctness]

- **Action** — Preserve FP32 online softmax state and accumulation on tiled paths, with the seed's BF16 probability operand for the value dot and exact empty-prefix outputs.
- **Purpose** — Preserve the definition's BF16 result and FP32 base-two LSE across masks, request boundaries and tile tails.
- **Trigger condition** — Every visible-prefix reduction and every empty-prefix write. Check partially visible tiles and rows whose entire tile is masked, as well as singleton intervals and requests with repeated indptr offsets.
- **Cost** — The running maximum, normalizer and value accumulator stay live across key tiles. The transient score and probability tiles occupy compiler-managed storage during QK and PV.
- **Depends on** — ⇐ D0.2.
- **Intermediate consumption-path ledger** — No MMA result is a direct operand of a second MMA. The QK result enters masking and nonlinear normalization. The PV A operand is the newly formed BF16 probability tile, with query/head rows and logical-key columns. The FP32 value accumulator persists across tiles in the CTA. There is no operator-managed shared exchange buffer. Inspect compiler lowering for placement and resource use if the topology or launch probe fails.

### M0 Gate

- [ ] **Whole-machine smoke prerequisite** [VERIFY: correctness] — On the exact tree to be judged, use the card's `load_problem`, `workload_views`, `gen_inputs` and destination-passing `call_impl` to run every frozen workload view at its real shape on the target GPU. Retain one workload result per case and synchronize before counting it. The smoke covers every dispatched specialization. Require the complete workload group to lower and finish, with `PROBE PASS max_diff=n/a` only after all launches succeed. Output comparison belongs to the separate correctness checks.
- [ ] **Whole-machine correctness** [VERIFY: correctness] — Submit `M0-gate` alone. Require the frozen evaluator to pass every configured round on every workload for both `output` and `lse`. Use the complete group with workload filters unset.
- [ ] **Mechanism-verification line, row ownership** [VERIFY: correctness] — In a separate GPU probe, prefill both destinations with NaNs and compare the empty-prefix mask with the frozen causal rule on the card's indptrs. The expected size of the mismatch set is zero [ESTIMATE, exact contract]. Require exact zero and negative infinity on the empty subset and a finite LSE and finite output on every visible row for finite generated inputs. This detects unwritten rows and incorrect empty/visible ownership even if aggregate timing or element-wise match rates appear healthy.
- [ ] **Mechanism-verification line, paged feed** [VERIFY: correctness] — With `stall_long_sb` unavailable in this run, check the indexed feed via a GPU probe on a short supported case. Change the page map between two calls with Q, K, V and request bounds fixed and choose distinguishable pages so both output and LSE must respond. Require both calls to agree with the definition reference under its judge. Retain launch count and resource metadata from the delivered specializations when available. This observes page dependence. Use compiler metadata to investigate a launch-footprint discrepancy.
- Timing — record the full-group device reading and its ratio to the frozen board baseline when correctness passes. M0 closes on smoke, correctness and mechanism evidence. The configured stop threshold is evaluated separately.

**Gate ruling**

- PASS — record the mechanism or criterion and its reading on one line with [MEASURED, job].
- DEFERRED — requires same-envelope measured reference evidence, measured local nonresponse with an explanation, and a named later gate with a falsifiable receiving mechanism. Correctness, structural completion and criteria controlled by M0 are rigid. M0 is the only phase in this patch.
- INFEASIBLE — apply the evidence and stop rules in §6.
- N/A — remove a line only when runtime evidence establishes structural inapplicability. A failed launch or missing correctness evidence leaves the applicable line open.

## 4. Known dead ends

- The student ledger has no completed iteration. The historical coverage failure in the Worked Example is a reproduction priority. Its cause remains open.

## 5. Global correctness / performance gate

- Correctness — use the frozen `eval/leaderboard.py` per-workload tolerance and full round count. The card permits negative infinity where it agrees with the reference. Both output tensors must pass the evaluator's shape, dtype, sanity and numerical checks. Exact empty rows and complete writes are additionally checked by the M0 probe.
- Performance — report the full-group device geomean and `vs_ref_device` in the configured window. The stop line uses §0. A partial group, failed correctness, wrong timer basis or missing launch evidence cannot close M0. Compare resource metadata and timing by workload when triaging an outlier.

## 6. Rules

- Free delivery granularity — any step or DAG-valid bundle may land together. A gate is its own delivery row. Build steps before first green receive NEUTRAL and use local build checks and GPU probes. After green, use the driver's per-delivery evaluation and preserve the best measured tree within the driver noise band.
- Bundle ledger — join ids with `+` and state the shared resource budgets. A bundle receives one ruling. Attribute a failed bundle to the combination until an isolated measurement establishes a narrower failure.
- Failure path — mount each new launch-sensitive mechanism separately with a smoke. If the same bundle FAILs twice in succession, unbundle and isolate the failing member. If a failure-triggered temporary form is used, record `[PLACEHOLDER: <id> → <real form>]` and clear it with `[RESTORED: <id>]` before submitting the gate.
- Evidence — use [MEASURED] with the board, job or diagnostic provenance and [ESTIMATE] with a derivation. Keep historical trial readings distinct from this tree's results.
- Source discipline — read the checked-in workspace `kernel.py`, frozen card and read-only harness, this milestone, and permitted Triton KB and DSL materials. Use the current branch. Oracle source, upstream equivalents, other branches and external kernel bodies are forbidden. Reuse code only with a permissive source licence. Validate under the harness source, frozen-file and correctness checks. A violating delivery is rejected.
- INFEASIBLE — require metric-by-metric reference comparison and measured evidence of the limiting mechanism, or a justified analytic floor when the same-resource reference is unavailable. The stop requires the driver's meta diagnosis with BLOCKED reachability and an optimistic floor above the configured counter-proof margin.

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

- [MEASURED, frozen card metadata] `wl0`–`wl29` form the 30-workload group. The definition has 32 query heads, 4 K/V heads, head dimension 128 and page size 1, so each K/V head serves 8 query heads. The card enables matching negative infinities. The evaluator uses 10 correctness rounds and defaults to `max_atol=0.01`, `max_rtol=0.01` and a `0.99` matched fraction, with card overrides applied by the evaluator.
- [MEASURED, starting-tree source inspection] Seed launch regimes: a single request with 1–4 keys uses a short head-owned path with 2 clear rows per CTA below 512 queries and 4 otherwise, using 4 warps and 1 stage. A single query in a single request with 5–64 keys uses a head-owned power-of-two key tile with 4 warps. Below 256 total keys, the general sparse path uses 32-key active tiles and 4 or 8 clear rows per CTA, paired with 8 or 4 warps respectively at the 512-query cutoff. The dense path uses 128 grouped query/head rows by 64 keys with 4 warps and 1 stage. Tile extent and ownership describe the M0 seed topology. Stage settings are starting values.
- [MEASURED, historical B200 submissions in `prior/official-feedback.json`] Seed submission 107612 scored 0.934669 with 29/30 timed and a runtime error on `wl22`. The later submission 107952 timed 26/30 and also failed that workload. Reproduce `wl22` first on the frozen inputs, then include it in the full smoke. These results motivate the coverage check.
- [MEASURED, frozen `wl22` metadata and host indptr check] Its 10,143 query rows and 37 logical K/V pages give 10,107 empty rows and 36 visible rows by the causal rule. The host ownership model matched that partition. Both classes still require the GPU checks.
- [MEASURED, offline SM100 compilation of the seed] The dense path on `wl11` has 7,938 query rows and 16,403 logical pages. The 128-by-64 specialization reported 65,560 bytes of shared memory in the offline compiler replay. Use this as a diagnostic comparison for that specialization and verify launch completion on B200.
