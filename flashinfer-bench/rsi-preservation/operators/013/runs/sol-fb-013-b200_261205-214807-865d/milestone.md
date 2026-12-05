# sol-fb-013-b200 milestone

## 0. Problem statement and target

- Operator: batched grouped-query attention decode over a paged KV cache. Scope and concrete dimensions are in Worked Example.
- Hardware: B200, SM100, Triton. The run has no measured throughput, bandwidth, or NCU baseline to use for resource gates.
- Timing reference: [MEASURED] the SOL-ExecBench scoring baseline is 0.1180162373 ms (device-window geometric mean, CUPTI kernel span, `arch_baseline.json`). The in-job definition reference supplies the correctness verdict. Evaluation uses `eval/bench.py` and `eval/leaderboard.py`.
- Target: the configured device stop threshold, approximately 0.9515% of the measured reference time [ESTIMATE, ratio of the configured threshold to the archived reference].
- target_ms: 0.0011229168
- target_window: device
- NCU availability: the run's preflight failed to import `packaging`. Use the GPU launch probe and the official correctness verdict for M0 evidence.

## 1. Problem contract (Math Spec)

| Tensor | Logical layout | Dtype |
|---|---|---|
| `q` | batch × query head × head dimension | BF16 |
| `k_cache`, `v_cache` | page × position in page × KV head × head dimension | BF16 |
| `kv_indptr` | offsets delimiting each batch row's slice in the page list | INT32 |
| `kv_indices` | flat list of page IDs | INT32 |
| `sm_scale` | scalar softmax scale | FP32 |
| `output` | batch × query head × head dimension | BF16 |
| `lse` | batch × query head | FP32 |

For each batch row, use the page IDs in its half-open offset interval. Each query head attends to its corresponding KV head under contiguous, equal-sized head grouping. The score for a listed token is the dot product of its key and the query, multiplied by the scale. The output is the softmax-weighted sum of the listed value vectors. The LSE is the base-two log of the sum of natural exponentials of the scores. An empty row returns zero output and negative-infinite LSE.

The destination-passing interface is `run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse)`. Both supplied destinations are written on the input device.

## 2. Decision DAG + phase order

| Phase | Decision order | Closing gate |
|---|---|---|
| M0 | D0.1, with no upstream decision | M0-gate |

## 3. Decision details

### M0 — First evaluated build

#### D0.1 Admit the installed Triton seed through the destination-passing entry [VERIFY: correctness]

- **Action:** Use the installed `kernel.py` as the first Triton delivery and prove that its direct and producer–merge paths launch through the same destination-passing entry on the actual card inputs.
- **Purpose:** Establish a runnable, judgeable foundation that covers indexed KV decode and proves continuity across the split path.
- **Trigger condition:** The lineage has no evaluated build. Select this decision immediately and request the whole-operator launch smoke.
- **Cost:** The direct paths write the supplied destinations in one launch. The split and packed paths allocate FP32 partial vectors and base-two LSEs, then pay for a merge launch and the associated global scratch traffic. The smoke uses the build-phase probe slot.
- **Depends on:** None.

**Seed contract.** Keep the installed shape-selected direct, row-split, and packed-chunk dataflow. Persistence is per program over its assigned token span, with query state local to that program and KV data resolved via the row's page list. The direct path writes to the caller's outputs. In the split paths, the wrapper allocates uninitialized scratch, the producer writes each merge-visible slot (including the empty-slot identities), and the merge writes the caller's outputs. Same-stream launch order publishes those writes.

| Cross-kernel intermediate | Layout and owner | Publication and consumer |
|---|---|---|
| Row-split partial output and LSE | FP32, batch × query head × split, with a trailing head dimension for the vector. The wrapper allocates, and the producer initializes every consumed slot. | Producer global stores followed by same-stream merge global reads. |
| Packed partial output and LSE | FP32, packed slot × query head, with a trailing head dimension for the vector. The wrapper allocates, and the producer initializes every consumed slot. | Producer global stores followed by same-stream packed merge global reads. |

**Build self-check.** Request a GPU smoke probe of the installed entry on the actual card workloads. Run through the routes named in Worked Example, synchronize each call, and report completed launches by workload and route. End with the driver-standard `PROBE PASS` or `PROBE FAIL` verdict and `max_diff=n/a`. If a live call fails, isolate its workload and stage using the student's runtime crash triage and repair the demonstrated defect in the installed seed. Record the smoke certificate in the D0.1 delivery, then submit `M0-gate` as its own row to trigger the full evaluation.

### M0 Gate

- [ ] Entry prerequisite. A whole-operator smoke certificate shows that every delivered Triton kernel lowers and completes its launch through `run` on the card inputs.
- [ ] Correctness [VERIFY: correctness]. The unchanged leaderboard judge passes every workload for both destinations.
- [ ] Mechanism-verification line [VERIFY: correctness]. Verify indexed page feed and partial-to-final continuity using the launch probe's observed route and launch count alongside the judge's per-workload verdict on the direct, row-split, and packed examples in Worked Example. Each workload verdict covers both destinations. A split or packed example must complete its producer and merge and pass for both final destinations. Correctness against the definition's indexed reference exercises the page feed, and a merge that reads the wrong stripe or fails to publish its results fails this check.
- [ ] Record the measured full-group device geometric mean and its ratio to the archived reference. This establishes the M0 performance reading. M0 has no absolute latency acceptance threshold.

Record a clean **PASS** with the job and reading. Leave a missed line open while its local lever responds. **DEFERRED** requires a measured reference pass under the same resource envelope, a measured local non-response with a mechanism explanation, and a named receiving gate whose change can falsify the explanation. **INFEASIBLE** requires the comparison in Rules. **N/A** removes an unexpectedly inapplicable line when structural evidence establishes that it cannot apply. Correctness and completion checks are binary. Close the mechanism check before closing M0, and give every deferred line a final ruling at the last structural gate.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| | | | |

## 5. Global correctness / performance gate

- Use the board's per-workload tolerance and integrity checks from the unchanged evaluator. Check both destinations, including matching negative infinities where the workload allows them. A composition or indexing failure should be investigated at its launch or dataflow boundary before changing precision.
- Record device time only over the complete timed workload set and compare it with the matching device baseline in §0. The smoke distinguishes launch failures from numeric or timing failures. Archived partial-coverage timings do not establish a gate reading.

## 6. Rules

- Deliver at any granularity consistent with decision dependencies. Sub-decisions receive build self-checks and the closing gate is a separate row. Build-phase delivery rows are NEUTRAL. After first green, record the whole-machine reading once per evaluated delivery and reuse the reading for the unchanged tree where the driver permits. Reject independent regressions beyond noise. Bundles record their shared resource budgets and use composite decision IDs for measurement, attribution, and retry.
- Label measured readings with `[MEASURED]` and a job or archive, and analytic predictions with `[ESTIMATE]` and a basis. Keep the destination-passing ABI and admitted resource topology fixed at M0 closure.
- Read the installed seed, the supplied `prior/` metadata and source, the card and harness, and certified hardware KB entries. The prior manifest lists the seed license as unknown. Reuse the already installed seed in place. Copy code from a separate prior only with a permitting license. Oracle and hidden submission sources are forbidden. Public sources may inform descriptions in your own words. Copied public code, harness changes, and workload-identity dispatch are grounds for rejection. Performance dispatch may use actual input properties.
- An INFEASIBLE ruling requires a metric-by-metric reference comparison. If the reference meets the line in the same resource envelope, that does not establish infeasibility. A whole-loop stop requires a meta diagnosis of INFEASIBLE with the reachability counter-proof required by policy.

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

Card scope from `eval/leaderboard/problem.json`: 48 timed workloads, 32 query heads, 8 KV heads, head dimension 128, and page size 1. These are card specification values. The table uses KV index count across the batch, not cache capacity.

| Card workload IDs | Batch | KV index count range |
|---|---:|---:|
| wl0–wl15 | 1 | 2–547 |
| wl16–wl31 | 16 | 1,034–20,911 |
| wl32–wl47 | 64 | 50,902–58,966 |

| Probe example | Expected seed route and launch count [ESTIMATE, inspected dispatch in `kernel.py`] |
|---|---|
| wl3 | Tiny direct, one launch |
| wl11 and wl12 | Grouped direct, one launch each. `prior/REPLAY-EVIDENCE.md` names wl11 as a passing control and wl12 as an archived runtime-error case. |
| wl5 | Row-split producer and merge, two launches |
| wl21 and wl46 | Packed-chunk producer and merge, two launches each |
