# Paged causal grouped-query attention prefill milestone

## 0. Problem statement and target

- Deliver Triton paged causal GQA prefill through the frozen SOL-ExecBench destination-passing card in `eval/leaderboard/problem.json`. The call produces BF16 attention output and FP32 base-two log-sum-exp.
- **Timing reference** — SOL-ExecBench scoring baseline \(T_b\), B200 full-group device geomean **0.8024390242047663 ms** [MEASURED, `arch_baseline.json`, CUPTI kernel span]. The archive contains a group timing and no per-kernel profile. **Correctness reference** — the card's FP32 definition, exercised by `eval/bench.py`. The same-job timing reference is disabled by the card.
- **Target** — the explicit device-window override from `task/task.toml`. The equivalence judge uses the full-group device geomean in the same per-call CUPTI window. See the Worked Example for scope and the relation to \(T_b\).
- **Hardware** — develop on GB300/SM103 and qualify portable Triton source for official B200/SM100. Use the device's queried capability and SM count for resource-sensitive choices. The local stack can check SM100 compilation. Official B200 execution on the pinned grading stack establishes correctness, timing coverage, and score. Source for the platforms and release profiles is `prior/HARDWARE.md`.

target_ms: 0.0000687179
target_window: device

## 1. Problem contract (Math Spec)

| Name | Layout and type |
| --- | --- |
| `q` | BF16, [packed query token, query head, head channel] |
| `k_cache`, `v_cache` | BF16, [physical page, token within page, KV head, head channel] |
| `qo_indptr`, `kv_indptr` | Int32, packed query and logical page intervals per request |
| `kv_indices` | Int32, logical page ordinal to physical page ID |
| `sm_scale` | FP32 scalar |
| `output`, `lse` | Caller-provided BF16 [query token, query head, head channel] and FP32 [query token, query head] |

- Contract signature `run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)`.
- Each query head uses its proportional contiguous group's KV head. Within a request, zero-based query ordinal \(i\) is right-aligned to the KV history. For \(Q\) queries and \(K\) logical KV tokens, the visible prefix length is \(\max(0,\min(K,i+1+K-Q))\). Resolve each visible logical token through the request's page interval and the page table.
- For nonempty visibility, \(s_j=\mathrm{sm\_scale}\,\langle q_i,k_j\rangle\), \(p_j=\exp(s_j)/\sum_t\exp(s_t)\), \(\mathrm{output}=\sum_jp_jv_j\), and \(\mathrm{lse}=\log(\sum_j\exp(s_j))/\log(2)\). Empty visibility gives exact zero output and negative-infinite LSE. Empty query intervals own no stores.

## 2. Decision DAG + phase order

| Phase | Construction order | Closing gate |
| --- | --- | --- |
| M0 | Frozen card ABI and seeded workspace `kernel.py` → D0.1 construction and smoke on the delivery tree | M0-gate |

The starter architecture is readable in the operator's prior inventory and is already present in the workspace. Its source establishes starting choices. The archive in §0 supplies timing only, so launch expectations below are derived from the starter dispatch [ESTIMATE]. The prior submission's incomplete B200 timing record is provenance for smoke coverage in the Worked Example.

## 3. Decision details

### D0.1 Establish the runnable paged-prefill foundation

- **Action** — Qualify the seeded Triton destination-passing entry across its singleton, short-history, and packed long-history paths, fixing only failures of this contract and recording the first delivery on the smoke-tested tree. [VERIFY: correctness]
- **Purpose** — Establish complete causal coverage and a fixed launch topology before interpreting performance. Give each valid query/head output a unique owner and write both destinations for every owned row, including empty visibility.
- **Trigger condition** — The first segment has no delivered decision and no correctness reading. Inspect the existing dispatch in `kernel.py` before editing. If it already implements the contract, execute the smoke and record D0.1 with its probe evidence on the seeded tree.
- **Cost** — For the packed path, two BF16 scratch arrays live from gather to attention. The payload of each is number of logical KV tokens × KV heads × head dimension × BF16 element size [ESTIMATE, §1 and the starter layout]. The short and singleton paths keep the page dependency inside their sole launch.
- **Depends on** — None. Prerequisites are the frozen problem card, the supplied `kernel.py`, and the standard GPU job environment.

**Algorithm contract**

| Dispatch regime | Ownership and data flow |
| --- | --- |
| Singleton dispatch | A CTA owns one query head and directly gathers its visible K/V pages. Use FP32 reductions for logits, normalization, and accumulation. |
| Short history | A CTA owns a query position and KV-head group, or a tile of empty-visible query positions. Grouped query heads reuse the same K/V. Direct indexed loads feed the reduction or tiled attention. The empty-visible tiles write both sentinels. |
| Long history | A gather launch packs both K and V in logical order, then a query-tile CTA for one KV-head group consumes the packed arrays on the same stream. Queries and output statistics are CTA-local while keys and values stream. Causal visibility and request ownership govern the epilogue. |

- **Cross-kernel intermediate ledger** — The `run` wrapper allocates uninitialized packed BF16 K and V scratch ordered [KV head, logical KV token, channel]. The gather owns and writes every valid slot using ordinary global stores, with no zeroing step. The following attention launch reads packed tiles via descriptors. Same-stream launch order publishes both tensors. Padded and out-of-request keys contribute nothing to normalization or output.
- **Precision and live sets** — Keep the row maximum, normalization sum, and output accumulator in FP32 across key tiles. The query and current K tile feed score accumulation, then the row statistics and current weights feed value accumulation with the V tile. The tiled paths use BF16 weights for the value dot and retire the FP32 score tile after forming the weights. Accumulation and final LSE remain FP32, and the output is cast to BF16 at the destination.

**Resource-topology contract**

- Use the starter's CTA roles, tile choices, and warp counts from the Worked Example [ESTIMATE, starting values from source]. The packed path exchanges K/V through global memory. The attention CTA owns any operand staging through Triton lowering. Retain one consumer cohort per CTA, with the current key tile's operands ready before their dot consumes them. The starting stage count is a compiler setting. The compiled prologue depth, instruction schedule, shared-memory access atoms, and register allocation are unmeasured.
- **Intermediate consumption-path ledger** — In both tiled paths the score's logical ownership is [query row/head, key ordinal]. The value dot consumes softmax weights in the same orientation. Softmax and conversion change the fragment representation, so logical orientation alone does not establish a register alias. Leave the CTA-local fragment exchange to the compiler, with no explicit user-managed shared exchange buffer in the inventory. A launch or correctness failure on the chosen target falsifies that lowering for this build and calls for inspecting the actual compiler artifacts.
- [SYNC: none] [ESTIMATE, starter source] There is no explicit cross-role producer/consumer warp handoff. The packed path's inter-kernel handoff uses stream order. Descriptor staging internal to the compiler is part of the compilation and launch smoke.
- [GATHER: serial] [ESTIMATE, starter source] A direct gather or the packing CTA reads page IDs before issuing their dependent K/V accesses. Indexed tiles issue those lookups as a batch within the consuming CTA. The packed attention loop reads affine scratch offsets. There is no evidenced independent cross-stage page-ID prefetch.
- [PHASE: none] [ESTIMATE, starter source] Each CTA uses one consumer cohort. No same-role consumer staggering is required.

**M0 Gate — checklist**

- [ ] **Whole-machine smoke prerequisite** — Use `PROBE_REQUEST: notes/m0_smoke.py` on the delivery tree. Use the frozen card's `load_problem`, `workload_views`, `first_inputs`, and `allocate_outputs` helpers. Run the real DPS entry for the Worked Example smoke cases, synchronizing each call. Each delivered kernel must lower and complete its launch. Include the job and the per-case launch results in the certificate, with `PROBE PASS max_diff=n/a` after all checks pass. This is a launch check before numerical comparison.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — In the smoke job use the PyTorch CUDA activity trace to capture the candidate kernel names and counts after warmup. Prepare the inputs and caller-provided destinations outside the capture. Require one kernel for singleton and short dispatch, and a gather followed by one attention kernel for long dispatch [ESTIMATE, launch counts derived from the source dispatch]. This verifies which dispatches use a separate packed-K/V handoff. Cite the measured trace in the gate record.
- [ ] **Indexed feed and handoff continuity** [VERIFY: correctness] — The unscoped correctness run must pass on the frozen page tables, including the long-history case, with both destinations judged. If attribution is needed, permute physical pages and remap the page IDs in a diagnostic probe to check that logical results are preserved. The `stall_long_sb` latency signal is advisory when available. This run has no usable NCU reference band or per-iteration census.
- [ ] **Full-group correctness and timing coverage** [VERIFY: correctness] — Submit `decision_id: M0-gate` alone after D0.1 and a passing smoke on that tree. Require §5 correctness and complete device-window timing for the frozen group. M0 performance is recorded without an absolute latency acceptance line.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
| --- | --- | --- | --- |

The trajectory is empty. Iteration zero exhausted on the absent milestone before launching a student evaluation (`run.log`).

## 5. Global correctness / performance gate

- Run the frozen `gpu_entry.sh` evaluation without a workload filter. Pass shape, dtype, sanity, and the card's SOL tolerance independently for `output` and `lse` on every workload. Use the frozen thresholds in the Worked Example. For mismatches, check right alignment, request boundaries, KV-head ownership, page-table addressing, and empty visibility before precision changes.
- Record one valid CUPTI device span reading per workload as aggregated by the card, with matching workload labels and basis. Reduce the per-workload medians by geometric mean. Investigate missing activity as a timing-coverage failure, separately from the correctness verdict. Do not substitute a scoped, event-clock, or local preflight result for the official full-group reading.

## 6. Rules

- Deliver decisions in phase order. Build sub-steps use compile and probe self-checks, with NEUTRAL rows before green under the driver’s build rules. Delivery granularity is free. Submit each gate as a separate record. After green, record each delivered tree's evaluation or reused reading and revert clear regressions outside a declared companion group. List shared resources and knobs for bundled changes, join their IDs with `+`, and attribute any failure to the submitted bundle. Freeze the DPS signature and resource topology after the M0 gate.
- Mount launch-sensitive mechanisms individually and repeat smoke on each mount. If the same bundle fails the whole-machine run twice, unbundle and isolate the failing mechanism. Use the driver’s placeholder and restoration ledger for any temporary form. Clear that ledger before submitting the gate.
- Mark measured facts with [MEASURED] and their source or job, and mark analytic expectations with [ESTIMATE] and their derivation. PASS records one evidence line per criterion. N/A removes a structurally inapplicable line discovered at runtime. DEFERRED requires measured reference reachability in the same envelope, measured local nonresponse with a mechanism explanation, and a named receiving gate and falsification check. The final gate must resolve all deferred lines. Correctness and architecture completion are rigid. A metric-by-metric reference comparison is required to claim INFEASIBLE. Only the meta diagnosis can stop the loop on a BLOCKED reachability proof with `floor_opt > target × 1.20` [ESTIMATE, policy threshold].
- Read the seeded `kernel.py`, frozen card under `eval/`, operator `prior/` inventory, and certified `hw_kb/triton/` entries. Public material may inform an independently written, GPU-certified mechanism. Reject copied public implementation code, code imported from prior entries without a permitting license, teacher-only oracle or recon material, and edits to the frozen card, reference, or timing harness. The bundled prior source is marked license unknown in `prior/SOURCES.json`. Use the workspace seed in place.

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

- **Frozen group** — `wl0`–`wl29`, 30 workload views, with 32 query heads, 4 KV heads, head dimension 128 and page size 1 (`eval/leaderboard/problem.json`). The head group ratio is 8 [ESTIMATE, 32 ÷ 4 from the card]. The explicit target implies about 11,677× the archived architecture reference [ESTIMATE, §0 reference divided by the configured override].
- **Frozen SOL tolerance** — A minimum matching fraction of 0.99 per tensor under \(|x-y|\le 0.01+0.01|y|\), with matching negative infinities permitted and all other nonfinite values rejected (`sol_tolerance` and `sol_sanity` in `eval/leaderboard.py` and each card workload's override).
- **Hardware profiles** — GB300 SM103, 152 SMs, local PyTorch 2.10.0 and stock Triton 3.6.0. B200 SM100, 148 SMs, official PyTorch 2.9.0 and FBTrition 3.7.1. These are the supplied platform and compiler qualifications in `prior/HARDWARE.md`.

| Dispatch regime | Starting parameters [ESTIMATE, extracted from the supplied `kernel.py`] | Real smoke cases [frozen card axes] |
| --- | --- | --- |
| Singleton | One request and one query with 3–64 total keys. One CTA per query head, key extent padded to the next power of two, 4 warps. | `wl0` — 1 query, 33 keys |
| Short history | Remaining calls with fewer than 256 keys. Key tile 32 for tiled attention. Empty-write tile 4 queries and 8 warps when total queries < 512, otherwise 8 queries and 4 warps. Zero total queries returns without launch. | `wl27` — 5 queries, 1 key. `wl8` — 178 queries, 2 keys. `wl25` — 1,200 queries, 3 keys. `wl6` — 13,108 queries, 94 keys across 63 requests. |
| Long history | Gather tile 16 keys, 4 warps. Attention tile 128 query/head rows (16 queries × 8 grouped heads) by 64 keys, 4 warps, starting stage count 2. | `wl11` — 7,938 queries, 16,403 keys across 18 requests |

The sparse cases exercise empty, one-key, two-key, tiled-prefix, and multi-request paths. In the archived prior B200 run, `wl8` and `wl25` were among the shapes reported with missing timing activity [MEASURED, `prior/baseline-b200.json`, archived standalone result 106248 and collection workload records]. Treat those entries as missing timing records and obtain fresh readings from the frozen card.
