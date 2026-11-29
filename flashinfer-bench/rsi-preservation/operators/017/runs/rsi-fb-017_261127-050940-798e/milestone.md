# rsi-fb-017 milestone

## 0. Problem statement and target

- Operator — Batched causal grouped-query attention prefill over ragged query and key/value sequences. Write attention output and base-two log-sum-exp (LSE) into the destination tensors. The frozen card and workload table are in the Worked Example.
- Timing reference — SOL-ExecBench board baseline T_b, B200 device-time geomean of 0.09606493986770405 ms [MEASURED] from `arch_baseline.json`. The frozen `gpu_entry.sh all` → `eval/bench.py` → `eval/leaderboard.py` path evaluates one call per sample with cold L2 and preallocated outputs. The eager definition in `eval/leaderboard/problem.json` is the correctness reference. The card's diagnostic profiler entry is `gpu_entry.sh ncu`.
- Hardware — B200 SM100a is the grading target and GB300 SM103a is the local development target. The run context gives 148 and 152 SMs, respectively [MEASURED], with graphics at 1500 MHz and memory at 3996 MHz [MEASURED, card clock lock settings]. The repo hardware profile gives nominal HBM bandwidth of 8 TB/s and derives a dense BF16 tensor peak of 2500 TFLOPS for both [ESTIMATE, target/B200.json and roofline/peaks.toml].
- Target — Reproduce the board's device-window performance at the driver's configured speedup of 1.20× [ESTIMATE, threshold derived from the measured baseline and the driver's equivalence ratio].

target_ms: 0.0800541166
target_window: device

## 1. Problem contract (Math Spec)

- Frozen destination-passing interface — `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)`.
- Layout — BF16 `q` and `output` have token-major axes `[total_q, H_q, D]). BF16 `k` and `v` have axes `[total_kv, H_kv, D]`. FP32 `lse` has axes `[total_q, H_q]`. INT32 `qo_indptr` and `kv_indptr` give the half-open token interval of each request in its respective tensors. `sm_scale` is the supplied FP32 scalar.
- Let `n_q` and `n_k` be the current request's lengths, `i` the request-local query position, and `h` the query head. Its KV head is `floor(h / (H_q / H_kv))`. Visible request-local keys satisfy `0 ≤ j < min(n_k, i + 1 + n_k − n_q)`. The `n_k − n_q` offset aligns the final query with the final key.
- For visible keys, `s_j = sm_scale · dot(q[i,h], k[j,kv_head])`. With `Z = sum_j exp(s_j)`, the output is `sum_j (exp(s_j)/Z) · v[j,kv_head]` cast to BF16, and LSE is `ln(Z)/ln(2)`. The division by `ln(2)` converts the natural logarithm of the normalizer to the card's LSE units.
- An empty query interval contributes no rows. For a request with no KV tokens, the definition leaves its output rows zero and LSE at negative infinity. For other mask edge cases, follow the frozen definition and its nonfinite-value judge. Check the request-local causal bound, the head-to-KV-head mapping, and LSE units when triaging per-output diffs.

## 2. Decision DAG + phase order

- **M0 — Qualify the inherited Triton entry.** Keep the existing fused per-call route family and qualify it through the actual DPS wrapper. Route selection establishes which compiled kernel owns both destinations and supplies the launch coverage list.
- **Phase order** — M0 contains root `D0.1` followed by the separate `M0-gate` acceptance row. The frozen card, preseeded `kernel.py`, and GPU probe runner are the construction inputs. This phase adds one root and has no earlier checkpoint.
- **Evidence available at entry** — The card records a positive board T_b device span for every frozen workload. `arch_baseline.json` records their geomean and carries no reference NCU signature. The run metadata and `loop.toml` record NCU unavailable for this run. The startup preflight only established that the profiling entry launches. Use GPU launch activity observable from a smoke probe and the frozen card's device-window results at the gate.

## 3. Decision details

### D0.1 Qualify the fused destination-passing dispatch

- **Action** — Adopt the preseeded Triton dispatch as M0's runnable architecture. Use per-call tensor metadata to select the single-key, small SIMT, short tiled, streaming ragged, or long Gluon route, and prove that the selected route writes both destinations directly in a single GPU launch for each nonempty card invocation [ESTIMATE, launch decomposition in the seeded source]. Preserve the seed's request-local CTA ownership, grouped-head KV reuse, resident query tile and FP32 reductions/accumulators on the tiled routes, and the existing long-route shared-memory/TMEM ownership and pipeline. The wrapper selects routes on host metadata and introduces no intermediate device tensor ABI.
- **Purpose** — Establish a runnable M0 checkpoint with both outputs covered for every request and complete device timing coverage, including the shortest invocations.
- **Trigger condition** — First build iteration with an empty decision ledger and the frozen card available. Use the current `kernel.py` as the starting tree. Its bundled prior declares Apache-2.0 in the source header, while the import manifest records the licence as unknown. Keep the provenance on the supplied seed. Select eligible routes using runtime device capability and installed compiler support. Keep the genuine stride-aware Triton ragged route for calls the Gluon path cannot support, and cross-check the delivered source for SM100.
- **Cost** — The inherited specializations incur separate JIT compile and launch checks per route. The long Gluon route retains its pre-existing shared-memory/TMEM storage and cross-role synchronization. The existing tile and launch examples are in the Worked Example. Parameter tuning requires its own priced decision.
- **Depends on** — None. Prerequisites are the frozen DPS entry and workload metadata, the supplied Triton seed, and a GPU probe through the card's job environment.

- **Rulings for the dispatch decision** — [SYNC: none] [GATHER: none] [PHASE: none]. The wrapper maps each call to a route using host-visible shape/layout/device metadata. It inherits the selected kernel's internal handoffs, operand feed and phase structure from the seed.
- **Build self-check [VERIFY: correctness]** — Prepare authentic card inputs and preallocated destinations before the probe invocation. Exercise the actual `run` entry for each distinct route at a real card shape, including the coverage gaps listed in the Worked Example. Warm up compilation separately from the launch-activity check. Synchronize, record the selected kernel's name and launch count inside the call using GPU activity, and use the student probe workflow to return a recorded `PROBE PASS max_diff=n/a` for the non-numerical contract. Record the GPU and target in the job. If the seed satisfies the decision as supplied, file `D0.1` with the probe evidence and proceed to the separate gate row.

### M0 Gate — M0-gate

- [ ] **Entry prerequisite [VERIFY: correctness]** — A recorded whole-machine smoke PASS from the delivered lineage covering every selected GPU route at its real card shape. Each kernel must lower and complete its launch, with numerical comparison handled by the frozen evaluation.
- [ ] **Correctness [VERIFY: correctness]** — `correctness.pass` is true for the complete frozen group against the eager definition, for both `output` and `lse`, under §5.
- [ ] **Mechanism-verification line [VERIFY: correctness]** — In the synchronized GPU probe, observe exactly one attention launch within each covered nonempty `run` call [ESTIMATE, single fused launch in the supplied seed]. Corroborate full dispatch coverage with the frozen card's `performance.workloads` containing a positive finite `device_median_ms` and `device_window_basis = cupti_kernel_span` for every named workload [ESTIMATE, coverage parity with the board T_b entries]. A numerical PASS by itself leaves the gate open if any launch or span check misses. Use probe evidence to distinguish absent work from an activity-collector miss.
- [ ] **Baseline accounting** — Record the group device-time geomean and ratio to the board T_b in §0, with their job provenance. M0 closure has no absolute latency cutoff. The driver applies the §0 target to the full group in the declared window.

**Four-state ruling**

| State | Evidence and disposition |
| --- | --- |
| PASS | Record one line with the gate item, observed value and `[MEASURED, job …]` evidence. |
| DEFERRED | Requires measured reference reachability in the same resource envelope, measured local nonresponse and a mechanism explanation, and a named later gate whose decision can falsify the attribution. Resolve every deferred item by the final gate. M0 has no named receiving gate in this milestone. |
| INFEASIBLE | Apply the reachability and stop procedure in §6. |
| N/A | Remove a line only when a structural inapplicability becomes apparent at runtime. |

## 4. Known dead ends

The student trajectory has no evaluated rows. The prior board record's absent timing activities are diagnostic inputs for coverage, with their cause still open.

## 5. Global correctness / performance gate

- **Correctness** — Use the frozen SOL-ExecBench judge in `eval/leaderboard.py`. It checks each tensor on every card workload. The card uses an element bound of `max_atol + max_rtol × abs(reference)` with `max_atol = max_rtol = 0.01` and minimum matched fraction `0.99` [ESTIMATE, configured judge thresholds]. Matching negative infinities are allowed per the card. Shape, dtype, and nonfinite-value sanity checks follow the same judge.
- **Performance health** — Use the full-group geometric mean of the positive device spans in the frozen window and check each named workload is represented. Record the timer and device for comparison with the §0 board baseline. The mechanism line catches missing launches, added launches, and missing activity coverage while allowing any first runnable latency under the frozen protocol.

## 6. Rules

- **Delivery** — Use the decision DAG top-down. Build slices can land independently or as a bundle with shared resource budgets in the ledger. During the build phase the driver files them `NEUTRAL` and local checks use compile/probe evidence. Submit `M0-gate` by itself after smoke. Freeze the DPS interface and qualified topology on closure. After correctness is green, measure deliveries under the driver and keep improvements above measurement noise. A reverted bundle is attributed to its composite ID and can be retried in smaller slices.
- **Build failure path** — Smoke each newly mounted TMA, barrier, or register-reallocation mechanism separately. If the same bundle fails the whole-machine check twice, unbundle it and use the policy's conservative failure path with the placeholder ledger. Restore independent mechanisms one at a time after green with measurements. A coupled restoration uses a declared step package under the policy.
- **Evidence** — Mark numbers `[MEASURED]` with the job or artifact, or `[ESTIMATE]` with the derivation or configured source. Hardware interface recipes belong in `hw_kb/triton/sm100/`.
- **L0 and allowed paths** — Use the current workspace's `kernel.py`, `prior/` subject to licence, the frozen card and read-only harness, this milestone, and the run's Triton KB. Oracle, teacher-only recon and reference trees, and other implementation branches are outside the student read set. Follow the harness's read and write checks and reject any delivery crossing L0. The milestone and probes must respect the supplied runtime code-reuse boundary.
- **INFEASIBLE** — Give a metric-by-metric reference comparison and a reachability counter-proof. The final stop is meta's `cause_class: INFEASIBLE` with BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, driver policy margin]. A reachable line stays open for correction or a qualified deferral.

### Performance metric tightness

- An early health band states the failure it detects and the variation it permits. Put a tighter band at the milestone with the lever that controls it. For misses outside the early band apply the gate's reachability, local nonresponse, and receiving-gate analysis. A reference that meets the metric with the same resources is evidence of reachability.
- During rebuild, allow declared intermediate companion-group regressions and settle them at the group end or milestone gate. Refine an independently regressing build step before freezing it when its expected direction is known. For steps with an unknown gain, use A/B evidence to decide.
- Correctness and structural completion remain binary at every stage and require closure in their owning gate.

## Worked Example

- **Fixed axes** — `H_q = 32`, `H_kv = 8`, `D = 128`, and `H_q / H_kv = 4` [ESTIMATE, card constants and derived ratio]. The table transcribes the frozen inputs from `eval/leaderboard/problem.json` [ESTIMATE, configured axes]. Its board T_b times are [MEASURED] from that card. Route names are the expected seed dispatch [ESTIMATE] for the card's contiguous inputs.

| Workload | Indptr length | Total q | Total KV | Seed route | T_b (ms) [MEASURED] |
| --- | ---: | ---: | ---: | --- | ---: |
| wl0 | 2 | 7 | 7 | Small SIMT | 0.032512 |
| wl1 | 2 | 1 | 1 | Single-key | 0.028 |
| wl2 | 2 | 35 | 35 | Short tiled | 0.032672 |
| wl3 | 3 | 81 | 81 | Short tiled | 0.227904 |
| wl4 | 26 | 13557 | 13557 | Long Gluon | 3.249861 |
| wl5 | 37 | 12845 | 12845 | Long Gluon | 3.667735 |
| wl6 | 2 | 7 | 7 | Small SIMT | 0.0325285 |
| wl7 | 2 | 1 | 1 | Single-key | 0.028 |
| wl8 | 2 | 35 | 35 | Short tiled | 0.032704 |
| wl9 | 2 | 35 | 35 | Short tiled | 0.032672 |
| wl10 | 2 | 18 | 18 | Short tiled | 0.032704 |
| wl11 | 2 | 18 | 18 | Short tiled | 0.032608 |
| wl12 | 2 | 7 | 7 | Small SIMT | 0.032512 |
| wl13 | 2 | 1 | 1 | Single-key | 0.027905 |
| wl14 | 2 | 35 | 35 | Short tiled | 0.0327035 |
| wl15 | 2 | 35 | 35 | Short tiled | 0.032656 |
| wl16 | 16 | 982 | 982 | Streaming ragged | 1.448034 |
| wl17 | 2 | 71 | 71 | Short tiled | 0.090656 |
| wl18 | 2 | 71 | 71 | Short tiled | 0.042256 |
| wl19 | 11 | 12571 | 12571 | Long Gluon | 1.8915235 |
| wl20 | 6 | 92 | 92 | Short tiled | 0.504881 |

- **Inherited launch examples** [ESTIMATE, source settings from `prior/submission.py`] — Single-key and small SIMT use one warp per CTA. Short tiled uses 16 packed query rows, a power-of-two key tile of at least 16, and four warps. Streaming ragged uses 64 packed query rows, key tiles of 64/32 for prefix/diagonal, and four warps. Long Gluon uses 32 query tokens per KV head per CTA and 128 keys per tile, with four softmax warps, one loader warp and one MMA warp. The seed's starting stage counts are one for short tiled and two each for streaming ragged and long Gluon.
- **Smoke coverage** [ESTIMATE, derived from the seed's routing conditions] — Use wl0, wl1, wl3, wl4 and wl16 to exercise all seed routes, including batched short tiling. Include wl6, wl10 and wl13, whose prior B200 collection records show `timing activity missing` [MEASURED, `prior/baseline-b200.json`, matched by workload UUID]. The full frozen evaluation covers all 21 workloads [ESTIMATE, card group size].
