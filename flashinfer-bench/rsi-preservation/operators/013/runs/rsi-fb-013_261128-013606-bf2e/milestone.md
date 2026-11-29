# Paged grouped-query decode milestone

## 0. Problem statement and target

target_ms: 0.0011229168
target_window: device

- **Operator** — Destination-passing grouped-query attention decode over a paged KV cache. The frozen SOL-ExecBench card defines the workload group, the eager correctness judge, and the timing boundary. See `eval/leaderboard/problem.json` and `window.toml`.
- **Timing reference** — The declared B200 SOL-ExecBench scoring baseline `T_b` has a device geomean of 0.11801623728505178 ms [MEASURED, `arch_baseline.json`], using `cupti_kernel_span` over the full group. The configured RSI stop line above is about 0.95149% of that reference [ESTIMATE, configured threshold in `task.toml` divided by the measured reference]. The archived reference has no NCU signature.
- **Official objective** — Meet or exceed the B200 leader of 0.979799 SOL [MEASURED, submission 102864 in `prior/baseline-b200.json`] with full workload coverage.
- **Hardware envelope** — B200 SM100 is the target and sole ranking device. Use GB300 SM103 for local correctness, compatibility and diagnostics. Apply the B200 resource and occupancy limits in `prior/HARDWARE.md` to compiled launch metadata and concurrent residents, including shared memory, registers, tensor memory and scratch. Clamp SM-count-based sizing with `FK_TARGET_SMS` when set and query the real count at runtime. The cumulative HBM budget includes native allocations.

## 1. Problem contract (Math Spec)

- `q[B,Hq,D]`, `k_cache[P,S,Hkv,D]` and `v_cache[P,S,Hkv,D]` are BF16. `kv_indptr[B+1]` and `kv_indices[I]` are INT32, with the terminal offset equal to `I`. `sm_scale` is an FP32 scalar. The caller provides `output[B,Hq,D]` in BF16 and `lse[B,Hq]` in FP32.
- Sequence `b` uses page IDs from the half-open slice `kv_indices[kv_indptr[b]:kv_indptr[b+1]]`. Query head `h` maps to KV head `floor(h/(Hq/Hkv))`. The page extent in this card gives one token per selected page.
- For the selected keys and values of a head, logits are `z_j = sm_scale · dot(q[b,h], K_j)`. The output is the BF16 value of `sum_j softmax(z)_j · V_j`, and `lse[b,h] = ln(sum_j exp(z_j)) / ln(2)`. An empty sequence produces zero output and negative-infinity LSE.

## 2. Decision DAG + phase order

- **M0 — establish SM100 runtime coverage**. Start with D0.1 and close M0-gate in a separate acceptance row. The installed seed supplies the starting architecture and the board result supplies the replay cases. Speed tuning requires an official B200 artifact with complete coverage.

## 3. Decision details

### M0 — establish SM100 runtime coverage

### D0.1 Replay the B200 runtime failures with matched controls

- **Action** — Replay the exact seed and the original card inputs on SM100, starting with the recurrent failure and its matched passing control in the Worked Example.
- **Purpose** — Identify the first failing runtime stage and use that evidence to recover official workload coverage [VERIFY: correctness]. A control that fails at the same stage calls for investigation of the shared dispatch, runtime setup or timing path.
- **Trigger condition** — [MEASURED, official submission 107707] The installed seed scored 0.814879 with 44/48 workloads timed. [MEASURED, official submission 107804] The latest completed trial scored 0.782132 with 43/48 timed and retained the recurrent direct-path failure. The campaign records generic runtime errors. Iteration 0 records offline B200 compilation of all dispatches, and the diagnosis records a full B300 correctness pass. The failing B200 stage remains unresolved.
- **Cost** — Matched failed and passing replays, isolated stage diagnostics, and an official full-workload confirmation. Synchronization and diagnostics add overhead to the replay and belong outside the scored timing window.
- **Depends on** — None. Use the installed seed, frozen card and official campaign receipts as inputs.

- **Replay contract** — Match the seed hash and load each case by UUID from the frozen card, using its original tensor data, shapes, strides, dtypes, storage offsets and alignment behavior. Preserve the suite's input generation, allocation shifts, device and stream setup, and warmup and timing settings. Compare a plain card replay of each failed case with its control before isolating stages in a diagnostic replay. Use local GB300 runs to validate the replay and offline SM100 compilation to check compatibility. Obtain SM100 runtime evidence through the official coordinator.
- **Stage evidence** — Record the UUID, source hash, device and runtime versions, dispatch and launch resource metadata, and the last completed stage with the first failing stage and error. Check setup and JIT/launch, launch completion with synchronization, the official correctness check, warmup, and CUPTI activity discovery and timed-window sequence matching. For a packed call, check decode completion before merge completion in the diagnostic run. Run failed cases in fresh processes when a CUDA error can persist. If the grader returns only a generic runtime error, record the stage as unresolved and seek a stage-bearing SM100 replay. If the plain replay succeeds, record the result with its controls and seek full official confirmation.
- **Repair scope** — Fix the confirmed stage with the smallest compatible repair when it is in the submission. Any dispatch fallback must be selected by a general input or runtime property evidenced by the replay. Use an uninstrumented candidate for full official evaluation. The prior stage/V-load and shared-index changes left official coverage incomplete [MEASURED, submissions 107775 and 107804 in `prior/B200_CAMPAIGN.json`].
- **Seed architecture for replay** — Keep the scalar tiny and grouped direct paths and the split and packed decode/merge paths as the baseline. Direct paths write the caller's outputs. For split paths, validate that the merge responds to changed inputs through the seed's existing same-stream handoff.

| Handoff [MEASURED, source inspection of installed seed] | Layout and lifetime |
| --- | --- |
| Split decode to split merge | Contiguous FP32 partial output and base-two LSE per batch, query head and split. The host allocates scratch. The producer writes every consumed slot, including the empty-slot sentinel. The consumer reads it after the producer on the same stream. |
| Packed decode to packed merge | Contiguous FP32 partial output and base-two LSE per packed slot and query head. The host allocates scratch. The producer writes the slots consumed by the merge, using the empty-slot sentinel as needed. The consumer reads it after the producer on the same stream. |

### M0-gate — runtime coverage

- [ ] **Whole-machine smoke prerequisite** — Obtain a passing GPU smoke certificate for the delivered paths at real workload shapes before submitting the gate row. Each selected kernel must lower, launch and complete, including the merge where dispatched.
- [ ] **Correctness and continuity** [VERIFY: correctness] — The unmodified card judge passes on the complete workload group with both caller-provided outputs, including changed-input checks through the split and packed handoffs and the original integrity checks.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — The official B200 result for the delivered source times the complete reference workload group, 48/48 [MEASURED, workload inventory in `arch_baseline.json` and `eval/leaderboard/problem.json`], up from 44/48 [MEASURED, official submission 107707]. Each formerly untimed case and its control must have a valid official timing result. Match any available diagnostic activity evidence to the expected ordered launches for the dispatch path. An error, missing timing, or missing workload fails coverage.

Gate rulings are PASS with a single [MEASURED, job or official submission ID] line, N/A for removing a structurally inapplicable line, DEFERRED only with same-envelope reference evidence, measured local nonresponse with a mechanism explanation, and a named receiving gate, or INFEASIBLE under §6. Correctness and full coverage are rigid. Settle every deferred line by the last structural gate.

## 4. Known dead ends

- No student correctness, timing, KEEP or REVERT row was recorded before the iteration-0 exhaustion [MEASURED, `run.log`]. The official failures motivating this decision are in the Worked Example.

## 5. Global correctness / performance gate

- **Correctness** — Use the official SOL suite judge and its integrity checks on the original inputs and both outputs. The card requires at least 0.99 matched elements by fraction with the bound `abs_error <= 0.01 + 0.01 · abs(reference)` [MEASURED, contract read from `eval/leaderboard.py`]. Matching negative infinities are allowed under the workload tolerance.
- **Performance** — Apply the device geomean stop line in §0 over the full reference group. Every workload must have a valid positive device span. Use the official full-coverage B200 SOL to rank candidates. Use the local run to diagnose correctness or compatibility.

## 6. Rules

- **Delivery** — Deliver any allowed slice or declared companion group in the student's preferred commit size. Submit each milestone gate in a separate acceptance row. Every evaluated commit gets one sourced reading. Build-phase substeps use the smoke or build probe and a NEUTRAL ledger row. Mount high-risk launch mechanisms one at a time with a smoke after each mount. If the same bundle FAILs twice, unbundle it before trying again and record any temporary downgrade and later restoration with the driver's placeholder markers.
- **Ledger and tightness** — A relaxed early health line must name the fault it catches, what it lets through, and the gate that tightens it. For a miss, apply the three conditions for deferral or make the INFEASIBLE case. A declared companion group settles its intermediate performance regression at its closing gate. Refine or revert independent regressions beyond noise if the expected gain has a defensible estimate. Use a measured A/B when the expected gain is unquantified. Record any bundle's joined decision IDs, shared budgets and knobs, and aggregate reading. Revert a failing bundle as a unit and unbundle the retry unless its preconditions have changed. Correctness and structural completion are binary throughout.
- **Evidence** — Mark measurements with their job, receipt, or archived source. Derive estimates from a stated reference, hardware limit or contract. Match the timing window before comparing readings.
- **Source boundary** — Read the installed `kernel.py`, permitted `prior/` materials, frozen card and relevant `hw_kb/triton/` entries. Respect the denied reference paths and URLs in `loop.toml`. Reject deliveries that access denied sources, copy web code, embed an optimized kernel body in the milestone, or change the card, inputs, judge, integrity checks or timing boundary. Describe public mechanisms in original words and certify hardware-interface knowledge under the KB rules.
- **INFEASIBLE** — Compare each missed metric with the reference, account for the hardware limits and give a falsifiable reachability counter-proof. The driver stops only on a meta diagnosis of INFEASIBLE with a measured or derived optimized floor above the policy's reachability margin.

## Worked Example

- **Scope** [MEASURED, frozen card inventory] — `wl0` through `wl47`. `Hq=32`, `Hkv=8`, `D=128` and page extent `S=1`. Obtain each input layout from its unmodified workload fixture.
- **Seed identity** [MEASURED, installed file SHA-256 and `prior/B200_CAMPAIGN.json`] — Submission 107707 and the installed `kernel.py` match at `0164ff2db94fef7ccf7de8616c7d8e5b60b2af2e9f9e7256f43a3a5e7a39342c`.
- **Replay order** [MEASURED, card UUIDs and axes, installed seed dispatch, and official 107707 coverage] — Within each pair, compare the stock dispatches using each workload's own data. The controls timed in 107707 and use the same seed specialization as their matched failures.

| Failed case and UUID | Matched passing control and UUID | Seed path | Failed / control axes `(B, P, len_indptr, I)` |
| --- | --- | --- | --- |
| `wl12` · `7e5dca40-aa7a-4128-ba16-359c7218a5e7` | `wl11` · `62aad293-0e5f-440f-84b5-f2de59b14f6f` | Grouped direct, token tile 16 | `(1, 15, 2, 14)` / `(1, 11, 2, 10)` |
| `wl9` · `cc152036-c9f2-4286-a344-0a6b309e3d31` | `wl10` · `2f08e877-5dff-443b-b146-0c7c2b9d5e1e` | Grouped direct, token tile 64 | `(1, 74, 2, 57)` / `(1, 78, 2, 61)` |
| `wl33` · `27b811f9-0d50-4dc0-8e92-e439bb170357` | `wl36` · `d4415ca7-5414-4780-8623-5723e298054e` | Packed decode and merge, chunk 256 | `(64, 66637, 65, 57366)` / `(64, 67021, 65, 57750)` |
| `wl39` · `817a4061-fb48-41ff-8bf2-aed83ac93bf1` | `wl44` · `e165c254-4e5d-4e4d-8ad6-1f759743932b` | Packed decode and merge, chunk 256 | `(64, 67405, 65, 58134)` / `(64, 67853, 65, 58582)` |

- **Latest completed result** [MEASURED, official 107804 in `prior/B200_CAMPAIGN.json`] — `wl12` also failed in this trial, alongside `wl1`, `wl7`, `wl26` and `wl41`. This recurrence makes `wl12` the first replay case. The final official confirmation covers the full group.
