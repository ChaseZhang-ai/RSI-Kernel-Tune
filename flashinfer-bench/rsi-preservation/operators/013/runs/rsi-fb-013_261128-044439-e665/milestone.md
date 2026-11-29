# rsi-fb-013 milestone

## 0. Problem statement and target

- Grouped-query decode over a paged KV cache. Write attention and log-sum-exp into the card's destination tensors.
- The fixed scope is the entire workload group in `eval/leaderboard/problem.json`. See Worked Example for the shape envelope and replay cases.
- The official SOL-ExecBench scoring baseline `T_b` is the architecture timing anchor in `arch_baseline.json`. Its B200 CUPTI device-span geometric mean is **0.1180162373 ms** [MEASURED, official B200 architecture baseline]. The card's eager FP32 attention definition is the correctness reference. `eval/bench.py` supplies the unchanged judge and timing protocol, and `eval/ncu_run.py` is the diagnostic profiler entry.
- Hardware is B200 (SM100/SM100a) for official evaluation and GB300 (SM103) for local diagnostics. Use the B200 ceilings in `prior/HARDWARE.md` for all local and exported launch configurations. The seed's tensor operands are BF16 with FP32 accumulators. Check the actual SM100 lowering for each distinct specialization.
- The official objective is full workload coverage at or above the public B200 leader of 0.979799 SOL [MEASURED, B200 campaign ledger]. The separate RSI stop tests the configured equivalence ratio against the architecture baseline in the device window. M0 acceptance concerns launch coverage and correctness.

target_ms: 0.0011229168
target_window: device

The stop line is the existing run threshold [ESTIMATE, configured reference-to-target conversion]. The architecture baseline has no matched B200 NCU signature for the failing paths.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype and layout |
| --- | --- | --- |
| `q` | `[B, Hq, D]` | BF16, query heads |
| `k_cache`, `v_cache` | `[P, S, Hkv, D]` | BF16, page-major with head dimension innermost |
| `kv_indptr` | `[B+1]` | Int32, offsets into the page ID array |
| `kv_indices` | `[I]` | Int32, page IDs |
| `sm_scale` | scalar | FP32 softmax scale |
| `output` | `[B, Hq, D]` | BF16 destination |
| `lse` | `[B, Hq]` | FP32 destination, base-2 log-sum-exp |

For batch row `b`, its page IDs are the slice of `kv_indices` between successive values of `kv_indptr`. Take the cache tokens in page and in-page order. Query head `h` reads KV head `floor(h / (Hq / Hkv))`. For the selected tokens, let `s_j = sm_scale × dot(q[b,h], K_j)`. The output is the value average with weights `exp(s_j) / sum_i exp(s_i)`, rounded to BF16. LSE is `log(sum_j exp(s_j)) / log(2)`. For an empty row, write zero output and negative-infinite LSE.

## 2. Decision DAG + phase order

| Phase | Entry | Closing gate |
| --- | --- | --- |
| M0 | D0.1 — Recover launch coverage from the current B200 seed | Submit `M0-gate` separately after the whole-machine smoke probe passes. |

M0 is the sole phase in this patch. The architecture timing anchor is the device-span reading in §0. The mechanism check uses launch-completion and correctness evidence over the reference card's full workload group.

## 3. Decision details

### D0.1 Recover launch coverage from the current B200 seed

- **Action** — Start from the staged seed in Worked Example, replay the listed failures in order with a synchronization boundary after every launch, and repair the first failing launch contract with the smallest change supported by the replay.
- **Purpose** — Pin each opaque runtime error to input preparation, specialization, dispatch, a device launch, or a producer-to-merge handoff. Establish a launchable, correct foundation across the card before performance tuning.
- **Trigger condition** — M0 has no runnable checkpoint and both the strongest available seed and the most recent completed official trial have an overlapping runtime failure. Use the recorded reports and exact workload fixtures in Worked Example.
- **Cost** — Separate diagnostic processes and per-launch synchronization add probe time. Check static plus dynamic shared memory, register allocation, threads and warps, CTA residency, TMEM, and scratch against `prior/HARDWARE.md` on the compiled SM100 specializations. Apply the clamped `FK_TARGET_SMS` limit to persistent grids, split planning and per-SM workspace. Include native allocations and harness use under the HBM ceiling. Keep synchronization and diagnostic logging outside the submitted entry and timing window.
- **Depends on** — None. D0.1 is the root.

**Replay and repair**

1. Confirm the staged seed hash. For each replay case, load the card's actual tensors and index buffers in a fresh process. Run the scoped unmodified card check using `FK_LB_WORKLOAD_SCOPE` and `python3 eval/bench.py --mode correctness`. In a separate `PROBE_REQUEST`, instrument the seed entry's real launch sequence and synchronize after each launch. Record the UUID, tensor shapes, strides, dtypes, pointer alignment, current device and stream, launch order, grid, specialization metadata, scratch sizes, and first exception or failed synchronization. Include the card's shifted-buffer prerequisites when a case is clean in correctness but fails in timing.
2. For a failure at compile or launch, cross-compile that specialization for SM100 and check the metadata against the launch limits. For a reproduced illegal access, use a memcheck replay with line information and verify the implicated page bounds or partial-slot ownership. For a merge failure, verify the producer wrote every slot the merge reads and that both launches use the same stream. Apply the repair by a general input or launch predicate. If the seed fails twice on the same unsupported launch form and the evidence isolates its precondition, a legal fallback may serve affected inputs under that predicate. If local launches and SM100 compilation pass, compare cold compilation, warm relaunch and shifted-buffer execution through the card, then record the first stage that still needs official B200 evidence.
3. Replay the failed cases, then the entire card through the real entry in the smoke probe. Record the matching launch and synchronization counts for each workload and emit `PROBE PASS max_diff=n/a` only when every expected launch has completed. Remove the scope override for the separate whole-card correctness check and `M0-gate`.

**Seed architecture contract**

- Retain destination passing, KV-head grouping, and the seed's direct and split/packed dispatch families. In direct paths the decode writes both outputs. In split paths the decode produces partials and the same-stream merge owns the final outputs. Verify that every selected work item has coverage and that different valid inputs reach the outputs through the scheduled path [VERIFY: correctness].
- Inter-kernel handoff ledger from the staged source

  | Producer → consumer | Intermediate ABI | Ownership and ordering |
  | --- | --- | --- |
  | Split decode → split merge | Contiguous FP32 partial attention vectors and base-2 partial LSE, indexed by batch, head and split slot | Launcher allocates. Decode overwrites each consumed slot including neutral empty slots. Merge reads the completed slots on the same stream. |
  | Packed decode → packed merge | Contiguous FP32 partial attention vectors and base-2 partial LSE, indexed by packed slot and head | Launcher allocates. Decode writes the row-owned slot range and the merge consumes that range on the same stream. |

- [SYNC: none] [PHASE: none] The source has no explicit cross-role supply handoff or consumer warpgroup phasing. The split/packed handoffs are inter-kernel. Keep compiler-managed intra-CTA storage and scheduling for this coverage repair.
- [GATHER: serial] Page lookup is a tile-local batch of dependent loads. Its issue order is index load for the current tile, then dependent K/V loads for that tile. The seed amortizes the index dependency across independent lanes and CTAs. It has no separate ahead-of-tile index stage. Record `stall_long_sb` [VERIFY: ncu-direct] when a matched profile is collectable. The preflight covers a representative GB300 workload only, so the probe's synchronized completion is the mechanism check for M0.

#### M0-gate

- [ ] **Entry prerequisite** — A passing whole-machine smoke certificate on the same tree. Each expected kernel lowers and completes at its real workload shape in the unsliced card.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — The smoke job shows synchronized completions equal to the expected launches for every workload in `arch_baseline.json` [ESTIMATE, launch counts from the seed's dispatch and full reference scope]. Direct routes complete decode. Split and packed routes complete both decode and merge. Include per-launch records for the known failure cases. A missing launch, incomplete sync, or unexpected route keeps M0 open.
- [ ] **Correctness** [VERIFY: correctness] — The unscoped card judge passes both destinations for every workload. Check continuity in producer/merge routes by confirming outputs respond to changed valid inputs. Keep all integrity checks and the card's timing protocol intact.

**Gate ruling** — PASS records the job evidence in one line. DEFERRED requires measured reference reachability within the same resource envelope, measured local lever nonresponse with a mechanism explanation, and a named later gate. Launch coverage and correctness are required here. INFEASIBLE requires the Rules evidence and a meta ruling. Use N/A only for a line shown structurally inapplicable at runtime and remove that line. The final structural gate resolves every deferred line with PASS or INFEASIBLE.

## 4. Known dead ends

No rejected RSI decisions are recorded. Prior official failures in the Worked Example are replay evidence. Consult `recent_rsi_variants` in the campaign ledger to avoid retrying a source variant without a new diagnostic observation.

## 5. Global correctness / performance gate

- Use the card's SOL-ExecBench shape, dtype, sanity, and per-workload tolerance checks [ESTIMATE, configured judge thresholds]. Each output comparison uses absolute and relative coefficients of 0.01 and a minimum matched fraction of 0.99, with matching negative infinity permitted where the workload specifies it.
- Missing launches or runtime errors call for synchronized replay. Correct launches with wrong values call for checking page ownership, tail masking, and partial-to-merge agreement. Inspect compiler resource metadata when SM100 lowering or launch legality differs from GB300.
- Submit a full locally passing candidate through the coordinator for official coverage confirmation. Keep official coverage repair ahead of performance tuning until all card workloads launch and pass correctness. Use the full official B200 SOL result for performance comparisons. Local time and profiler readings serve diagnosis.

## 6. Rules

- Deliver decisions in dependency order. Substeps use a build self-check. Build-phase checkpoints are NEUTRAL. Submit the gate as its own row after the smoke certificate. Freeze the API and resource topology at M0 closure.
- Mount any newly required high-risk launch mechanism individually and smoke it before mounting another. If the same multi-decision bundle fails twice in a row, unbundle before retrying. Record any triggered temporary downgrade as `[PLACEHOLDER: <id> → <real form>]` and its recovery as `[RESTORED: <id>]`. Clear the placeholder ledger before gate submission.
- After green, measure each delivery and enforce the performance ratchet above measured noise. When a commit bundles decisions, list the IDs joined by `+` and document shared resources. Attribute a regression to the bundle until a smaller replay isolates it.
- Mark measured evidence with its job or official submission ID. Mark expectations with [ESTIMATE] and their derivation. A missing B200 read remains an open evidence item.
- Read the current workspace implementation, bundled `prior/`, read-only card and harness, and permitted KB. Check `prior/SOURCES.json` before taking code from a prior implementation. Use the already-staged seed for baseline replays. Exclude protected reference or oracle implementations and other branches. Use public sources to learn mechanisms. Copying online code into a milestone, probe, or KB entry voids the delivery. A milestone gives contracts and decisions. Hardware-interface recipes belong in the KB.
- An INFEASIBLE ruling needs a metric-by-metric reference comparison and a reachability counter-proof through the meta diagnosis. Apply the driver's floor and target check before declaring it.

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

- **Fixed scope** [MEASURED, bundled B200 reference scope and card manifest] — `wl0` through `wl47`, 48 workloads. Use the exact UUIDs, shape rows and fixture buffers in `eval/leaderboard/problem.json`. The card fixes `Hq=32`, `Hkv=8`, `D=128`, and `S=1`. Batch sizes are 1, 16 and 64, KV-index counts range from 2 to 58,966, and cache page counts range from 11 to 81,390.
- **Starting tree** [MEASURED, official B200 campaign ledger] — Submission **107707** reported **0.814879 SOL**, **44/48** timed. Both `kernel.py` and `prior/submission.py` match its recorded SHA-256 `0164ff2db94fef7ccf7de8616c7d8e5b60b2af2e9f9e7256f43a3a5e7a39342c`. Latest completed submission **107804** reported **0.782132 SOL**, **43/48** timed. Both returned `RUNTIME_ERROR` on `wl12` with empty detail. Full official coverage remains unverified.
- **Config readback to confirm in the probe** [ESTIMATE, staged seed launch settings] — Grouped-direct replay uses a 16-token tile for `wl12` and a 64-token tile for `wl9`, with two query heads per CTA and four warps. Packed replay for `wl33` and `wl39` uses 256-token chunks, 64-token tiles and four warps plus a separate merge. Seed stage counts start at one for grouped direct and two for packed decode. The B200 resource envelope governs compiled allocations.

| Replay order | Workload and UUID | Batch / KV indices | Official B200 `RUNTIME_ERROR` report [MEASURED] |
| --- | --- | ---: | --- |
| First | `wl12` / `7e5dca40-aa7a-4128-ba16-359c7218a5e7` | 1 / 14 | 107707, 107804 |
| Then | `wl9` / `cc152036-c9f2-4286-a344-0a6b309e3d31` | 1 / 57 | 107707 |
| Then | `wl33` / `27b811f9-0d50-4dc0-8e92-e439bb170357` | 64 / 57,366 | 107707 |
| Then | `wl39` / `817a4061-fb48-41ff-8bf2-aed83ac93bf1` | 64 / 58,134 | 107707 |
| Then | `wl1` / `2849bdc5-329b-43b3-af42-fdabec986ae3` | 1 / 46 | 107804 |
| Then | `wl7` / `55b7d182-cd32-4c5c-b8e0-127a85c64e03` | 1 / 54 | 107804 |
| Then | `wl26` / `d2c89e1d-d79e-40b0-809a-b08fe4d2b50e` | 16 / 1,369 | 107804 |
| Then | `wl41` / `d562ca35-75a3-4945-9147-6d0ce0f88abf` | 64 / 54,166 | 107804 |

Finish with the full manifest and require 48/48 synchronized workloads in the smoke, 48/48 workloads passing the card judge, and 48/48 officially timed to establish a B200 score [ESTIMATE, full reference scope].
