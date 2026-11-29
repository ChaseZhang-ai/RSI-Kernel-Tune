# Paged grouped-query attention decode milestone

## 0. Problem statement and target

- **Operator** Paged grouped-query attention decode with sparse KV page lists and destination-passed outputs. The frozen workload group and the eager golden reference are in [the card](eval/leaderboard/problem.json). The bench entry is [eval/bench.py](eval/bench.py).
- **Scoring reference** [MEASURED] Official B200 SOL-ExecBench `T_b` is 0.16180530406483898 ms, the geomean across the frozen card in the device window. [Architecture baseline](arch_baseline.json)
- **Target conversion** [MEASURED] The configured device threshold is the baseline multiplied by the geomean of the card's per-workload `T_SOL/T_b`. [Workload card](eval/leaderboard/problem.json) · [Run log](../../run.log)
- **Official objective** Match or exceed the public leader on a complete official B200 result. [MEASURED] The recorded leader is 0.992633 SOL and the campaign has no full-coverage result for this seed lineage. [Campaign record](prior/B200_CAMPAIGN.json)
- **Hardware** Grade on B200 (SM100), with a normalized capacity ceiling of 1.0 per operation and precision. Use local GB300 (SM103) for correctness, compatibility, and diagnostic profiling. Enforce the B200 shared-memory, register, residency, cluster, tensor-memory, and HBM ceilings on both devices. Clamp `FK_TARGET_SMS` to the queried device count when present and use the queried count otherwise. [Hardware policy](prior/HARDWARE.md)

target_ms: 0.0008217786
target_window: device

## 1. Problem contract (Math Spec)

- **Interface** `run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse)` writes both destination buffers.
- **Inputs** BF16 `q[B,Hq,D]` and BF16 K/V caches `[P,S,Hkv,D]` use the card's contiguous dimension order. The INT32 offset vector has length `B+1`, with terminal offset equal to the length of the INT32 page-ID vector. `sm_scale` is an FP32 scalar. [Workload card](eval/leaderboard/problem.json)
- **Outputs** `output[B,Hq,D]` is BF16 and `lse[B,Hq]` is FP32. For row `b`, gather the KV positions from its half-open offset interval. Each query head `h` uses KV head `floor(h/(Hq/Hkv))`. With gathered keys and values denoted `k_i` and `v_i`, let `z_i = sm_scale · dot(q[b,h], k_i)`. Output is `sum_i softmax(z)_i · v_i`, and LSE is `logsumexp(z)/ln(2)`. An empty row yields zero output and negative-infinite LSE. [Workload card](eval/leaderboard/problem.json)

## 2. Decision DAG + phase order

- **M0 — Establish a runnable seed foundation.** Deliver D0.1, then submit the separate M0-gate row. Keep the seed's operator and producer–merge contracts throughout the replay so each repair can be attributed to the launch that requires it.
- Official full-card coverage is the prerequisite for any speed-tuning decision. Record device time against §0 at M0 and leave performance tuning to a later, evidence-priced decision.

## 3. Decision details

### D0.1 Establish official seed coverage

- **Action** — Reproduce the seed failures alongside passing controls from the same specializations, isolate the first failing launch or harness stage, and deliver the smallest evidence-backed SM100-compatible coverage repair.
- **Purpose** — Establish an officially timed, correct seed for every card workload and explain any launch-path change with a replayable result.
- **Trigger condition** — The highest-scoring seed has official runtime errors and the campaign has no full-coverage result. Use the failure and control workloads in the Worked Example.
- **Cost** — Exact-card replay, SM100 cross-compilation, GB300 launch and correctness probes, and an official evaluation of the repaired source. Diagnostic synchronization and logging stay in probes outside the submitted and timed path.
- **Depends on** — None. Root decision.
- **Evidence** — [VERIFY: correctness] Compare both outputs with the card reference. Attach the probe verdict for the isolated launch sequence and the official B200 receipt for the exact submitted source.

**Replay and repair**

1. Check the working seed against the campaign source hash. Replay each failed workload and its same-specialization controls in a fresh process using the card's seeded input builder, recorded offset and page-ID tensors, exact shapes, strides, dtypes, scalar scale, and destination buffers. Reproduce correctness and timing input paths, including the card's seeded shifts of **all input and destination tensor buffers** and cold-cache setup. Keep buffer addresses and shift sequence in probe evidence. A passing local replay leaves the official failure unresolved.
2. On each replay, record the last completed stage and first error. Separate input setup, compile/load, launch, synchronized GPU completion, output checks, and timing capture. Synchronize immediately after each seed kernel in the diagnostic probe so a split producer fault cannot be attributed to the merge. Capture the selected specialization, grid, launch resources, and exact exception or status. Use a focused sanitizer replay for a reproduced device memory fault.
3. Check the direct launch's effective shared-memory opt-in, compiled allocation, and operand bounds. If the same shifted SM100 launch completes with opt-in active, investigate the first remaining failing stage. For the split path, establish producer completion and check the scratch allocation, live writes, and cap-terminal ownership before running the merge against those records. If slot ranges and the producer both pass, inspect the merge or timing capture before changing the split plan.
4. Repair the evidenced violation. If a specialization has a demonstrated unmet prerequisite, constrain its dispatch by the actual input or resource predicate and cover that branch with a correct SM100-compatible path. Keep the card intact and run full-card local correctness plus official B200 evaluation on the exact export. Record the proof or remaining uncertainty if no local failure reproduces, with the official verdict as the coverage authority.

**Seed architecture and resource contract**

| Area | Contract and check |
|---|---|
| Algorithm and precision | Keep direct single-row launches and the split producer–merge launch sequence. Group queries by KV head. Preserve FP32 statistics and accumulation, BF16 matrix operands on the seed's tensor paths, BF16 output, and FP32 base-two LSE. Check both outputs and their response to fresh inputs. |
| Cross-kernel intermediate | The host allocates per-call FP32 global scratch laid out by slot, query head, and record field. The producer initializes each live record by plain stores of the unnormalized value sum, peak, and denominator. No scratch clearing is required because the merge uses plain loads only on producer-owned live slots. Both launches use the same stream and split cap. A missing, overlapping, or stale live record falsifies the handoff. |
| CTA resource topology | Attention CTAs own their query and accumulator state. K/V loads depend on tile-local page IDs. The probability fragment feeds the value product inside the CTA, with grouped-direct shared exchange observed in prior compiler diagnostics. Check launch metadata and simultaneously resident shared memory, registers, and TMEM against the B200 ceilings. Keep seed tile and warp choices as the replay baseline. [Seed](kernel.py) · [Campaign record](prior/B200_CAMPAIGN.json) |

### M0 Gate (M0-gate)

- [ ] **Whole-machine smoke prerequisite** — Attach a passing GPU probe for the delivery tree. Every selected kernel must lower and complete its launch on real card inputs, including the shifted repro cases and controls, with separate completion evidence for the split producer and merge.
- [ ] **Architecture conformance and continuity** [VERIFY: correctness] — Cross-compile the selected dispatch for SM100 and verify its resource metadata against the B200 envelope. On the split path, verify producer and consumer agree on live-slot ownership and both outputs respond to the card's fresh inputs within its tolerances.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — A launch-by-launch probe must show successful completion of every affected dispatch on the targeted workloads and same-specialization controls, including shifted destinations. [MEASURED, official submission 106717] The three target workloads failed end to end at baseline. The required post-repair result is zero failures on the targets and controls, backed by the probe verdict and official per-workload results. The scoring reference has no B200 NCU signature in the input record. [Architecture baseline](arch_baseline.json)
- [ ] **Official coverage** [VERIFY: correctness] — One completed official B200 receipt for the exact repaired source must show all 48/48 card workloads passing and timed [MEASURED, frozen card inventory]. Pending, partial, or local-only results leave this line open.

**Four-state ruling** — Record PASS in one line with measured job or official receipt evidence. DEFERRED requires a measured reference in the same envelope, measured local non-response with attribution, and a named later receiver that tests the explanation. Correctness and structural completion, including official coverage, are rigid. Remove a structurally inapplicable line as N/A only if inapplicability emerges at runtime. Rule any remaining eligible miss through the INFEASIBLE procedure in §6.

## 4. Known dead ends

- Iteration zero exited before evaluation because it had no authorized milestone decision. [Run log](../../run.log)
- Prior dispatch and split variants have incomplete official coverage. Use the campaign's per-source results to avoid repeating them without new evidence. [Campaign record](prior/B200_CAMPAIGN.json)

## 5. Global correctness / performance gate

- **Correctness** Use the unmodified SOL card judge for all workloads and both outputs. Under the card tolerance, an element matches if `|observed − reference| ≤ atol + rtol · |reference|`. [MEASURED, card and judge inspection] `atol = rtol = 0.01` and the required matched ratio is 0.99. Matching negative infinities are permitted. Enforce shape, dtype, and integrity checks. [Workload card](eval/leaderboard/problem.json) · [Judge](eval/leaderboard.py)
- **Performance** Record the matched device-window geomean against §0 as a diagnostic at M0, which has no absolute latency cutoff. Official full-card B200 SOL determines ranking and promotion. Keep the official timing protocol and use local measurements for diagnostics.

## 6. Rules

- **Delivery granularity** A commit may carry any in-scope subset of decisions that respects dependencies. Substeps have build self-checks. The gate row is a separate acceptance record. Mount new launch-risk mechanisms one at a time with a smoke probe for each. If the same multi-decision bundle fails whole-machine twice in a row, unbundle it and retry the suspect mechanism with its own smoke. Record any temporary conservative form with `[PLACEHOLDER: <decision> → <real form>]` and its restoration with `[RESTORED: <decision>]`. Clear outstanding placeholders before closing the gate.
- **Ledger and evidence** Record one reading per evaluated commit and mark build substeps NEUTRAL before first whole-machine correctness PASS. Record bundles with joined decision IDs and shared resource budgets. Attribute a bundled verdict to the combination until isolated trials identify a member. After PASS, revert clear regressions beyond measurement noise. Mark observed numbers [MEASURED] with a source and projections [ESTIMATE] with their basis.
- **Source boundary** Read the workspace seed and licensed local priors, the card and read-only harness, the milestone, the hardware KB, and installed DSL sources. Public technical references may inform mechanism descriptions. The optimized oracle, its equivalent upstream implementations, and other branches are out of bounds. Reject copied implementation bodies and online code in the milestone, KB, or a probe. Keep the signature and resource topology fixed once M0 passes.
- **INFEASIBLE** Compare metric by metric with the reference within the same envelope and supply a measured or analytic hardware lower bound. A metric that the reference meets under the same constraints cannot establish infeasibility. The final gate resolves every deferred line. Only a meta diagnosis with `cause_class: INFEASIBLE` and the driver's reachability counter-proof can stop the loop on infeasibility.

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

- **Card geometry** [MEASURED, frozen card inspection] `Hq=32`, `Hkv=4`, `D=128`, `S=1`. The official card is `wl0–wl15` at batch 1, `wl16–wl31` at batch 64, and `wl32–wl47` at batch 16. Load each workload's axis values and safetensors from the card, including page counts larger than the live index count. [Workload card](eval/leaderboard/problem.json)
- **Seed identity** [MEASURED, official submission 106717] 0.841698 SOL, 45/48 timed. The matching `kernel.py` and `prior/submission.py` have SHA-256 `ee0dda1218fa6a81dac5e82fad0ef4339efc207ba389540edb9290b175662aa7`. [Seed](kernel.py) · [Campaign record](prior/B200_CAMPAIGN.json)

| Case | Card UUID | Batch | Pages | Indices | [MEASURED, official submission 106717] |
|---|---|---:|---:|---:|---|
| wl9 | `0bc37876-1ce8-4ffb-bbe3-355246307e21` | 1 | 9,347 | 102 | Timed, grouped-direct control |
| wl10 | `092f2c35-bc7c-4500-8d8b-bbab6db5faa4` | 1 | 9,317 | 72 | RUNTIME_ERROR, grouped-direct target |
| wl13 | `cd278c2b-6d8f-4d0b-8be4-fdd9f6616a64` | 1 | 9,332 | 87 | RUNTIME_ERROR, grouped-direct target |
| wl18 | `75643386-e1af-43d9-82bf-badbf5a9b877` | 64 | 33,183 | 33,167 | Timed, split producer–merge control |
| wl19 | `eaae4f8a-f881-4562-9f3b-07c4535ac6b1` | 64 | 35,359 | 35,343 | RUNTIME_ERROR, split producer–merge target |
| wl20 | `2c578c41-ea03-4622-b8be-ebff894ee10c` | 64 | 37,535 | 37,519 | Timed, split producer–merge control |

- **Runtime replay** [MEASURED, harness inspection] Seed 200, 10 correctness rounds, 10 warmup calls and 50 timed calls for the standard timing protocol. Replay the cumulative seeded shift sequence from an initial zero offset in 256-byte steps up to 2,048 bytes per shift, with input and destination tensor setup outside timing. [Judge](eval/leaderboard.py)
- **Shared-memory hypothesis** [MEASURED, seed SM100 cross-compile in the diagnosis] The three grouped-direct cases share a 128-token tile and the BF16 `tcgen05.mma` path compiles with 53,256 bytes of dynamic shared memory. The batch-64 producer uses a 128-token tile and BF16 `mma.sync` with 40,960 bytes. [ESTIMATE] Under the B200 policy, the grouped-direct footprint exceeds the 48 KiB default and fits the 227 KiB opt-in cap. The 228 KiB per-SM ceiling permits at most four grouped-direct or five split producer CTAs from dynamic shared memory alone. Static allocation, alignment, registers, threads, and TMEM may lower those bounds. A passing grouped-direct control gives an opt-in comparison at the same specialization. [Hardware policy](prior/HARDWARE.md)
- **Scratch hypothesis** [MEASURED, CPU check of the official offsets in the diagnosis] On wl19, the producer and merge agree on slot ownership and the busiest row uses 26 live tiles with the target capped at 148 splits. Check actual live scratch writes and synchronized completion before changing slot arithmetic. [Workload card](eval/leaderboard/problem.json)
- **Regression evidence** [MEASURED, official submission 107771] The latest completed variant scored 0.74719 SOL with 40/48 timed. Its runtime errors were on wl7, wl16, wl17, wl30, wl33, wl38, wl42, and wl47. The different failing set is the reason to require whole-card official confirmation after the targeted repair. [Campaign record](prior/B200_CAMPAIGN.json)
