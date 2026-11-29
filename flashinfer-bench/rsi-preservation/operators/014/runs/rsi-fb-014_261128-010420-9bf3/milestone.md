# Paged causal grouped-query prefill milestone

## 0. Problem statement and target

- Compute causal grouped-query prefill against indexed BF16 KV pages through the card's destination-passing entry point. The frozen card supplies the eager FP32 correctness reference, workload inputs, and judge.
- `eval/bench.py` runs the frozen judge and the device-window benchmark. `arch_baseline.json` supplies the B200 board timing reference on the CUPTI kernel-span window [MEASURED]. Its launch and NCU fields are empty. D0.1 uses an executable, workload-matched comparison for the topology evidence.
- The target device is NVIDIA B200 (SM100). GB300 (SM103) is for development correctness and diagnostics. Apply the B200 ceilings in the Worked Example on both devices, including concurrent CTA allocations and the scheduling cap for device-sized grids and workspaces. Rank by official B200 SOL with complete coverage.
- The configured device-window stop and its relation to the board baseline are listed in the Worked Example.

target_ms: 0.0000687179
target_window: device

## 1. Problem contract (Math Spec)

| Tensor or scalar | Contract |
|---|---|
| `q`, `output` | BF16, `[total_q, query_heads, head_dim]` |
| `k_cache`, `v_cache` | BF16, `[num_pages, page_size, kv_heads, head_dim]` |
| `qo_indptr`, `kv_indptr` | INT32, `[len_indptr]`, request offsets into query rows and KV page IDs |
| `kv_indices` | INT32, `[num_kv_indices]`, ordered physical page IDs for each request |
| `sm_scale` | FP32 scalar |
| `lse` | FP32, `[total_q, query_heads]`, base-two log-sum-exp |

- For local query position `i` in a request with `Q` query rows and `K` indexed tokens, the visible prefix length is `clamp(i + 1 + K - Q, 0, K)`. Each query head reads the KV head obtained by dividing its index by the query-to-KV grouping ratio and rounding down.
- Scale the query-key inner products by `sm_scale`. The output is the normalized softmax-weighted sum of the visible values, stored as BF16. `lse` is the natural log-sum-exp of the same scaled logits divided by `ln(2)`.
- An empty prefix writes zero output and negative-infinity LSE. An empty query range contributes no writes. The card owns the input layout and the two output destinations.

## 2. Decision DAG + phase order

| Phase | Delivery order | Acceptance |
|---|---|---|
| M0 | Frozen card and current green tree → D0.1 | `M0-gate` after same-tree smoke |

## 3. Decision details

### D0.1 Certify the per-dispatch resource topology

- **Action** — Certify the launched resource topology of the staged tree, starting with the grouped FP32 dispatch on the official failure cases in the Worked Example. [VERIFY: ncu-direct]
- **Purpose** — Distinguish bad launch geometry, a mismatched specialization, and excess resource use from a runtime failure that persists with the intended SM100 build, while holding the dispatch ABI and correctness contract fixed.
- **Trigger condition** — The board archive supplies timing only and an official workload has a runtime error or lacks a matched launch and resource record. Replay the recurring failure before the additional failure, using the frozen workload views and the actual entry point. Use the strongest incomplete executable seed and the grouped FP32 delivery as the matched comparison.
- **Cost** — The grouped FP32 path trades tensor MMA and staged supply for SIMD arithmetic, CTA layout and reduction exchange, and a larger register live set. Collect launch and build evidence separately from timing. Derive residency from the strictest rounded SM100 allocation, including concurrent shared memory, registers, warps, threads, CTA and cluster limits, and TMEM. Include the harness and native scratch in peak HBM accounting. The Worked Example records the measured tradeoff and its B200 residency estimate.
- **Depends on** — Frozen card inputs, staged executable seed, and delivery-tree identity.

**Topology contract and falsification**

| Contract item | Required predicate and evidence |
|---|---|
| Launch and ownership | The grouped sparse path has one launch per nonempty call, one logical compute slot per indexed token and KV-head group, and a disjoint tiled clear region. A compute slot whose aligned query position is outside its request is inactive. Record kernel name, grid and block, shared bytes, and the launch result per call. The measured matched grids are in the Worked Example. A mismatched launch, a compute/clear ownership conflict, a missing destination write, or any synchronized runtime error falsifies conformance. |
| Algorithm and precision | A CTA owns a query row and its query-head group in the compute region, with Q and FP32 output and normalization state retained across key tiles. Indexed K and V stream through the CTA. The grouped FP32 specialization uses BF16 storage and FP32 score, normalization and weighted-value arithmetic, with no cross-kernel intermediate. The seed's BF16 tensor MMA is the comparison path. Record arithmetic and operand families from the actual SM100 binary. Tensor MMA in the grouped FP32 specialization, reduced-precision accumulation, or an extra staged launch falsifies the ruling. |
| Issue order and live sets | [GATHER: serial] The grouped path issues each tile's page-index loads before their dependent payload loads, with no dedicated producer prefetch. Independent lanes and eligible warps can cover latency [ESTIMATE]. In the scoring segment live state comprises Q, running row statistics and output accumulator, plus the current indices, K tile and score partials. In the value segment the persistent state coexists with weights, V and the value partials. The scoring K and partials end their live ranges before the next tile, and staging a second live tile would breach this contract. Check the release points against lowered IR and SASS. A staged supply pipeline or a repeating spill load or store falsifies the stated budget. |
| Handoff and scratch | [SYNC: none] [PHASE: none] The grouped path uses CTA-cooperative compiler layout and reduction exchanges without dedicated supply warps or staggered consumer warpgroups. Its MMA-to-MMA intermediate ledger is **none**. The compiler scratch ledger covers layout conversions and cross-warp partials, with writes from the producing lanes and reads by the receiving layout or reduction lanes. The matched binaries show `STS`/`LDS` and `STSM`/`LDSM` families [MEASURED, Worked Example]. Record per-buffer byte ranges and read/write atoms from the lowered exchanges. Any additional shared region needs a named consumer and measured access evidence. An unexpected shared KV stage, CTA-to-CTA handoff, or TMEM allocation falsifies this grouped-path inventory. |
| Resource bounds | Measure or query static and dynamic shared separately. Check actual rounded register reservation and local spill, TMEM and scratch allocations for each replayed specialization. Require zero TMEM and no spill for the grouped FP32 replay, with dynamic shared below the measured matched seed. The register count is a residency input. Record the strictest resident CTA bound and the resource that determines it. A failed compile, allocation beyond the B200 limits, or lost residency needed for a launch falsifies the resource check. |

- **Replay evidence** — Preserve the exact source SHA, Triton/CUDA versions, workload UUID, original offsets and page IDs, tensor shapes, strides, dtypes, pointer alignment and launch geometry. Run the exact card entry point on SM103 and synchronize after each workload. Compile the same specialization for SM100 separately, record the cubin hash, and transcribe memory access, arithmetic and barrier families inside this decision's evidence record. Record issue order and wait target where an asynchronous supply path is observed. The offline SM100 build proves code generation. SM100 runtime requires the official B200 replay. On a repeated runtime failure, isolate the failing workload and compute/clear region via a driver launch probe and record the concrete error before proposing an implementation change.
- **Scope of smoke** — Beyond the two first replays, certify the launched specialization of each reachable small-request, single-query, sparse and dense dispatch with real card shapes. Record each launch and resource envelope. Where a tensor-MMA specialization has an MMA-to-MMA intermediate, record actual producer ownership and the consumer's required orientation, the observed shared exchange or register-alias ruling and its live range, and the evidence that would disprove it. Associate any split path with its destination and intermediate handoff. Keep stage count as a starting value observed for the selected specialization.

### M0-gate

- [ ] **Whole-machine smoke certificate** — Cite a passing same-tree driver launch probe. Every delivered kernel must lower and complete at its real card shapes. Synchronize each replay and record the launch result before submitting the separate `M0-gate` row.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — On each priority workload require the matched seed's `kernel_count`, `grid_size` and `block_size` per call, and grouped `smem_dynamic` below the matched seed footprint, with zero spill and zero TMEM. The reference footprints and measured launch geometry are in the Worked Example. Use per-workload launch telemetry and compiler resource reports when the workload-scoped NCU path is unavailable. Attach the same-specialization SM100 build and replay evidence from D0.1.
- [ ] **Indexed feed mechanism** [VERIFY: ncu-direct] — Where matched same-envelope architecture NCU is available, require `stall_long_sb` at most the measured reference value × 1.25 [ESTIMATE, POLICY §9]. The supplied board baseline has no such reading. When the matched collection path is structurally unavailable, apply the four-state ruling to that counter and use the scoped launch/resource mechanism above and the indexed-feed probe verdict. That probe changes a referenced page on a visible row and checks that both destinations follow the card reference.
- [ ] **Full correctness and coverage** [VERIFY: correctness] — Pass §5 on the delivered tree, including real timing activity for every frozen workload. Record official B200 coverage separately when available. For any split path, perturb a referenced input and verify the corresponding output changes as predicted. Record same-window timing against T_b. M0 has no absolute performance line.

## 4. Known dead ends

- A default profile of the single-query path and a reduced-launch sanitizer probe establish facts about their own launches. The Worked Example gives their scope. For a grouped replay, use the corresponding workload and full grid.

## 5. Global correctness / performance gate

- Use the card's frozen SOL correctness protocol per workload and tensor, including its NaN/Inf rules, per-workload matching thresholds, and complete writes to the destination tensors. Absolute and relative tolerances and the matching fraction are in the Worked Example.
- Preserve the full timed workload group and CUPTI kernel-span device-window protocol. Use official B200 SOL and completion status for promotion. Use local results for correctness, resource and compatibility diagnosis.

## 6. Rules

- Deliver in dependency order with free sub-step granularity. Before green, verify each high-risk runtime mechanism with its own smoke on insertion. Submit a gate as its own record. After green, per-commit evaluation applies. Reuse measured evidence only for the same tree, specialization, shape and applicable window. After the same bundle fails twice in a row, unbundle it. Record any resulting temporary placeholder with `[PLACEHOLDER: <decision> → <real form>]` and clear it with `[RESTORED: <decision>]` before the gate closes.
- Label observations `[MEASURED]` and cite their job or artifact. Label predictions `[ESTIMATE]` and record their basis. List joint budgets for bundled decisions and attribute their verdict to the bundle. Revert clear regressions in independent changes beyond noise.
- For each gate line, record PASS with its measured reading in one line. Remove N/A lines only for structural inapplicability. DEFERRED requires measured equal-envelope reference reachability, measured local nonresponse with a mechanism explanation, and a named later receiver and falsification experiment. The final structural gate resolves every deferral. INFEASIBLE requires a metric-by-metric reference counterproof and the qualifying meta diagnosis under template A.6.
- Read the staged tree, card, supplied `prior/`, and certified Triton KB. Reuse code only where its licence permits. Reject copied online code, disclosure of an optimized implementation body in this milestone, and changes to the frozen judge, workload coverage, or timing protocol.

Performance metric lines may appear in early milestones in a relaxed form as health checks, but
**the comment must state what exactly is being caught and what is let through**; the tightened
version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
INFEASIBLE.

Performance relaxation during the rebuild phase is distinguished by companion group, not applied
across the board: **intermediate commits inside a companion group** (declared in the ledger) are
expected to regress (let through, not refined; the performance account is settled at the group's
end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can
be estimated as positive) that regresses is a red flag of a dubious implementation → refine it
within this step before freezing, rather than letting it through and freezing.
**Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
implementation" cannot be told apart from "the concept is useless at this shape", so no forced
judgment — just A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid /
binary throughout, with no relaxed version and no deferral.

## Worked Example

- **Frozen card** [MEASURED, `eval/leaderboard/problem.json` and `eval/leaderboard.py`] — `wl0`–`wl29` have 32 query heads, 4 KV heads, head dimension 128 and page size 1. The default minimum matching fraction is 0.99 per tensor with absolute and relative tolerances of 0.01 each. The card allows matching negative infinity on both priority workloads.
- **Reference and stop** [MEASURED, `arch_baseline.json`] — B200 T_b geomean is 0.8024390242047663 ms. The configured device stop of 0.0000687179 ms [ESTIMATE, `task.toml`] corresponds to T_b divided by approximately 11,677 [ESTIMATE, same-window arithmetic].
- **B200 resource limits** [ESTIMATE, supplied hardware envelope and `prior/HARDWARE.md`] — 148 SMs, 48 KiB default and 227 KiB opt-in shared per CTA, 228 KiB shared per SM, 65,536 registers per SM and 255 per thread, 1,024 threads per CTA, 64 warps, 2,048 threads and 32 CTAs per SM, 512 TMEM columns per SM at target granularity, 8 CTAs per portable cluster, and 180,000,000,000 bytes total HBM including harness and workspace. Clamp `FK_TARGET_SMS` (148 locally when provided) to the queried device count for persistent grids, splits and per-SM scratch. Use the queried count when the override is absent. Normalize every capacity model to B200 = 1.0.
- **Official B200 priority** [MEASURED, `prior/B200_CAMPAIGN.json` and supplied official feedback] — The strongest incomplete trial **107612** scored **0.934669**, timed **29/30**, and returned `RUNTIME_ERROR` on `wl22` (`80999dca-1e0e-419d-bc3e-57f1ad13515a`). The latest completed trial **107774** scored **0.901493**, timed **28/30**, and returned `RUNTIME_ERROR` on both `wl22` and `wl16` (`b46462b9-d296-4bd3-8419-e808367b9b8b`). Replay `wl22` first and `wl16` second. Grouped FP32 trial **107851** was running in the supplied feedback. The public leader is **0.995919** and the campaign has no confirmed full B200 score at that snapshot.
- **Replay inputs** [MEASURED, card tensors and local replay] — `wl22` has 36 visible query rows with page IDs in `[6820, 553156]`. `wl16` has 28 visible query rows with page IDs in `[256, 224500]`. Both use Q/output strides `(4096, 128, 1)`, K/V strides `(512, 512, 128, 1)` and LSE strides `(32, 1)` in elements. Their replay tensor pointers had zero residue modulo 256 bytes. Use the original INT32 offset and page-index tensors and the card allocator when repeating the launch.
- **Matched launch and build evidence** [MEASURED, direct GB300 replay using frozen card inputs, Triton 3.6.0 and CUDA 13.1 cuobjdump] — Both sources completed one `_sparse` launch per workload, at 128 threads per CTA. `wl22` used 1,416 CTAs and `wl16` used 788 CTAs. The seed `be12ddde25ccabb249f8d2a118c24d0458d4201d071f16ba0e2029a97ec576f2` used a 32-key tile and three stages. The grouped delivery `46f784aac9cdba1404c5a9f2968e0ea03ebef0e01ce706144c8bdc926fa33c68` used eight query heads per compute CTA, a four-key FP32 tile, four warps, one stage and eight query rows per clear tile. With the same launch specializations compiled offline for SM100, Triton shared bytes per CTA decreased from 21,632 to 2,048, the reported registers increased from 80 to 96 per thread, and both builds reported zero local bytes and zero TMEM. The register budget alone limits these to at most six seed or five grouped CTAs per B200 SM [ESTIMATE, 128 threads and 65,536 registers per SM]. Confirm effective residency with all rounded allocations and limits.
- **SM100 disassembly** [MEASURED, same offline builds] — Both seed specializations contain `HMMA`, `LDGSTS` and `DEPBAR`. Both grouped FP32 specializations contain `FFMA` and `FFMA2`, shared stores and loads including `STSM` and `LDSM`, and CTA barriers, with zero `HMMA` or `LDGSTS`. The grouped SM100 cubin SHA-256 values are `82ac5fbd31abaf01fd5d0c8b06d5e07281942d17249ee8dce06fe69b90a12ba1` (`wl22`) and `9ecd3e0ddaa4cdc8672a8789c41e2be33c41679936a80b0fd3b8bba5c2807686` (`wl16`). Official **107851** is the runtime check for the delivered specialization on B200.
- **Local job scope** [MEASURED, jobs 1795828305, 1795829830 and 1795830502] — The reduced seed `wl22` memcheck reported zero errors. The grouped delivery passed all 30 workloads locally. The archived NCU profile covered `_one_query` on `wl0`. The priority replays above provide the `_sparse` launch evidence for D0.1.

**Frozen workload axes** [MEASURED, card manifest]

| Workload | Requests | Query rows | Indexed KV | Physical pages |
|---|---:|---:|---:|---:|
| `wl0` | 1 | 1 | 33 | 50 |
| `wl1` | 28 | 12,383 | 1 | 85 |
| `wl2` | 1 | 16 | 2 | 86 |
| `wl3` | 3 | 80 | 4 | 15,898 |
| `wl4` | 28 | 15,783 | 25 | 62,875 |
| `wl5` | 35 | 9,145 | 39 | 114,143 |
| `wl6` | 63 | 13,108 | 94 | 139,067 |
| `wl7` | 63 | 8,342 | 88 | 181,724 |
| `wl8` | 1 | 178 | 2 | 61,699 |
| `wl9` | 42 | 15,910 | 55 | 224,323 |
| `wl10` | 1 | 16,384 | 2 | 27,915 |
| `wl11` | 18 | 7,938 | 16,403 | 291,614 |
| `wl12` | 1 | 42 | 2 | 15,898 |
| `wl13` | 51 | 16,189 | 57 | 274,149 |
| `wl14` | 1 | 398 | 2 | 16,732 |
| `wl15` | 2 | 14 | 2 | 184,865 |
| `wl16` | 22 | 5,404 | 28 | 224,501 |
| `wl17` | 1 | 2 | 2 | 61,619 |
| `wl18` | 61 | 9,823 | 133 | 403,995 |
| `wl19` | 4 | 126 | 11 | 138,584 |
| `wl20` | 26 | 4,061 | 47 | 401,913 |
| `wl21` | 63 | 9,277 | 117 | 514,213 |
| `wl22` | 8 | 10,143 | 37 | 553,157 |
| `wl23` | 27 | 15,344 | 48 | 556,622 |
| `wl24` | 1 | 1,210 | 1 | 176,707 |
| `wl25` | 1 | 1,200 | 3 | 444,449 |
| `wl26` | 63 | 14,263 | 142 | 626,709 |
| `wl27` | 1 | 5 | 1 | 683 |
| `wl28` | 62 | 11,763 | 148 | 612,942 |
| `wl29` | 1 | 13 | 2 | 62,875 |
