# rsi-fb-007 milestone

## 0. Problem statement and target

- Scope is the full FP16 GEMM card in `eval/leaderboard/problem.json`. The frozen workload table is in the Worked Example. Use `gpu_entry.sh` and `eval/bench.py` for the card and `eval/ncu_run.py` for scoped profiling.
- The definition reference is eager `A @ B.T`. The device-time denominator is official B200 board `T_b`. The target is the card’s same-window geometric mean of `T_SOL` [MEASURED, frozen board rows]. The reference device geomean is in §2.
- Grade on B200 SM100/SM100a. Use GB300 SM103 for correctness, compatibility and profiling within the B200 limits in §5. Aim for full coverage and leadership by official B200 SOL.

target_ms: 0.0060404858
target_window: device

## 1. Problem contract (Math Spec)

- Destination-passing interface `run(A, B, C)`. Inputs are FP16 `A[M,K]` and `B[N,K]`. The caller provides FP16 `C[M,N]`.
- Each logical output is `C[m,n] = sum_k A[m,k] * B[n,k]`, stored in FP16. Respect supplied strides, write every valid output and preserve inputs. An empty row extent has no output elements.
- Measure the complete A/B-to-C span per call under the frozen benchmark, including every launch and output write.

## 2. Decision DAG + phase order

- M0 establishes the resource topology of the runnable checkpoint. The delivered checkpoint is the implementation prerequisite outside this milestone’s DAG. Execute the new leaf D0.6, then submit `M0-gate`.
- M1 follows `M0-gate`. Deliver D1.1 as a standalone operand-stage experiment, then submit `M1-gate`. Queue the delivered D0.5 source for official B200 grading independently of the D1.1 variant.
- [MEASURED, B200 `arch_baseline.json`] The board `T_b` device geomean is 0.016594995338012168 ms with `cupti_kernel_span`. The board archive provides timing and coverage. The scoped incumbent profiles and checkpoint SM100a compilation in the Worked Example provide the structural comparison.

## 3. Decision details

### D0.6 Certify the workload-scoped M0 resource topology [VERIFY: ncu-direct]

- **Action** — Establish a reproducible launch, shared-access and live-set contract for the checkpoint’s direct dense route, starting with the paired official failure replays.
- **Purpose** — Locate the first difference between dispatch, SM100 compilation, synchronized launch and complete output. Distinguish the direct route from the incumbent persistent route and the previous split-K trial using the actual launch ledger.
- **Trigger condition** — Official B200 recorded a runtime error on the priority geometries in the Worked Example and the current checkpoint has no matching official result. Start with the strongest incomplete seed’s sole failed UUID and the split-K trial’s priority UUID. Use the latest completed trial’s failed UUIDs as coverage controls after the priority pair.
- **Cost** — The direct route requires CTA-private operand staging, MMA completion state, an FP32 TMEM tile and a short FP16 layout exchange. Charge shared allocation padding and simultaneous residency under §5. Certification costs scoped SM100 compilation and synchronized smoke/output checks, followed by the unchanged full-card evaluation.
- **Depends on** — The delivered first-green direct-route checkpoint identified by source hash in the Worked Example.
- **Build self-check** — At each priority UUID, record source hash, device target, tensor shapes, strides, dtype, observed pointer alignment, selected route, ordered launches and results after synchronization. For each launch record grid, block, shared and TMEM allocation, register allocation, spills and opt-in requirements. Validate the exported SM100 binary and run scoped GB300 diagnostics using `FK_LB_WORKLOAD_SCOPE`. Run with fresh inputs and check complete destination writes, including the last partial tile, against the frozen judge. For a failure, record the first failing launch or output region and its resource or layout predicate. If a scoped result calls for changing any delivered foundation decision, submit the measured evidence for pricing. [ESTIMATE] A repair keyed to an observed alignment, tail, or launch-resource predicate is a candidate pending that evidence.

**Launch and intermediate-consumption ledger**

| Route | Work ownership and required launch order | Intermediate consumption |
|---|---|---|
| Priority direct dense route | Each CTA owns its valid output tile through the full K reduction and writes it within the same launch. The CTA uses FP16 operands and holds its FP32 accumulator in TMEM. | The accumulator feeds only its FP16 epilogue and is released after readback. No MMA-result-to-MMA-operand consumption or global partial workspace. |
| Inherited coverage controls | Check the dispatch and completed launch for the thin CTA-local reduction, swapped persistent direct store, and persistent segmented store controls. Bind each observation to its exact workload and source. | Thin reduction consumes CTA-local partials. Persistent TMEM results feed the existing writer. Only the segmented writer uses the existing TMA output exchange. |
| Incumbent and historical comparison | The incumbent has a persistent single launch on the priority pair. The historical split-K decision declares separate partial production and merge. Keep the checkpoint’s launch identity and counts distinct in the evidence record. | The historical partials pass through global FP32 storage and feed a reduction. |

- Direct route handoffs are CTA-local [SYNC: none]. Addresses are affine [GATHER: none]. There is one MMA consumer chain per tile [PHASE: none]. SM100 lowering and disassembly establish the following direct-route entries [MEASURED, Worked Example].

| Shared resource | Write atom and owner | Read atom and consumer | Lifetime |
|---|---|---|---|
| A and B stage rings | Vector asynchronous global-to-shared copy by the CTA. A’s invalid rows are zero-filled. | Shared descriptors for the FP16 MMA operand pair. | Each stage remains live from fill issue through retirement of its last MMA consumer. |
| MMA completion state | CTA initialization and MMA completion arrival. | Parity wait for the matching completion phase by the CTA. | From initialization through the final consumed phase and invalidation. |
| TMEM handle and allocator control | Scalar shared publication during setup and teardown. | Scalar shared acquisition by the participating CTA threads. | Setup through release of the TMEM allocation. |
| FP16 output layout exchange | Packed FP16 shared stores from the TMEM readback lanes. | Scalar FP16 shared loads by the destination store lanes, followed by packed global stores. | After operand drain through the last layout read. Charge the physical shared allocation once when the lowering reuses operand storage for this exchange. |

**Issue order and segmented live-set contract**

| Segment | Required order and overlap | Allowed coexistence |
|---|---|---|
| Setup | Publish the TMEM handle and initialize completion state before operand issue. | CTA tile coordinates, bounds, pointers, stage state and allocator state. |
| Feed and accumulate | Prefill operand stages. Wait for the current A and B copy groups while allowing later fills to remain pending. Issue descriptor-fed MMA and signal its completion. Await the prior consumer of a slot before its overwrite. Future operand fills may overlap the current MMA chain. | Current and prefetched operand payloads in shared memory, current/prior descriptors, addresses, row predicates and phase state. The FP32 accumulator stays in TMEM. |
| Drain, readback and convert | Wait for the final MMA phase and drain pending copies before reading TMEM and reusing shared storage. Convert each readback fragment to FP16 and end its FP32 live range at conversion. | Address and predicate state, one readback fragment set and its packed FP16 output. |
| Redistribute and store | Publish the FP16 exchange before store lanes read it. Store only valid output rows. | FP16 output values, exchange and destination addressing, and store predicates. |
| Teardown | Release TMEM after its last read and complete CTA cleanup. | Allocation handle, phase and cleanup state. |

- Apply the per-segment non-accumulator caps in the Worked Example. If a segment exceeds its cap or spills, shorten converted fragment lifetimes first, then shorten address/control lifetimes inside the same topology. If the miss persists, report the first over-budget segment, live values and spill reading for a new verdict. Stage count and wait depth are starting compiler observations. The contract fixes the dependency and overlap relationships.

### M0-gate — Gate

- [ ] **Whole-machine smoke certificate** [VERIFY: correctness] — Cite a same-tree runner `PROBE PASS` for synchronized real-shape launches of each delivered kernel with scope cleared. Check native SM100 launch completion on the two priority UUIDs against matching official B200 evidence. Use the official per-UUID completion rows when a separate smoke endpoint is unavailable.
- [ ] **Correctness** [VERIFY: correctness] — Pass the frozen full-card judge and integrity checks. Record the two priority output checks with complete, finite, in-bounds writes on the frozen shapes and inputs. Official B200 acceptance requires a passing outcome for each workload on the exported source.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] — Match the direct route’s launch ledger in the Worked Example and check §5 with compiled allocations and zero local spill-load and spill-store sectors. Compare the shared access and per-segment lifetime records with the SM100 lowering as probe evidence.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — For each priority replay, require the direct launch’s `smem_dynamic` and median `stall_barrier` to meet the measured-incumbent-relative bands in the Worked Example. Use synchronized scoped profiling of the same workload and toolchain. Re-attribute any miss before closing, even if correctness and aggregate timing pass.
- [ ] **Gate row** — Submit `M0-gate` as its own row and report the full-card device geomean relative to §2. Record official B200 full-coverage SOL for promotion.

| Ruling | Required record |
|---|---|
| PASS | One measured line identifying the job or submission and the reading. |
| DEFERRED | For an eligible metric, cite measured same-envelope reference reachability, measured local nonresponse with attribution, and a named later gate and falsification test. At the last structural gate, resolve the line or rule INFEASIBLE with evidence. Correctness and structural completion are binding. |
| INFEASIBLE | Give the metric-by-metric comparison and a reachability counter-proof under §6. |
| N/A | Remove the line when runtime evidence establishes structural inapplicability. |

### D1.1 Tune operand stage depth for segmented persistent calls with a row tail [VERIFY: ncu-direct]

- **Action** — A/B the operand ring depths in the Worked Example on the delivered checkpoint, selecting the candidate depth only when the existing dispatch selects the segmented persistent route and the logical row extent leaves a partial final row tile.
- **Purpose** — Test whether freeing one operand stage of shared memory improves official B200 coverage on the segmented tail route while preserving the existing FP16 MMA, FP32 accumulation and output drain.
- **Trigger condition** — Start with the repeated official runtime failure on the segmented tail replay in the Worked Example. The delivered checkpoint completed that replay on GB300, and the SM100a resource report motivates a shared-memory headroom hypothesis.
- **Cost** — [ESTIMATE] A shallower ring reduces the prefetched operand span and can expose load latency. The expected allocation saving and residency bound are in the Worked Example. Preserve tile shape, worker cap, warp roles, accumulator slots, output exchange and launch order. Check §5 for both depths, including actual opt-in, padding and register allocation.
- **Depends on** — ⇐ D0.6. Use the delivered checkpoint as the control and change only the operand depth on the selected path.
- **Build self-check** — Cross-compile both exports for SM100a with the same toolchain and confirm FP16 `tcgen05.mma` with FP32 accumulation. Record the compiled `STAGES` specialization and physical A/B ring extents, launch block and grid, shared and TMEM allocation, registers, spills and opt-in. Replay the failed UUID first on GB300 using the frozen shapes, strides and dtype, recording pointer alignment and checking synchronized completion, full destination writes, tail guards and final store drain. Check every other segmented tail and the full-tile control in the Worked Example before running the frozen full-card judge.

### M1-gate — Gate

- [ ] **Correctness** [VERIFY: correctness] — Require synchronized scoped replay and a full-card GB300 judge and integrity pass under the B200 launch limits. Record a same-tree `PROBE PASS` for the tail and full-tile controls.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — On the priority replay, require scoped `smem_dynamic` to fall against the paired control and confirm that the SM100a allocations have the physical ring depths in the Worked Example. Account for the estimated operand-payload delta and reconcile any difference with compiled barrier storage, layout padding and other shared allocations. Use the compiled allocation report when scoped NCU is unavailable. A missing slot reduction or unchanged shared footprint leaves the mechanism unverified.
- [ ] **Gate row** — Submit `M1-gate` separately. Report full-card device geomean against the frozen B200 `T_b` and target in §2 and §0. Use GB300 readings for diagnosis. Record official coverage, failed UUIDs and SOL from both exports against the board and public leader in the Worked Example. Require full coverage for promotion and rank fully covered exports by official B200 SOL. A repeat failure on the priority UUID after the verified allocation reduction falsifies the proposed headroom repair for that replay. Apply the four-state ruling table above to gate closure.

## 4. Known dead ends

- Prior B200 failures in the Worked Example establish workload and source identity. Require first-failure evidence before attributing any failure to a particular atom, wait, or allocation.

## 5. Global correctness / performance gate

- Preserve the frozen card, integrity checks, correctness tolerances and device timing protocol. Compare device time against the board baseline in §2. Use only verified official B200 results to rank candidates, and require full workload coverage for promotion.
- [ESTIMATE, B200 hardware bounds from `prior/HARDWARE.md` and run policy] Shared memory ceilings are 48 KiB default or 227 KiB opt-in per CTA and 228 KiB per SM. Limits are 65,536 32-bit registers per SM and 255 per thread, 64 warps, 2,048 threads and 32 CTAs per SM, 1,024 threads per CTA, and 512 TMEM columns per SM. Use the strictest residency limit including allocation granularity, padding and co-resident CTAs. Use at most 8 CTAs per cluster unless explicit SM100 support and opt-in permit up to 16. Account for all allocations and runtime headroom in the 180,000,000,000-byte HBM budget.
- [ESTIMATE, B200 scheduling policy] Cap persistent workers and SM-indexed workspace by the smaller of the queried SM count and `FK_TARGET_SMS`, using the queried count when the override is absent. Normalize throughput assumptions for the exact FP16 path to B200 = 1.0. Treat GB300 timings and counters as diagnostic.

## 6. Rules

- Deliver the decision at any granularity that preserves the same topology and record every commit once with its evidence. Shared budgets or coupled changes must be declared before delivery. Preserve the measured performance watermark outside declared companion groups. Submit the gate independently.
- Use [MEASURED] with the job, submission or artifact for observations and [ESTIMATE] for predicted or proposed bounds. Record what each relaxed health band detects and what it admits. Correctness and topology completion stay binary.
- Mount high-risk launch mechanisms individually and smoke each before the next. If the same bundle fails whole-machine twice in a row, unbundle it and use a conservative temporary form for the implicated mechanism, then retest each member individually after green.
- Freeze the API and certified topology at M0. Preserve the official evaluator, reference, data, tolerances and workload coverage. Use available workspace code within its license and public sources for mechanism descriptions. Keep implementation bodies and copied code out of the milestone.
- An INFEASIBLE stop requires a measured reachability counter-proof on the same hardware envelope and window, a metric-by-metric comparison, and meta’s determination that the optimized floor exceeds the documented stop margin.

## Worked Example

- [MEASURED, frozen card] `N = K = 4096`. Dense A, B and C are FP16 with element strides `(4096, 1)`. Judge defaults are `max_atol = max_rtol = 0.01` and `required_matched_ratio = 0.99`. Record actual pointer alignment on each replay.

| Workloads | M in card order [MEASURED, frozen card] |
|---|---|
| wl0–wl15 | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136 |
| wl16–wl29 | 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24 |
| wl30–wl42 | 16, 8, 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 |

- [MEASURED, `student/status.jsonl` and job 1795829051] The delivered D0.5 checkpoint is commit `decc56285e3a9c28be51ab1c7e72af49f28feca6`, source SHA-256 `6a2ba2053fbbc004470a432cc7cbc78f0628057d460a863c88b0e443da5ca1e0`. The frozen GB300 judge passed all 43 workloads, including wl28 and wl29. Official B200 acceptance for that source is open.
- [MEASURED, official campaign and live B200 feedback] Best incomplete submission 107418 scored 0.410859 with 42/43 timed. Submission 107753 scored 0.344856 with 37/43 timed. Latest completed submission 107826 scored 0.38267 with 40/43 timed. The public leader is 1.0 and no fully covered campaign score has been verified.

| Replay order | Submission and failed UUID [MEASURED, official result and card] | Board `T_b` ms [MEASURED, frozen card] | Check on the current source |
|---|---|---:|---|
| wl28 (M=32) | 107418 sole `RUNTIME_ERROR`, `5230e6ed-48b8-4765-bc9f-a7cdaabed615` | 0.013984 | Complete SM100 launch, both full row tiles and complete output. |
| wl29 (M=24) | 107753 `RUNTIME_ERROR`, `73212638-6584-476b-848d-2cb8ce0b829c` | 0.0129755 | Complete SM100 launch, masked second row tile and complete output. |
| wl18 (M=112) | 107826 `RUNTIME_ERROR`, `27fa4c34-6e08-459a-a8c4-f37b7cdb037b` | 0.013344 | Swapped persistent direct-store coverage control. |
| wl31 (M=8) | 107826 `RUNTIME_ERROR`, `4cdab8cd-cb6b-4e73-8fe0-75b55fd784b5` | 0.015040 | Thin CTA-local reduction coverage control. |
| wl39 (M=2053) | 107826 `RUNTIME_ERROR`, `8a8311fa-8bb6-487d-8a36-7378e9680df8` | 0.058368 | Segmented persistent tail and final store-drain coverage control. |

- [MEASURED, delivered D0.5 source and Triton 3.6.0 SM100a lowering] Dense direct dispatch requires contiguous A, B, C with 16-byte-aligned bases and `17 ≤ M ≤ 32`. The output tile is 16 × 64 with K slice 128, four warps and three requested stages. Each priority case uses the same runtime-M specialization, with FP16 `tcgen05.mma` and FP32 TMEM accumulation. The copy pipeline has three physical slots and waits for the current operand pair with two later copy groups allowed pending. The final wait drains the copy groups before operand storage is reused. SM100a cross-compilation records 61,456 dynamic shared bytes and 32 TMEM columns per CTA with zero local and stack bytes. Include the 1,024-byte binary shared reservation conservatively in capacity calculations. [ESTIMATE, B200 envelope] Shared-memory opt-in is required and the chosen allocation permits at most three CTAs per SM. The inherited persistent worker cap is 148 locally under the B200 scheduling policy.

| Scope | Native launches per call | Grid | Block | Dynamic shared bytes per CTA | Median `stall_barrier` |
|---|---:|---|---|---:|---:|
| wl28 / wl29 direct checkpoint | 1 | (2, 64, 1) | (128, 1, 1) | 61,456 | 1.99 / 1.99 |
| wl28 / wl29 incumbent seed | 1 | (64, 1, 1) | (256, 1, 1) | 147,692 | 7.585 / 7.48 |

- [MEASURED, locked GB300 scoped NCU audit, 2026-11-28 01:35–01:36 UTC] The table compares D0.5 with its parent `346d7abf515ac6d4721f5086871a59675c1260a3`, whose kernel hash matches 107418. Each scope had eight completed profiled calls and zero local load and store sectors. The board architecture baseline has no NCU metrics.
- [ESTIMATE, based on the scoped comparison] For the mechanism gate, each direct scope must use at most 0.50× its paired incumbent dynamic shared bytes and at most 0.50× its paired incumbent median `stall_barrier`. The bands catch return to the persistent feed footprint or extra CTA handoff waiting, and admit moderate variation around the measured direct footprint and stall share.
- [MEASURED, D0.5 SM100a `nvdisasm -plr` live-range audit] Peak live GPR/UGPR words for setup, feed-plus-MMA, drain/readback/conversion, redistribution/store and teardown are 18/32, 30/48, 19/8, 13/7 and 17/32, respectively. GPR counts are per lane and UGPR counts are per warp. [ESTIMATE, conservative per-segment caps] Use those measured totals as ceilings on non-accumulator live words in each corresponding segment. The readback bound conservatively includes FP32 fragments in transit before conversion. These are liveness bounds, with compiler allocation governed by the B200 envelope.

- **D1.1 B200 priority** — [MEASURED, live B200 feedback and `prior/B200_CAMPAIGN.json`] The priority is wl39 from the replay table. Latest completed submission 107826 scored 0.38267 with 40/43 timed. Submission 106680 scored 0.392851 with 40/43 timed and also reported `RUNTIME_ERROR` on the same wl39 UUID. Submission 107418 scored 0.410859 with 42/43 timed and motivates the independent D0.5 wl28 export.
- **D1.1 A/B scope** — [MEASURED, delivered source and frozen card] The segmented route has output tiles of 128 × 256, K slices of 64 and four operand stages in the control. Replay wl39 first, then the other segmented row tails wl37 and wl41. Use wl40 as the full-row-tile dispatch control. [ESTIMATE, candidate] Use three operand stages for the entire segmented call when its last logical row tile is partial.
- **D1.1 resource comparison** — [MEASURED, job 1795830203] The control passed synchronized GB300 replay at wl39. Its SM100a build reports 256 threads per CTA, 204,900 dynamic shared bytes, a 1,024-byte binary shared reservation, 512 TMEM columns, 255 registers per thread and zero local and stack bytes. [ESTIMATE, FP16 tile payload] Removing one stage saves `2 × (128 + 256) × 64 = 49,152` operand bytes per CTA before barrier and padding changes. With other allocation terms held constant, estimate 155,748 dynamic shared bytes plus the binary reservation. Budget opt-in shared memory and at most one resident CTA per SM under the unchanged TMEM layout, and verify both with the actual compile report.

