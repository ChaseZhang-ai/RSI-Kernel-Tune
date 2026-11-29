# rsi-fb-011 milestone

## 0. Problem statement and target

- **Operator** — Dense FP16 matrix multiplication with the weight operand transposed. The fixed card group is in Worked Example.
- **Reference** — [MEASURED] `arch_baseline.json` supplies the official B200 device-window geometric mean `T_b` of 0.07118616651002772 ms. The configured reference supplies timing only. Its kernel inventory and NCU signature are empty. D0.6 uses the delivery's workload-matched GB300 binaries and probes for topology evidence. The eager definition in the frozen card is the correctness reference.
- **Hardware and runner** — Target B200 SM100/SM100a. Use the card's locked GB300 runner for local mechanism and correctness checks and compile the export for SM100. Apply the B200 resource ceilings in Worked Example.
- **Target** — [MEASURED] The frozen board's workload-level `T_SOL` readings give a device-window geometric mean of 0.0395617509 ms, equivalent to `T_b / 1.7993684514`. This is the prior campaign milestone's device-window target. Judge campaign progress with a fully timed official B200 SOL result.

target_window: device
target_ms: 0.0395617509

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype | Layout |
| --- | --- | --- | --- |
| A | M × K | FP16 | Row-major, K contiguous |
| B | N × K | FP16 | Row-major, K contiguous |
| C | M × N | FP16 | Row-major, N contiguous |

- **Equation** — `C[m,n] = sum_k A[m,k] * B[n,k]`, stored in FP16. The card's eager reference computes `torch.matmul(A, B.T)`.
- **Interface** — `run(A, B, C)` writes the complete result into caller-allocated C and preserves the card's ABI, workload group, integrity checks and timing boundary.

## 2. Decision DAG + phase order

| Phase | Ordered delivery | Closing gate | Goal |
| --- | --- | --- | --- |
| M0 | Current green launch checkpoint → D0.6 topology audit | `M0-gate` | Qualify the runnable dispatch and freeze its operand paths, exchange atoms and paired schedule and live-set contracts. |

The existing D0.6 KEEP supplies the launch checkpoint. The topology audit is an additive completion record on that tree and is checked at the standalone gate.

## 3. Decision details

### D0.6 Complete the current launch topology contract

- **Action** — Certify the currently dispatched reduction, warp-MMA, CTA tensor-core and persistent tensor-core paths against the workload-matched contract below. [VERIFY: correctness]
- **Purpose** — Establish which values occupy shared memory, registers and tensor memory, and which independent work is eligible to run across each wait, before the foundation is used for later tuning.
- **Trigger condition** — The delivered tree has a correctness KEEP. Before closing M0, match the probe to the delivered source and real card workloads, including the full-row route for the latest reported official failure.
- **Cost** — A locked local scope probe and compiled-artifact inspection. The CTA tensor-core paths hold operand stages and one FP32 TMEM tile. The persistent path also holds an alternate FP32 TMEM tile and a reusable output slice. The warp-MMA paths hold the FP32 chain in lane registers. Account for per-segment address, phase and payload overlap and for aggregate B200 residency.
- **Depends on** — The existing runnable KEEP checkpoint recorded in Worked Example.

**Consumption and shared-memory inventory**

The intermediate ledger for an MMA result later used as an MMA multiplicand is **none**. Every MMA result belongs to the running FP32 accumulator of its output tile and reaches the FP16 epilogue after the last reduction beat. The scalar path reduces FP32 values across lanes and warps. The inventory below records the separate operand, reduction and output consumers that endorse the shared allocations. Atom observations are [MEASURED, local job d06-current.WGtyqil4]. An extra exchange, a missing read/write face, or a read preceding producer completion falsifies the corresponding row.

| Path and value | Producer / shared write atom | Consumer / shared read atom |
| --- | --- | --- |
| Scalar cross-warp FP32 reduction scratch [SOURCE: smem] | Warp partials and reduced values via scalar `STS` | Finishing reduction or output lanes via scalar `LDS`, with warp shuffles for the lane-local combine |
| Scalar packed-output exchange, reusing reduction scratch [SOURCE: smem] | Packed FP16 via `STS.64` | Output lanes via `LDS.U16` before scalar global stores |
| Single-stage warp-MMA A and B operand slices [SOURCE: smem] | Per-operand vector `STS.128` from pointer-load registers | `LDSM` into the warp MMA fragments |
| Pipelined warp-MMA A and B operand rings [SOURCE: smem] | Per-operand `LDGSTS.E.BYPASS.128` async global-to-shared copies, with row masking on A | `LDSM` into the warp MMA fragments |
| Both warp-MMA packed-output exchanges [SOURCE: smem] | `STSM` after register accumulation and FP16 packing | `LDS.128` into the global-store layout |
| Full-row CTA tensor-core A and B operand rings [SOURCE: smem] | Per-operand `LDGSTS.E.BYPASS.128` async global-to-shared copies | `UTCHMMA` directly consumes the two shared descriptors |
| Full-row CTA tensor-core packed-output exchange [SOURCE: smem] | `STS.128` after TMEM readback and FP16 packing | `LDSM` into the global-store layout |
| Weight-first CTA tensor-core A and B operand rings [SOURCE: smem] | Per-operand `UTMALDG.2D` into the shared stages | `UTCHMMA` directly consumes the shared descriptors, with B owning the accumulator's first dimension |
| Weight-first CTA tensor-core packed-output exchange [SOURCE: smem] | Scalar `STS` of packed words for the narrower row tile or `STSM` for the wider row tile | `LDS.U16` or `LDS.128` respectively, in the row-major writeout path |
| Persistent A and B operand rings [SOURCE: smem] | Per-operand `UTMALDG.2D` under a common readiness phase | `UTCHMMA` directly consumes both shared descriptors before the reuse signal |
| Persistent packed-output stage [SOURCE: smem] | `STS.128` after TMEM slice readback and FP16 packing | `UTMASTG.2D` transfers the staged slice to C |
| CTA tensor-core synchronization and allocation state [SOURCE: smem] | Compiler barrier initialization and completion arrivals, plus TMEM allocation bookkeeping | Phase waits and allocation/deallocation bookkeeping. Persistent stages track ready/freed and accumulator slots track done/released. These bytes are included in the allocation bill. |

**Issue order and live-set contract**

Each row pairs an observed issue/hiding relation with the values it permits to coexist. Use the row's matched segment caps in Worked Example. A reduction beat means a complete staged K tile. Supply stage counts and instruction wait depths are observed starting settings. Freeze the producer/consumer relation and the wait target.

| Path and segment | Observed issue order, wait target and hiding relation | Values allowed to coexist |
| --- | --- | --- |
| Scalar setup, supply and reduction | Stream pointer loads into FP32 multiply and sum. Use warp shuffle reduction, then publish warp partials before cross-warp reads. The CTA rendezvous targets partials from the current output tile. There is no async operand pipeline. | Addresses, live FP32 products and partials, then the reduced values. Shared reduction scratch may be reused after the reduction consumers finish. |
| Scalar pack and store | Pack the completed reduction, publish its packed exchange, then read it in the store layout and write. The exchange wait targets the current output. | Remaining FP32 values, their packed replacements and output addresses. The pack ends each upstream FP32 value's live range. |
| Warp-MMA setup and operand supply | Single-stage supply starts from the same beat and stages register payload in shared memory before the matrix reads. Reuse of each shared region follows its preceding matrix reads, including on loop wrap. Pipelined supply issues the prologue pairs in advance, then advances future copies while current-beat operands feed MMA. Its readiness wait targets the current pair issued in the prologue or in an earlier iteration. | Addresses and mask state, operand staging handles or current register payload, and the running FP32 register chain. |
| Warp-MMA issue and drain | Current-beat matrix reads feed warp MMA. In the single-stage route, interleaved fragment reads feed later MMA instructions of the same beat. In the pipelined route, future copy issue can run while current operands are being consumed. Close any outstanding copy group before shared reuse by the output exchange. | Current operand fragments plus the running FP32 chain and address state. End the operand-fragment lifetimes before packing. |
| CTA tensor-core setup and prologue | Seed the operand ring before the first readiness wait. For the full-row route the A and B pointer copies have separate groups. The weight-first route supplies B then A under one stage readiness phase. The first wait targets the first pair from that prologue. | CTA addresses, descriptors, barrier and phase state, shared operands and one TMEM tile. |
| CTA tensor-core issue and refill | In steady state, wait for beat `k` from the earlier supply iteration, issue its async MMA, then wait for the completion of beat `k−1` carried from the preceding issue before refilling the available ring stage. The previous-completion wait leaves the current MMA eligible to overlap address preparation and the future copies. The final wait targets the last MMA of this CTA's output tile. The pointer route also drains its outstanding copy groups before recycling operand storage. | Stage indices, copy/descriptor and phase state and the running FP32 tile in TMEM. No other output tile is live in TMEM for these paths. |
| Warp-MMA and CTA tensor-core pack and exchange | After the final reduction beat, use the completed register sum or read the completed TMEM tile, pack FP16, publish the packed exchange and then read it in the global-store layout. The output exchange wait targets the current packed data. | Only current output fragments, their packed replacements and output addresses. Packing ends the corresponding FP32 values' lifetimes. A packed register value ends its lifetime when the exchange consumes it, subject to the reloaded store fragment's own lifetime. |
| Persistent supply and startup | Start with free stages. The first MMA needs the first ready pair. The producer can fill remaining free stages while earlier beats run. A refill waits for the last consumer of the same ring slot from the prior lap, then issues A and B under one phase. Keep the ring phase continuous across output tiles. | Descriptors, tile coordinates, ring and phase state. Operand payload lives in shared memory. |
| Persistent MMA issue and tile handoff | For output tile `t`, wait for its alternating accumulator slot to be free, from the epilogue of tile `t−2` on reuse. Each readiness wait targets the same beat issued ahead by the producer. Commit the ring-slot release behind the beat's MMA instructions, and tile completion behind its final beat. Later supplies and the epilogue of tile `t−1` can proceed during tile `t` MMA. | Shared descriptors, barrier and address state and both owned TMEM slots. Keep operand stage reuse behind the last consumer. |
| Persistent epilogue tile wait and first slice | Wait for the MMA role's completion of tile `t` in its current tile iteration. The alternate slot permits tile `t+1` to issue. Read the first slice of tile `t` and complete that read before packing. Before overwriting shared output, wait for the store of the final slice of tile `t−1`, if any. | Before completion, output coordinates and phase state. After completion, one FP32 readback slice, its packed replacements and store addresses. |
| Persistent later slices, release and drain | Read and pack the current slice while the previous slice's bulk store can still read shared memory. The read wait targets the current TMEM slice and the reuse wait targets the preceding bulk store. Publish the packed slice before the next bulk store. After the final readback and store issue, release the slot for tile `t+2`; at exit drain the final store's shared read. | One current readback in registers and one previous packed slice in shared memory until safe reuse. Packing ends each FP32 value's lifetime. Shared writeback ends the packed register lifetime; release and drain retain only phase and store state. |

**Conformance probe** [VERIFY: correctness]

- On the gate tree, match source SHA, real card workload, launch geometry and compiled specialization. Transcribe the producer and consumer atoms, first-use and reuse targets and per-segment live words from the matched binaries. Check the persistent first tile, a ring wrap, accumulator-slot reuse and final drain. Check that the full-row async readiness wait reaches the previously issued group and that a current MMA separates it from the previous-completion wait. A serialized issue/wait pair, an extra live fragment, a buffer without a consumer or a budget overage fails the topology contract.
- When register pressure exceeds a segment budget, first shorten packed-output lifetimes and recompute cheap address temporaries, then remove duplicate copies of fragments or descriptors. Report any remaining overage or spill with its segment and wait target. [ESTIMATE] A different consumption path or a change to the paired schedule and live-set budget is a candidate for a separately priced reopen if the probe falsifies this contract.

### M0 Gate

- [ ] **Entry prerequisite** [VERIFY: correctness] — Hold a passing whole-machine smoke certificate on the gate tree. Run the frozen entry at every real card workload and synchronize each launch. Record the certificate before submitting the separate gate row.
- [ ] **Correctness** [VERIFY: correctness] — Require unscoped full-group card correctness and the enabled integrity checks on the smoke-certified tree. Submit `M0-gate` as a standalone row.
- [ ] **Architecture conformance** [VERIFY: correctness] — Require the D0.6 matched topology probe verdict, including the consumption ledger, both exchange faces, wait targets and paired live-set caps. Check the SM100 build and the total B200 allocation. Report disassembly in the probe evidence.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Use the locked, workload-scoped GB300 probes in Worked Example. Require `tensor_pct` at or above each applicable local floor and zero local load and store sectors for all matched cases. The activity floors catch loss of eligible overlap on the MMA routes, and local sectors catch spilling. A timing improvement cannot settle a mechanism miss.

| Ruling | Evidence and action |
| --- | --- |
| PASS | Record the passing line with its [MEASURED] job or official submission evidence. |
| DEFERRED | For an applicable performance line, require same-envelope reference reachability, measured lack of response within the phase and a named receiving gate with a falsification check. Keep correctness and topology completion at M0. |
| INFEASIBLE | Provide the metric-by-metric reachability comparison under the Rules before requesting the final ruling. |
| N/A | When the runner establishes structural inapplicability, remove that row. |

## 4. Known dead ends

No measured architecture dead end is recorded in this run. The prior official result in Worked Example is a coverage symptom for its identified export.

## 5. Global correctness / performance gate

- **Correctness** — Use all card workloads, card tolerances and card integrity checks. Scopes are for mechanism or failure diagnosis. Official grading requires a correct, non-disqualified result with finite positive device times for the complete group.
- **Performance** — Use the card's device-window geometric mean for the driver target in §0 and the complete official workload-level SOL for campaign ranking. GB300 probes qualify local mechanism and correctness. B200 timing and coverage remain subject to official evaluation.

## 6. Rules

- **Delivery and accounting** — Commit granularity is free within the DAG. Measure each delivery once and record its source. During the build phase record `NEUTRAL` with a local compile/probe self-check and settle deferred correctness at the closing gate. Submit the gate as its own row. Declare bundled decision IDs and shared budgets in the ledger. Revert clear regressions beyond noise, with declared companion delivery priced at its closing gate. Unbundle after the same whole-machine bundle fails twice. Smoke-test new launch-risk mechanisms individually.
- **Evidence** — Source numeric claims with [MEASURED] or [ESTIMATE]. Profile real workloads under the card lock, with measurements scoped to the reported tree and device. Record barriers as attribution evidence. Preserve the frozen card, profiler and timing integrity checks.
- **Anti-plagiarism** — Read the furnished card, admitted local prior with its license record, and applicable hardware KB. Public material may inform mechanisms in original prose. Keep protected reference source and online implementation bodies out of the submission, milestone and probes. Reject copied implementation bodies and harness changes under the existing guard.
- **INFEASIBLE** — Require a metric-by-metric reference comparison and a driver-supported reachability ruling before stopping. A metric met by the reference with the same resources is insufficient grounds.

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

### Frozen workloads and checkpoint

[MEASURED] The frozen card contains 43 FP16 workloads with N = 28672 and K = 4096.

| Card entries | M values in card order |
| --- | --- |
| wl0–wl15 | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136 |
| wl16–wl30 | 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16 |
| wl31–wl42 | 8, 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 |

- [MEASURED, jobs 1795810304 and 1795810921] D0.6 delivery `5b519a955a5ea35653f4eadd8f7c2b3e499b1b49`, source SHA-256 `0de19cd42c6a4fc66805bf17441f133f9887ebbb7d5481f53e3d7e95631ce8eb5`. The `wl24` memcheck reported zero errors and the full card judge passed all 43 workloads. The scoped memcheck precedes the delivery and covers the seed's same-shaped workload. Use the current-tree probe below for the delivered full-row specialization.
- [MEASURED, official submission 107479] `prior/B200_CAMPAIGN.json` reports 42/43 timed on parent source SHA-256 `c9ae17db39dfe13cb633d9eefd6ca18364883b4873afb1b38c1f427729dd36b7`, with `RUNTIME_ERROR` and no detail for `wl24` (M = 64, UUID `995bbfe6-34a2-423d-8539-daa8bfa84483`). The public leader is at SOL 1.0. The campaign has no verified full-coverage B200 score. This failure motivates the exact-row check. Its resolution on the delivery still requires official B200 evidence.
- [MEASURED, local job d06-current.WGtyqil4] `/tmp/rsi-d06-current.WGtyqil4/` holds `job-sm100.log`, `builds.json`, `ncu.csv`, and per-workload binaries and analysis. The capture ran through the existing card entry at locked 1500 MHz SM / 3996 MHz memory with `FK_TARGET_SMS=148`. Every listed workload synchronized on the delivered source, with three profiled GB300 calls per row. The matching SM100 specializations compiled with the same warp, dynamic shared and TMEM allocations. SM100 execution remains an official check.

### Dispatch and mechanism observations

[MEASURED, local job d06-current.WGtyqil4] The launch and allocation values below come from the matched builds and the activity range is from the named GB300 workloads. For grouped workload rows the first column gives the exact shape coverage for the listed measurements. All rows measured zero local load and store sectors. The [ESTIMATE] floor is 90% of the observed minimum rounded down to a tenth of a percentage point. This lets normal capture variation through and catches loss of tensor-pipe activity. The scalar route uses the zero-local-sector and conformance checks.

| Matched workloads | Path and tile M × N × K | Prologue pairs / operand stages | CTAs × compiled warps | Dynamic shared bytes / TMEM columns per CTA | `tensor_pct` observed [MEASURED] | Local floor [ESTIMATE] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wl34 | Scalar, 1 × 4 × 4096 | 0 / 0 | 7168 × 4 | 64 / 0 | 0 | — |
| wl30 | Single-stage warp MMA, 16 × 64 × 128 | 0 / 1 | 448 × 4 | 12288 / 0 | 11.76–11.86% | 10.5% |
| wl31 | Pipelined warp MMA, 16 × 64 × 128 | 3 / 3 physical slots | 448 × 2 | 61440 / 0 | 15.29–16.12% | 13.7% |
| wl24 | Full-row CTA tensor core, 64 × 64 × 64 | 3 / 4 | 448 × 4 | 65552 / 64 | 28.35–29.30% | 25.5% |
| wl28, wl29 | Weight-first, 32 × 64 × 128 | 2 / 3 | 448 × 4 | 73776 / 32 | 15.02–15.46% | 13.5% |
| wl25, wl26, wl36 | Weight-first, 64 × 64 × 64 | 3 / 4 | 448 × 4 | 65584 / 64 | 27.83–28.92% | 25.0% |
| wl0 | Persistent, 128 × 128 × 64 | 1 required / 6 | 148 × 8 | 213124 / 256 | 39.67–40.12% | 35.7% |
| wl16, wl38 | Persistent, 128 × 256 × 64 | 1 required / 4 | 112 × 8 | 213092 / 512 | 26.16–27.15% | 23.5% |
| wl37 | Persistent, 128 × 256 × 64 | 1 required / 4 | 148 × 8 | 213092 / 512 | 68.22–69.40% | 61.3% |
| wl39 | Persistent, 128 × 256 × 64 | 1 required / 4 | 148 × 8 | 204900 / 512 | 79.20–79.75% | 71.2% |
| wl40 | Persistent, 128 × 256 × 64 | 1 required / 4 | 148 × 8 | 204900 / 512 | 85.51–85.89% | 76.9% |

- [MEASURED] `wl24` SM103 cubin SHA-256 `65d98d1b1448` (prefix). Its full-row startup issues three A/B pairs, then a readiness wait with `DEPBAR.LE SB0, 0x4` precedes the first four `UTCHMMA` atoms. In steady state the completion wait is behind the current MMA issue and targets the preceding beat, as confirmed by the loop-carried barrier in the compiled IR. The copy drain before TMEM readback uses `DEPBAR.LE SB0, 0x0`. The packed exchange's `LDSM` reads output fragments after the `STS.128` writes. Local combined shared data wavefronts were 75,708–77,676 per launch.
- [MEASURED] Persistent cubin SHA-256 prefixes for `wl0`, `wl37`, `wl39`, `wl40` are `45a5329a8c2c`, `6f14237d65fe`, `312ee8a7c38c`, `f8b67c3b227e`. There are four `UTCHMMA` atoms per K beat, two alternating FP32 accumulator slots, and one shared FP16 output stage. Its width is 64 columns for `wl0`, `wl16`, `wl37`, `wl38` and 32 for `wl39` and `wl40`. The `wl16`, `wl37` and `wl38` cubins are byte-identical, with distinct launch grids as shown.

### Paired register live-set budgets

[MEASURED, local job d06-current.WGtyqil4] Each direct entry is the peak occupied 32-bit vector words per lane / uniform words per warp within the corresponding disassembly segment. The full vector count also gives a conservative non-accumulator cap, including a transient conversion payload where present. These are segment observations independent of the compiler's allocated register count.

| Segment | wl34 scalar | wl30 warp | wl31 warp | wl24 CTA tensor | wl28, wl29 weight-first | wl25, wl26, wl36 weight-first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Setup | 28 / 6 | 21 / 7 | 15 / 11 | 23 / 32 | 16 / 32 | 20 / 32 |
| Operand supply or scalar multiply | 44 / 6 | 58 / 6 | 64 / 11 | 30 / 13 | 4 / 28 | 4 / 32 |
| Consumer issue, reuse and reduction drain | 14 / 5 | 56 / 5 | 65 / 10 | 36 / 37 | 11 / 43 | 10 / 39 |
| FP32 readback or register pack | 7 / 5 | 11 / 4 | 25 / 4 | 37 / 5 | 27 / 8 | 37 / 5 |
| Packed exchange and global store | 5 / 5 | 14 / 4 | 17 / 4 | 21 / 3 | 25 / 7 | 28 / 4 |

[MEASURED] Persistent entries are non-accumulator vector words / total vector words including transient FP32 readback / uniform words. The persistent segments were read from the current instruction bytes. Per-PC counts agreed on the listed execution segments under two disassembler-only ELF register header values. All launches used the original binaries. The TMEM word budget is charged in the allocation table.

| Segment | wl0 | wl16, wl37, wl38 | wl39 | wl40 |
| --- | ---: | ---: | ---: | ---: |
| Supply and startup | 5 / 5 / 23 | 5 / 5 / 23 | 5 / 5 / 23 | 5 / 5 / 23 |
| MMA issue and tile handoff | 4 / 4 / 39 | 4 / 4 / 40 | 4 / 4 / 40 | 4 / 4 / 40 |
| Epilogue tile wait | 21 / 21 / 10 | 20 / 20 / 10 | 20 / 20 / 10 | 20 / 20 / 10 |
| First slice | 35 / 87 / 8 | 35 / 87 / 8 | 28 / 48 / 10 | 28 / 48 / 10 |
| Later slices | 41 / 79 / 13 | 37 / 78 / 16 | 26 / 43 / 16 | 26 / 43 / 16 |
| Release and drain | 14 / 14 / 12 | 14 / 14 / 12 | 10 / 10 / 12 | 10 / 10 / 12 |

### B200 allocation bounds

- [ESTIMATE, supplied hardware bounds] Shared memory is limited to 48 KiB default or 227 KiB opt-in per CTA, and 228 KiB per SM. Count static, dynamic, driver reservation and rounding. The B200 register and occupancy ceilings are 65,536 registers and 64 warps, 2,048 threads and 32 CTAs per SM, with at most 255 registers per thread and 1,024 threads per CTA. Apply the strictest resulting residency limit. TMEM is limited to 512 columns per SM, including all active allocations and rounding. HBM budget is 180,000,000,000 bytes including the inputs, outputs, harness, PyTorch and native allocations and runtime headroom.
- [MEASURED] The current SM100 cubins fit the per-CTA allocation, with the same dynamic requests as SM103 and zero compiled local-memory bytes. The largest persistent dynamic allocation is 213,124 bytes. GB300 NCU also reports zero static bytes, a 1,024-byte driver reservation and a 214,272-byte rounded allocation for that case. [ESTIMATE] Shared memory already limits the persistent configurations to one resident CTA per B200 SM, and the measured TMEM allocation fits that residency. Even at a full 512 columns of TMEM, the CTA may carry both slots. Verify the B200 opt-in and aggregate limits for any future compiled configuration.
- [MEASURED] The delivery clamps the persistent grid to the smaller of the real SM count and the configured `FK_TARGET_SMS` cap, further bounded by available output tiles. The matched local launches used 148 or 112 CTAs as shown. Keep the queried SM count as the default when the override is absent.
