# 013_gqa_paged_decode_h32_kv8_d128_ps1 milestone

## 0. Problem statement and target

- Decode grouped-query attention over the indexed, page-size-one KV cache and write `output` and `lse` through the card's destination-passing entry point. The frozen workload shapes are in `eval/leaderboard/problem.json` and summarized in the Worked Example.
- The definition's eager reference judges both outputs. SOL-ExecBench's board baseline is the timing reference. Use the unchanged `gpu_entry.sh`, `eval/bench.py`, and `eval/leaderboard.py`. Use `eval/ncu_run.py` or CUDA launch activity in a scoped probe for launch evidence.
- [MEASURED] `arch_baseline.json` records a B200 full-group device geometric mean of 0.11801623728505178 ms, with `cupti_kernel_span` as the timer basis. The run configuration's target is 0.9515% of that baseline [ESTIMATE, target divided by baseline]. The baseline has no architecture NCU or per-kernel readings. `loop.toml` disables the automated NCU and SASS census paths for this run.
- [MEASURED, official B200 campaign] The public leader is 0.979799 SOL. Submission 107414 is the starting source and has partial SOL 0.794557. The campaign has no confirmed full-coverage score. Submission 107507 is pending in the supplied campaign snapshot.

target_ms: 0.0011229168
target_window: device

The target above is the configured full-group device-time target [ESTIMATE, run configuration]. M0 accepts architecture, correctness, and timing coverage. The driver uses the device target for the run, and the official full-group SOL is the campaign comparison.

### Hardware envelope

- [ESTIMATE, target specifications] Grade on NVIDIA B200, CC 10.0 / SM100(a), 148 SMs, 8 TB/s HBM and 2,500 dense BF16 TFLOP/s. Develop on GB300, CC 10.3 / SM103(a) [MEASURED, job 1795811220]. For SM-derived persistent grids, split limits and per-SM workspaces, clamp `FK_TARGET_SMS` to the queried SM count and use the queried count when the override is absent. Compile for the local architecture and cross-check the exported source for SM100.
- [ESTIMATE, B200 hardware policy] Per CTA, cap default shared memory at 48 KiB, with 227 KiB available via opt-in, and cap threads at 1,024. Per SM, cap aggregate shared memory at 228 KiB, registers at 65,536 32-bit values, resident threads at 2,048, warps at 64, CTAs at 32, and TMEM at 512 columns (256 KiB). Cap registers per thread at 255. Apply allocation granularity and the tightest concurrent residency limit. The portable cluster cap is 8 CTAs, with explicit target support and opt-in required above it, up to 16.
- [ESTIMATE, campaign budget] Cap total device allocation at 180,000,000,000 bytes, including caches, outputs, partials, allocator, reference and harness allocations, and native workspace. Leave runtime headroom. Apply these bounds to local candidates and tuning ranges as well as official submissions.

## 1. Problem contract (Math Spec)

| Interface | Shape and dtype |
| --- | --- |
| `q` | `[batch, query_heads, head_dim]`, BF16 |
| `k_cache`, `v_cache` | `[pages, page_size, kv_heads, head_dim]`, BF16 |
| `kv_indptr`, `kv_indices` | `[batch + 1]` row offsets and `[num_kv_indices]` page IDs, int32 |
| `sm_scale` | FP32 scalar |
| `output`, `lse` | `[batch, query_heads, head_dim]` BF16 and `[batch, query_heads]` FP32, preallocated by the caller |

- For row \(b\), use the page IDs in its half-open `kv_indptr` interval in the supplied order. For query head \(h\), use KV head \(\lfloor h/(H_q/H_{kv})\rfloor\). Each score \(s_i\) is `sm_scale` times the inner product of the query and the indexed key. The output is \(\sum_i \operatorname{softmax}(s)_i V_i\) and LSE is \(\log_2\sum_i e^{s_i}\). An empty row yields zero output and negative-infinity LSE.
- For partitioned execution, the partial vector is the softmax-weighted mean over the partition and the partial LSE is its base-two log mass. The merged vector is the weighted mean of the partial vectors with weights proportional to the partition masses. The merged LSE is the base-two log of the total mass. A partition of zero mass contributes zero.

## 2. Decision DAG + phase order

| Phase | Goal | Decision order | Closing gate |
| --- | --- | --- | --- |
| M0 | Establish a runnable seed topology and restore full official coverage. | Establish the ABI and producer–consumer continuity, establish dispatch and CTA contracts, localize and resolve the workload failures in that topology, then complete the measured score-to-value contract in D0.5 before closing M0. | `M0-gate` |

Architecture evidence comes from the supplied initial `kernel.py` and its identical `prior/submission.py`, verified against the submission 107414 SHA in `prior/B200_CAMPAIGN.json`. Launch expectations below are source-derived [ESTIMATE] values. The Worked Example records the measured B300 preflight separately.

## 3. Decision details

### D0.1 Output contract and partition handoff

- Action: Preserve the destination-passing signature and connect partitioned producers to the appropriate merge through the existing FP32 normalized-vector and base-two-LSE ABI. [VERIFY: correctness]
- Purpose: Establish continuity of both outputs across the producer–consumer boundary and preserve the reference's precision and empty-row semantics.
- Trigger condition: Every call writes both outputs. Apply the partial handoff when dispatch selects partitioned decode.
- Cost: Direct paths write the final outputs. Partitioned paths allocate live partials through merge and incur a write, read and extra launch.
- Depends on: The frozen card interface.

| Producer | Intermediate, layout and precision | Allocation and initialization | Consumer and ordering |
| --- | --- | --- | --- |
| Split decode | Normalized vector and base-two LSE, both FP32. Head-major, then split, with a contiguous vector dimension. | Host allocates scratch. Producer initializes every addressable head/split slot, including zero vector and negative-infinity LSE for an empty split. | Split merge reads completed partials on the same CUDA stream and writes both outputs. Plain stores and loads. |
| Packed decode | Same values and precision, with packed slot first, then query head and contiguous vector dimension. | Host allocates scratch. Producer initializes every slot visible to its row's merge, including empty slots. | Packed merge uses the same row-slot mapping and follows the producer on its CUDA stream. Plain stores and loads. |

### D0.2 Seed dispatch and launch shape

- Action: Preserve seed dispatch using batch and total index count, with an empty-safe tiny reduction, grouped direct decode, split decode plus merge, and packed decode plus merge. [VERIFY: ncu-direct]
- Purpose: Give each workload a predictable producer, launch geometry and output writer, including both merge paths.
- Trigger condition: Evaluate the ordered predicates in the Worked Example. Resolve the producer and merge grids from the selected regime. The split grid includes inactive slots. For packed splits, each row owns a disjoint interval of slots, and the union of the row's slot coverage equals its KV interval.
- Cost: Tiny decode gives each query head its own CTA. Grouped decode shares KV data across the logical query heads of a CTA. Partitioned paths add CTA parallelism, scratch traffic and a merge launch.
- Depends on: ⇐ D0.1

### D0.3 CTA ownership and compiled resources

- Action: Keep queries and softmax state local to each decoding CTA, stream the indexed KV tile for that CTA, and enforce the B200 envelope on the compiled producer and merge specializations. [VERIFY: ncu-direct]
- Purpose: Preserve the seed's work ownership and dispatch geometry while checking that all specializations fit the grade device.
- Trigger condition: Compile each seed regime at its real launch shape and inspect available resource metadata before smoke. For packed decode, include row-slot ownership and the row boundary in the gather check.
- Cost: A decode tile keeps query data and FP32 row statistics and numerator live across tiles. Page IDs feed the K/V loads, and the tile score fragment is consumed by the softmax transform before probability-times-value. Compiled operand staging, conversions, workspace and any allocated padding count toward the hardware budget. Starting tile, warp and stage values are in the Worked Example.
- Depends on: ⇐ D0.1 ⇐ D0.2

- [SYNC: none] CTA-local Triton work has no explicit producer warp role. The partition-to-merge handoff uses stream order.
- [GATHER: serial] The seed issues page lookups for a tile and uses the resulting addresses for its K/V loads in that tile. Packed decode also resolves the row from packed slot ownership before reading row bounds. Multiple lanes service each tile's indexed loads and independent CTAs can cover some latency. Source inspection establishes this dependence [ESTIMATE]. The per-iteration SASS census is unavailable.
- [PHASE: none] The seed specifies one CTA-local consumer schedule per tile and leaves internal warp mapping to Triton.

| MMA intermediate → consumer | Logical orientation and lifetime | Source ruling and falsifier |
| --- | --- | --- |
| Decode score-derived probability → value MMA, for grouped and packed decode | Logical query-row × token ordering on the score side and the value MMA's A operand. The FP32 weights feed the row denominator and are converted to BF16 for the value MMA. | [INFERRED] Physical accumulator and operand layout and access atoms are compiler-owned. The supplied evidence cannot establish a fragment bijection or an explicit exchange buffer. Inspect compiled metadata and lowering for each specialization and record any realized exchange's ownership, lifetime, write/read atoms and resource cost. A materialized exchange falsifies a register-only mapping. Overlapping fragments at the conversion falsify an estimate that assumes the FP32 weights are already dead. |

The explicit intermediate inventory is the global partial handoff in D0.1. Account for compiler-generated shared buffers and their lifetimes in the probe metadata. The seed specifies dependent score, softmax and value segments on each tile. Cross-tile instruction order and the compiled live-set cap beyond the hardware envelope remain unmeasured. The initial Triton stage counts are starting values.

### D0.4 Localize incomplete official workloads

- Action: Reproduce the official failures on the unchanged inputs, starting with the recurring workload in the Worked Example, and repair the first stage that fails.
- Purpose: Resolve missing coverage before B200 speed selection and distinguish compile, producer launch, merge launch, result, and timer failures. [VERIFY: correctness]
- Trigger condition: A workload returns a runtime error, fails either output check, or has no valid device reading. Pin the exact source SHA and preserve the dispatcher and workload contract while isolating the fault.
- Cost: Compile and synchronize after each launch in a diagnostic probe, logging the workload, selected regime, launch geometry and stage. Use `FK_LB_WORKLOAD_SCOPE` for scoped diagnosis. Run the timed card over the full group with its original asynchronous stream behavior and timing protocol.
- Depends on: ⇐ D0.1 ⇐ D0.2 ⇐ D0.3

### D0.5 Certify the score-to-value MMA topology

- Action: Complete D0.3 on the delivery tree with a GPU probe that certifies each value MMA's probability operand path and pairs the tile issue and wait schedule with its live-register budget. [VERIFY: correctness]
- Purpose: Freeze the score-to-value handoff and its resource cost before M1 can tune stages or wait depth.
- Trigger condition: Before submitting `M0-gate`, launch every distinct grouped, split and packed score-to-value lowering at its launch shape. Cover the batched-direct specialization with the existing probe-only checkpoint. Key the evidence by source SHA, target and specialization.
- Cost: The CTA owns the probability exchange from the packed write through the final operand reload. Charge that storage and its rendezvous to the compiled shared-memory budget, crediting any alias only after the preceding buffer's final read. Charge any register handoff through the dependent MMA's last use. Record SM100 resource metadata against §0.
- Depends on: ⇐ D0.3 ⇐ D0.4

| Value MMA consumer | Actual score accumulator → required A operand | Path and falsifier |
| --- | --- | --- |
| Grouped direct, split and batched-direct decode value MMA | Score accumulator M owns query rows and N owns tokens. Value MMA A owns the same rows and uses tokens as K. | [SOURCE: smem] The probed lowering materializes the BF16 fragment through a CTA-local matrix store, CTA rendezvous and matrix reload into the value A registers. Check both access families on that specific buffer and trace the reload to the consumer. A direct lane-local def-use chain or a different exchange family falsifies the recorded path. |
| Packed decode value MMA | Score accumulator M owns query rows and N owns tokens. Value MMA A owns the same rows and uses tokens as K. | [SOURCE: smem] The same store, rendezvous and reload relation holds on the probed packed specializations. Trace the probability allocation separately from K/V staging and row-reduction scratch, even when they reuse an address. Apply the same falsifier. |

- The Worked Example supplies the seed readings. Confirm orientation and ownership by tracing both MMA layouts in the launched binary's lowering. A target-specific register path is an [ESTIMATE] candidate until a probe proves a lane-local fragment bijection through conversion and an unbroken register live range to the last dependent MMA. Shared-memory traffic on that def-use path falsifies the candidate. Send any topology discrepancy to meta with the probe evidence for pricing.

| Segment | Issue and wait relation to record | Live fragments to account for in the same interval |
| --- | --- | --- |
| Score | Score MMA reads the current tile. A pipelined path waits for that tile's K/V copies issued in the prologue for the first tile or in the preceding iteration thereafter. A non-pipelined path stages the current operands in that tile's body. | Q and K operands, score accumulator, running numerator and row state, masks and addresses, plus any V operands already loaded. |
| Softmax | The score result orders the first dependent softmax instruction. The probed score MMA uses synchronous register dependencies. Pair the reduction and rescaling with the score tile they consume. | FP32 score or weight fragment, reduction and rescale temporaries, live row state and running numerator, plus supply fragments still live. |
| Conversion and exchange | Trace the BF16 fragment through conversion, shared write, rendezvous and reload for the same tile. The denominator's last FP32 weight use and the conversion must end the FP32 weight live range before value MMA consumes that fragment. | FP32 weights through their last uses, packed BF16 weights through the exchange and operand reload, row state, scaled numerator, and any V or addressing temporaries live during the exchange. |
| Value | The value MMA consumes the same tile's reloaded A fragment as its V operands become ready. Its synchronous register dependencies order the next use of the updated numerator. | Reloaded BF16 A and V operands, FP32 numerator and row state, plus any already-issued next-tile supply temporaries. |
| Next-tile supply and drain, when pipelined | Record the prologue depth, the issue of the next tile's K/V copies relative to current value MMA, the next iteration's consumer wait target, and the exit drain. Track staged page IDs separately by tile when the wait also covers a page-ID copy. | Carried numerator and row state together with remaining value operands, next-tile page, mask and address temporaries. Account for staged K/V and page IDs in shared memory. |

- For each segment, record the peak live non-accumulator 32-bit register words per thread, including overlap with adjacent segments. Subtract only FP32 accumulator registers proven live at the same program point. Otherwise use the disassembly's total live general-register count as a conservative bound. Record separate caps for distinct lowerings using the Worked Example method. End dead FP32 copies first if over budget, then shorten address and reduction-temporary live ranges. A remaining cap breach or spill falsifies the schedule budget and goes to meta.

### M0 Gate (`M0-gate`)

- [ ] **Entry prerequisite** [VERIFY: correctness] Obtain a whole-machine smoke certificate on the delivery tree. In the locked B300 runner, lower and complete every producer and merge specialization at its real workload shape, synchronize after each diagnostic stage, and retain the job's `PROBE PASS` with per-workload stage records. Cover all occupied regimes and exercise the seed's batched-direct branch at a compatible shape if the frozen group does not select it. Start with the recurring failure in the Worked Example. Smoke measures launchability. Test values at the closing gate.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] For each seed dispatch regime, capture one call's actual kernel sequence, `kernel_count`, `grid_size` and `block_size` via scoped NCU or CUDA launch activity. Require the direct and partitioned footprints in the Worked Example, with producer before merge on the same stream and no extra compute launch. The B200 timing reference supplies no launch signature. The source-derived footprints are the expected counts and geometry [ESTIMATE], with the one observed B300 representative in the Worked Example [MEASURED, job 1795811220].
- [ ] **Architecture conformance** [VERIFY: ncu-direct] Record target compilation and resource metadata for the exercised producer and merge specializations. Verify the §0 hardware bounds and the partial buffer size for each split regime. Reconcile all allocated CTA buffers with the probe's totals.
- [ ] **Score-to-value topology verification** [VERIFY: correctness] Require D0.5's locked-runner `PROBE PASS` on the delivery source. The probe independently checks each consumer's operand def-use, both access families for its identified exchange buffer, tile identity at each wait, and the paired live-fragment and non-accumulator cap records. Require zero compiled register spills and both output checks. Retain the launched lowering and disassembly as report evidence and the SM100 compilation as the target cross-check. Missing or contradictory evidence leaves this structural line open.
- [ ] **Indirect-feed verification** [VERIFY: correctness] In a diagnostic probe, use distinct K/V pages and different valid page-ID orderings or selections across ragged rows to verify page and row ownership. Check both outputs against the frozen mathematical reference, with changes that detect an incorrect gather or untouched output. Record `stall_long_sb` [VERIFY: ncu-direct] as advisory if collected. A reference-relative stall band is unavailable because `arch_baseline.json` has no NCU signature.
- [ ] **Continuity and official acceptance** [VERIFY: correctness] On the exact delivered source, pass the card for `output` and `lse` for every frozen workload. For each split or packed path, verify that both final tensors respond to a change in valid input data and that active, empty and boundary partitions merge correctly. Require an official B200 result for the matching source SHA with every workload passing both outputs and having a finite positive device time in the unchanged timing window. Use the entire group for the device geometric mean and official SOL. A pending evaluation leaves this line open. A partial result or a local pass leaves official acceptance open.

**Per-line gate ruling**

| State | Required record |
| --- | --- |
| PASS | One line with the mechanism or criterion and its [MEASURED, job or official submission] reading. |
| N/A | Remove only a line found structurally inapplicable at runtime, with the reason recorded. |
| DEFERRED | For an eligible metric, cite a measured reference in the same resource envelope, measured local non-response and its cause, and a named receiving gate whose lever gives a falsification test. Reissue all three conditions on any hand-down. This initial graph has no receiving gate. |
| INFEASIBLE | Give the metric-by-metric reference comparison and follow §6. At final closure, settle any deferred line as PASS or INFEASIBLE. |

## 4. Known dead ends

- The current run stopped before its first student delivery because this milestone file was missing. No evaluated decision or kernel mechanism has been ruled out in this lineage. `prior/B200_CAMPAIGN.json` provides official failure cases for D0.4, with empty runtime-error details.

## 5. Global correctness / performance gate

- Correctness is the unmodified per-output judge in `eval/leaderboard.py`, with the official per-workload tolerance. [ESTIMATE, configured judge contract] The default error bound is `0.01 + 0.01 × abs(ref)` with minimum matched ratio `0.99` per tensor. The manifest allows jointly negative-infinite entries. Preserve shape, dtype and output writes, including zero output and negative-infinity LSE on empty rows.
- Timing is the official one-call, cold-L2 device span under the card's locked clocks. Record the per-workload timings and the full-group geometric mean with the timer basis. Anchor any time ratio to the same-window B200 reference in §0. M0 requires timing coverage and a passing launch mechanism. B300 evidence supports launch, resource and correctness diagnosis. Only full-coverage official B200 evidence determines campaign speed and ranking.
- A missing producer or merge launch points to D0.2. A failed compile or excess resources points to D0.3. For stale values or repeated output diffs on partitioned paths, check D0.1's slot ownership, initialization and stream handoff. A scoped stage pass followed by a missing official timing goes to D0.4 with the matching source SHA and grader status.

## 6. Rules

- Deliver the M0 decisions in dependency order, with free commit granularity within the DAG. During build, a sub-step compiles and passes a local contract probe. Record build-only steps as NEUTRAL. Submit `M0-gate` as its own acceptance row. Freeze the signature and M0 resource topology once closed. Stage counts remain starting values.
- Mount new launch-sensitive mechanisms individually and smoke each one. If the same bundle fails whole-machine twice in a row, unbundle it and use a temporary conservative form as needed. Record `[PLACEHOLDER: decision → real form]` and `[RESTORED: decision]`. Restore all recorded placeholders before gate closure.
- During post-green delivery, measure each commit once and keep improvements within the measurement-noise policy. Join the IDs of a multi-decision commit with `+`, record shared resources and knobs, and rule the bundle on its one reading. If the bundle fails, log the composite ID and unbundle before retrying or change its precondition.
- Label measurements with [MEASURED] and job or submission provenance. Label modeled readings with [ESTIMATE] and their derivation. Screen future campaign trials against `prior/B200_CAMPAIGN.json` and its pending and recent variant lists. Retain the starting source and any stronger confirmed full-coverage B200 artifact.
- Read `kernel.py`, `prior/`, the frozen card and harness, and the applicable `hw_kb/` entries. Public material is for understanding mechanisms. Copy source only from a permitted, license-verified prior, and keep public source code out of the milestone, KB and probes. Reading hidden optimized oracle sources or private submission implementations is forbidden. Reject copied kernel bodies, ineligible source reuse, or altered judge and timing logic.
- For INFEASIBLE, compare the missed metric to the measured reference within the applicable envelope before asking meta to stop. The diagnosis must show BLOCKED reachability and a floor above the target multiplied by the policy factor [ESTIMATE, policy threshold]. The driver decides whether to stop.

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

**Frozen shapes** [ESTIMATE, source transcription from `eval/leaderboard/problem.json`]. The card fixes 32 query heads, 8 KV heads, head dimension 128 and page size 1, with four query heads per KV head. Here `B` is batch size, `C` is the total number of KV indices and `P` is the page count. The manifest is authoritative for the exact per-workload tuples and tensor inputs.

| Workloads | B | C range | P range | Indptr length |
| --- | ---: | ---: | ---: | ---: |
| wl0–wl15 | 1 | 2–547 | 11–9341 | 2 |
| wl16–wl31 | 16 | 1034–20911 | 1069–81390 | 17 |
| wl32–wl47 | 64 | 50902–58966 | 60071–68237 | 65 |

**Expected dispatch and footprint** [ESTIMATE, derived from the versioned seed dispatcher and manifest]. Let `S = floor(C / chunk) + B` denote packed slots. Grids below are CUDA axis order. A warp has 32 threads. The grouped and packed decode seed uses a padded 16-row logical MMA tile and a 128-wide head dimension. Compiler-specific instruction shapes are measured separately. The seed launches `_small` for tiny direct, `_decode` for grouped direct, `_decode → _merge` for split, and `_chunked → _chunked_merge` for packed decode.

| Ordered seed route | Producer grid and block | Producer parameters | Merge grid and block |
| --- | --- | --- | --- |
| Tiny direct, `B = 1, C ≤ 4` | `(32,1,1)`, 32 threads | One head per CTA, token tile the next power of two of `C`, with minimum 1 | None |
| Grouped direct, `B = 1, 4 < C ≤ 128` | `(16,1,1)`, 128 threads | Two heads per CTA, token tile the next power of two of `C` with minimum 16, starting stages 1 | None |
| Split decode, `B = 1, 128 < C ≤ 512` | `(16,8,1)`, 128 threads | Two heads per CTA, tile 64, eight split slots, minimum chunk 64, starting stages 2 | `(16,1,1)`, 64 threads |
| Split decode, `B = 1, C > 512` | `(8,12,1)`, 128 threads | Four heads per CTA, tile 64, twelve split slots, minimum chunk 32, starting stages 2 | `(16,1,1)`, 64 threads |
| Packed decode, `1 < B < 32, 32B < C ≤ 281B` | `(1,S,8)`, 128 threads | Chunk 64, tile 64, starting stages 1 | `(8,B,1)`, 64 threads |
| Packed decode, `1 < B < 32, 281B < C ≤ 1024B` | `(1,S,8)`, 64 threads | Chunk 128, tile 32, starting stages 2 | `(8,B,1)`, 64 threads |
| Packed decode, `B ≥ 32` or `1 < B < 32, C > 1024B` | `(1,S,8)`, 128 threads | Chunk 256, tile 64, starting stages 2 | `(8,B,1)`, 64 threads |
| Remaining batched direct, `1 < B < 32, C ≤ 32B` | `(B,8,1)`, 128 threads | Four heads per CTA, tile 128, starting stages 3 | None |

- [ESTIMATE, seed ABI and manifest] In the split branches there are `B × 32 × split_slots` FP32 vector-plus-LSE records, with 516 bytes per record. The packed branches use `S × 32` such records. The largest packed workspace in the frozen group is 4,854,528 bytes at `wl46` (`S = 294`). These amounts cover partial tensors and their LSE storage.
- [ESTIMATE, seed dispatcher and manifest] `wl3` exercises tiny direct. `wl5` and `wl8` exercise the medium single-row split, and `wl6` the large one. `wl20` exercises packed chunk 128, `wl24` and `wl32–wl47` packed chunk 256, and the other multi-row workloads packed chunk 64. The batched-direct route is unoccupied in this group. Use probe-only data for that branch and keep official workload coverage fixed.
- [MEASURED, B300 job 1795811220] The preflight's representative `wl0` completed `_decode` with grid `(16,1,1)`, 128 threads and 40,960 bytes of dynamic shared memory. Its first profiled call reported `stall_long_sb = 3.98` in the profiler's per-issue units. This observation covers one grouped-direct specialization.

**Score-to-value topology** [MEASURED, locked B300 runner probe `rsi-mma-topology.Ilwk2L`, seed SHA-256 `dc22cba2da06aeba7ccdf3ff6346257c6ac0e4a274f3020a4d01504f87722f2d`, Triton 3.6.0 / SM103]. Both outputs passed and compiled register spills were zero for each MMA specialization represented below. The launched binaries use synchronous HMMA with FP32 accumulators. The BF16 probability exchange uses the matrix families shown below, with a CTA rendezvous between the last write and first reload. Read the families from the probability buffer's def-use chain.

| Representative | Probability write → read | Score / softmax / exchange / value / next supply live GPR peaks |
| --- | --- | --- |
| `wl0` | `STSM.16.M88.4` → `LDSM.16.M88.4` | 152 / 93 / 112 / 112 / N/A |
| `wl1` | `STSM.16.M88.4` → `LDSM.16.M88.4` | 104 / 70 / 92 / 92 / N/A |
| `wl11` | `STSM.16.M88.2` → `LDSM.16.M88.4` | 69 / 56 / 56 / 59 / N/A |
| `wl5` | `STSM.16.M88.4` → `LDSM.16.M88.4` | 66 / 62 / 70 / 74 / 74 |
| `wl6` | `STSM.16.M88.4` → `LDSM.16.M88.4` | 68 / 63 / 68 / 74 / 74 |
| `wl16` | `STSM.16.M88.4` → `LDSM.16.M88.4` | 64 / 30 / 67 / 67 / N/A |
| `wl20` | `STSM.16.M88.4` → `LDSM.16.M88.4` | 95 / 85 / 87 / 101 / 101 |
| `wl24` | `STSM.16.M88.4` → `LDSM.16.M88.4` | 68 / 63 / 72 / 76 / 76 |
| `wl32` | `STSM.16.M88.4` → `LDSM.16.M88.4` | 68 / 62 / 72 / 77 / 77 |
| Batched direct, probe-only (`B = 2, C = 20`) | `STSM.16.M88.4` → `LDSM.16.M88.4` | 123 / 99 / 131 / 133 / 133 |

- [MEASURED, same probe] `wl5`, `wl6`, `wl20`, `wl24` and `wl32` pre-warm one tile's K/V copies. The loop wait consumes the preceding iteration's copies after the first tile. The emitted order places the first next-tile copy within the current value MMA issue region for `wl5`, `wl24` and `wl32`, and after its last issue for `wl6` and `wl20`. The exit drains the copy groups. The grouped-direct rows and `wl16` have no cross-tile copy wait.
- [MEASURED, same probe, batched-direct static lowering] The prologue waits for the first tile's page IDs before issuing its K/V, then stages the second tile's page IDs. The loop wait covers current-tile K/V and next-tile page IDs. The loop issues next-tile K/V within the current value MMA issue region and stages page IDs for the tile after that. The exit drains the copy groups. The probe-only shape exercises the first tile.
- [MEASURED, offline SM100 compile of the same seed and probe configurations] All table rows retain the synchronous MMA and shared-memory probability path in target lowering. Compiled register and dynamic shared-memory allocations match the corresponding B300 rows. This cross-check covers compilation. The official B200 runtime ruling remains at `M0-gate`.
- [ESTIMATE, conservative per-segment caps derived from the measured peaks] For the same SM103 start configurations, use the table's live GPR peaks as ceilings on non-accumulator words. Each reported window includes both endpoints: first score MMA or its earlier consumer copy wait through last score MMA, last score MMA through first probability store, first probability pack through last probability reload, first through last value MMA, and first value MMA through the copy drain where present. Windows overlap where the compiler interleaves operations. The probability region occupies logical query rows times token tile times BF16 bytes, with any padding and reuse reconciled against the compiled allocation. For an unmeasured specialization, collect the same evidence on the delivery probe before setting its cap.

**Official failure queue** [MEASURED, `prior/B200_CAMPAIGN.json`, joined by UUID to the frozen manifest]. Every listed error has empty grader detail. Start with `wl1` and mark the stage unresolved until the probe identifies it.

| Source / submission | Timed | Workloads to reproduce |
| --- | ---: | --- |
| Current seed / 107414 | 43 / 48 | `wl1` then `wl9` (grouped direct), `wl27` and `wl28` (packed chunk 64), `wl42` (packed chunk 256) |
| Latest completed / 107454 | 42 / 48 | `wl1` and `wl0` (grouped direct), `wl17` and `wl21` (packed chunk 64), `wl38` and `wl44` (packed chunk 256) |

- [ESTIMATE, seed and manifest] `wl1` has `B = 1, C = 46, P = 63`, a 64-token producer tile, grid `(16,1,1)`, 128 threads and one launch. Compile first, then synchronize its producer, check `output` and `lse`, and capture the official timing status. Apply the same stage sequence to `wl9` (`C = 57`). In seed failures `wl27`, `wl28`, and `wl42`, the packed producers have `S = 83, 63, 284`, respectively. Check partial initialization and merge separately before the end-to-end run.
- [ESTIMATE, frozen manifest] Official M0 requires valid timings and both output checks on all 48 of 48 workloads, `wl0–wl47`, for the delivery SHA.
