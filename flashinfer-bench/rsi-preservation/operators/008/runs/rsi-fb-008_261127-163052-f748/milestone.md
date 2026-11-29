# Fixed-width FP16 GEMM milestone

## 0. Problem statement and target

Compute the card's destination-passing matrix product across the full workload group in the Worked Example. The reference for correctness is the definition's eager matrix product. Run the card with `gpu_entry.sh all` for correctness and device-window timing. Use `gpu_entry.sh ncu` for scoped kernel profiling.

The official target is B200 (SM100), with GB300 (SM103) for local verification. The B200 resource and scheduling limits come from `prior/HARDWARE.md`. The board's group geometric means for `T_b` and `T_SOL` are in the Worked Example. Use the board's device timing and full workload coverage for official evaluation.

target_ms: 0.0197063862
target_window: device

## 1. Problem contract (Math Spec)

- Inputs are FP16 `A[M,K]` and `B[N,K]`. The caller owns the FP16 destination `C[M,N]`. For each logical row and column, compute `C[m,n] = sum_k A[m,k] * B[n,k]` and store to the designated output. The dimensions are listed in the Worked Example.
- Preserve the destination-passing `run(A, B, C)` entry, logical indexing for supported strides, and the empty-row no-op. Use the frozen card's correctness, integrity and timing settings.

## 2. Decision DAG + phase order

| Phase | Order | Closing gate |
|---|---|---|
| M0 | D0.1 (recorded KEEP) → D0.2 (resource-topology verification) → whole-machine smoke prerequisite | M0-gate |
| M1 | After M0-gate, D1.1 (official export qualification followed by descriptor stage-depth A/B) | M1-gate |

Use the shipped seed as the workload-matched architecture reference for topology. The board's timing baselines serve the official performance comparison. The M0 closing gate uses the delivered tree at its starting settings. After closing, the signature and resource topology are frozen. Stage depth, swizzle and wait depth are lever starting settings and require a separate planned decision for any later tuning.

## 3. Decision details

### D0.1 Deliver the shape-dispatched Triton entry

- **Action** — Qualify the recorded destination-passing Triton GEMM with descriptor, vector, and stride-aware routes.
- **Purpose** — Give the full card and supported layouts a complete output path.
- **Trigger condition** — Select the descriptor route for eligible contiguous and aligned matrix inputs, the vector route for the eligible single-row input, and the stride-aware route for other supported layouts.
- **Cost** — The descriptor route stages operands and accumulates in FP32. Split K adds a finalizer and a split-major FP32 global handover over logical output rows. Unsplit and finalized outputs are stored as FP16.
- **Depends on** — Root.

[VERIFY: correctness] The run's KEEP record and full-card job are cited in the Worked Example.

### D0.2 Certify the D0.1 resource topology

- **Action** — Audit D0.1's compiled resource topology against the workload-matched seed profile and verify it before closing M0.
- **Purpose** — Establish the SMEM, TMEM, register and workspace costs of each delivered path and make the producer-to-consumer dependencies observable.
- **Trigger condition** — After the D0.1 KEEP and before M0 closes, collect a matched normal-entry launch and compiled footprint for each dispatch class, covering the official runtime-error cases first. Use the same card inputs and clock settings for paired measurements. Use the card's standalone NCU task for the representative profile and check SM100 compilation for the delivered configurations.
- **Cost** — Count concurrent CTA allocations, including padding and barrier storage, and global split partial traffic. The reference measurements price the operand stages and output exchange. The delivered footprint and expected residency by route are in the Worked Example.
- **Depends on** — ⇐ D0.1.

[SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none] [VERIFY: ncu-direct]

**Intermediate consumption-path ledger.** The same-workload seed readings and the delivered compiled readings are in the Worked Example. The operand rings and reuse signals are CTA-owned. The reference uses explicit supply, MMA and drain roles. The delivered descriptor route schedules TMA and MMA in the compiler-managed CTA. There is one consumer group and all input addressing is affine.

| Owner and buffer | Write access | Consumer, read access and lifetime |
|---|---|---|
| Descriptor CTA, A and B stage rings | TMA bulk load of the paired operands | MMA reads each operand by SMEM descriptor [SOURCE: smem]. Each stage survives until the MMA reads retire. |
| Descriptor CTA, readiness and retirement slots | Arrival at TMA completion and MMA retirement | The next consumer tests the relevant phase before reading or recycling the slot. The slots live for the CTA. |
| Descriptor CTA, FP32 TMEM accumulator | Repeated tensor MMA updates | The epilogue reads into registers after the last MMA for the tile or split. The accumulator stays resident across its K steps. |
| Descriptor drain, shared output exchange | Reference drain writes the converted fragment. The delivered compiler uses matrix or vector stores for layout conversion where the output layout requires shared exchange. | Reference TMA bulk store consumes the exchange before reuse. The delivered drain reads the exchanged fragments by matrix or shared loads and uses masked global stores. The exchange lifetime ends at the last shared read. Include any compiler aliasing with retired operand storage in the peak allocation. |
| Stride-aware CTA, affine operand staging | Cooperative stores for A and asynchronous copies for B on the measured layout | Warp MMA reads register fragments loaded through the SMEM operand faces [SOURCE: smem]. Recheck the access atoms for each compiled stride class. FP32 output accumulation stays in registers. |
| Vector or split finalizer CTA, reduction or layout exchange | Cooperative stores of thread-local values | CTA peers read the exchange during reduction or redistribution. The payload dies at its final consumer. |
| Split dispatcher, global FP32 partial planes | The producer overwrites the logical rows of its own plane | The same-stream finalizer reads each split's contribution, sums in FP32 and writes FP16. The scratch lives through the finalizer. |

**Issue sequence and segmented live-set contract.** The seed audit measured ready-before-consume and retirement-before-reuse, and measured distinct supply, MMA and drain live sets. In the delivered descriptor schedule, the prologue posts later operand pairs before first consumption. The steady loop waits on the active pair, issues MMA, and only recycles a slot after its preceding MMA has retired. Its in-flight work can cover transfers into other slots. Each TMA stage supplies both operands of a reduction step. Tensor instructions may consume that stage in substeps. The drain waits for its final MMA before TMEM readback. The separate split finalizer consumes completed planes in stream order.

| Segment | Data allowed to coexist |
|---|---|
| Prologue and refill | Shared operand stages with CTA-local descriptors, coordinates and phase state. Payload stays in the operand rings. |
| MMA issue and retirement | Current shared descriptors, accumulator address and loop or phase state with the resident FP32 accumulator. The consumed operands can be released only on retirement. |
| Drain and store | Completed accumulator, the current epilogue register fragment, shared layout exchange when used, and store coordinates and masks. FP16 conversion ends the upstream FP32 register live range. In split production the FP32 fragment dies after the partial store. |

Record the non-accumulator peak per segment. Bound physical register live state per thread by the route's measured compiler allocation in the Worked Example at the starting settings. Use the reference segment ledger for its own role boundaries and the delivered compiler report for the delivered CTA. If live state spills, inspect surviving drain fragments first and address or phase temporaries next. Persistent spills, a stage read before readiness, a refill before retirement, or a resource excess falsifies the contract on that tree. A distinct topology or working-set change that appears to fix a persistent miss is an [ESTIMATE] candidate for a separately priced decision.

### M0 Gate

- [ ] **Whole-machine smoke prerequisite.** Require an audited GPU smoke certificate on the delivered lineage before submitting `M0-gate`. Synchronize the normal entry at every official workload, including each split producer and finalizer, and at real extents on the stride-aware path.
- [ ] [VERIFY: correctness] Run the full card judge with its integrity checks. Verify split-handover continuity with outputs from distinct inputs. Use the per-tensor diff to investigate any unchanged output on a failing split workload.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] Require the representative descriptor route to preserve the measured one-kernel, one-tile-owner launch footprint and zero main-kernel local spill-load sectors [MEASURED, job 1795797121]. Use the Worked Example for the launch dimensions and measured starting allocations. Require a normal-entry GPU probe verdict linking that footprint to the paired TMA stage reads, retirement before reuse and completion before drain. Use compiled output to substantiate the path and the resource and live-set readings. Apply the same probe to each other dispatched class and account for every compiler-generated exchange. A launch footprint with a serialized supply path fails the probe.
- [ ] [VERIFY: ncu-direct] Require representative `stall_barrier` within the reference upper band in the Worked Example. Inspect operand readiness and reuse if it misses. The band catches excessive handoff waiting and allows the measured difference in scheduler organization.
- [ ] [VERIFY: ncu-direct] Check compiled SM100 resources and occupancy against the B200 hardware envelope in the Worked Example. Derive the worker and grid counts from observed route ownership. For persistent workers, split planning and per-SM workspace, use the positive `FK_TARGET_SMS` override clamped to the queried physical count and use the queried count when the override is absent. An ordinary nonpersistent tile grid may contain multiple waves.
- [ ] Record device-window timing for the full card and the measured gap to the board baseline. Correctness and the mechanism predicates close M0.

Record **PASS** with the observation and job. **DEFERRED** requires measured reference reachability in the same resource envelope, measured local lever non-response with a mechanism explanation, and a named receiving milestone and falsifying predicate. If the predicate still misses once that receiver lands, rule the contract falsified and give meta the reading for a final ruling. M0 is the last planned structural milestone, so resolve applicable lines here. **INFEASIBLE** requires the reference comparison and stop procedure in §6. **N/A** applies when runtime evidence establishes structural inapplicability. Re-attribute a timing pass with a mechanism miss before closing.

### D1.1 Qualify the official export and test descriptor stage depth

- **Action** — Qualify the exact starting-settings export on the full official B200 card, then A/B the descriptor stage depths in the Worked Example on the large route.
- **Purpose** — Establish a full-coverage official control and determine whether a second resident CTA hides supply latency better than the original per-CTA prefetch lead.
- **Trigger condition** — Start after M0 closes. Record the exported source digest and official submission ID, and require full official correctness, integrity and timing on that digest before varying stage depth. If coverage is incomplete, investigate the reported workload IDs, starting with the two affected descriptor routes in the Worked Example. Synchronize those normal-entry launches, check the exact export's SM100 lowering, launch resources and tail handling, and requalify the resulting export. Once the official control qualifies, test the large route if both depths fit the B200 envelope and each staged operand pair still feeds one logical MMA step, as it does in the matched seed and the control.
- **Cost** — A shallower ring frees SMEM and shortens prefetch lead. Keep tile, split, warp count, tile ownership, operand granularity and readiness/retirement order fixed for the paired trial. Compile both depths for SM100 and account for actual SMEM, TMEM, register allocation granularity, warps and threads across resident CTAs before benchmarking. The Worked Example gives the two-CTA estimate and the limiting budgets. Print the Triton `num_stages` setting for each specialization and verify effective stage slots from compiled artifacts. Use locked GB300 for correctness and mechanism readings and official B200 timing to select the depth.
- **Depends on** — ⇐ D0.2.

### M1 Gate

- [ ] [VERIFY: correctness] Record full official correctness, integrity and timing for the exact control and trial digests. Confirm each trial's SM100 compiled resource fit and local full-card correctness before official evaluation. Use distinct official submission IDs and retain the strongest confirmed full-coverage export.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] Verify the effective operand-ring depths and that the shallower build opens a second resource-feasible B200 CTA slot, using the SM100 allocations and [MEASURED] compiled stage footprint. On the matched large-route workloads in the Worked Example, collect locked GB300 median `tensor_pct` for the seed and both depths under equal inputs and clocks. Report the percentage-point gaps to the matched seed. Require the shallower form to reach the lowest repeated seed median or to narrow its shortfall to the seed median by more than the range of those repeated medians [ESTIMATE, repeatability allowance from the matched seed profile]. A missing second slot falsifies the residency hypothesis. A tensor-activity miss calls for re-attribution before closing. Submit a correct, resource-safe trial for official evaluation independently of the local activity ranking.
- [ ] **Official performance** — Require a lower full-card device-window geomean than the qualified four-stage control on official B200, with a corresponding higher official SOL. Report each changed-route workload's timing and both full-card results relative to the board's [MEASURED] `T_b`, `T_SOL` and leader SOL in the Worked Example. A trial that fails coverage or fails to improve official timing does not pass this performance line.

Apply the M0 gate's four-state evidence rules to these lines. Record **PASS** with paired observations and job or submission IDs. Any **DEFERRED** ruling requires all three policy conditions and a named later receiver. Resolve applicable misses at this gate or use the **INFEASIBLE** procedure in §6 when its evidence requirements are met. Use **N/A** only for structural inapplicability established at runtime.

## 4. Known dead ends

No lever disposition is established by this audit.

## 5. Global correctness / performance gate

- Use the card's numerical thresholds and all workloads. Evaluate the existing output and integrity checks before timing. The Worked Example gives the defaults from the harness.
- A missing timing activity or runtime failure blocks full coverage. Use the official workload IDs in the Worked Example to localize the affected dispatch paths.
- Diagnose excess barrier stalls by tracing the handoff. Diagnose excess local spill sectors by checking fragment lifetimes and register residency. Use the compiled resource metadata and the paired reference reading to test the attribution.

## 6. Rules

- Use the in-tree card, its prior sources, and certified KB entries. Observe the source license before reusing code. Public material can inform mechanisms in your own words. Oracle implementations, protected competitor code, and excluded sources are outside the implementation inputs. Reject deliveries that copy those bodies, alter the card or its checks, or specialize to the benchmark's inputs. The milestone may contain architecture decisions and interface contracts.
- Choose delivery granularity within the DAG. Build-phase commits have compilation and probe self-checks. Submit the closing gate as its own row. After green, each substantive delivery has its measured result and source. A notes-only gate may carry the last result for the same tree.
- Apply the performance ratchet outside a declared companion group. A multi-decision commit lists its shared budgets and joins its decision IDs with `+`. Attribute a bundle's result to the bundle. Unbundle a failed bundle to attribute a member. Mount each newly introduced high-risk mechanism with its own whole-machine smoke. If the same bundle fails the whole machine twice consecutively, use the failure-triggered unbundling procedure and restore any recorded placeholder before gate acceptance.
- Mark observed figures [MEASURED] with provenance and derived bounds or hypotheses [ESTIMATE] with their basis. Use the measured reference as the anchor for performance bands.
- Compare the failing metric with the reference at equivalent resources before an INFEASIBLE ruling. Stop only through meta's `cause_class: INFEASIBLE` with the policy's reachability counter-proof.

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

**Card workloads** [MEASURED, `eval/leaderboard/problem.json`]. Every workload has `N=4096` and `K=14336`.

| Workloads | M in card order |
|---|---|
| wl0–wl15 | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136 |
| wl16–wl31 | 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16, 8 |
| wl32–wl42 | 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 |

**Target and coverage.** The board `T_b` geomean is 0.0468682877 ms [MEASURED, `arch_baseline.json`, official device window]. The target is 0.0197063862 ms [MEASURED, board `T_SOL` geomean and the current run's governor ledger]. The public leader is SOL 1.0 [MEASURED, `prior/B200_CAMPAIGN.json`]. There is no full-coverage campaign score in that record. Submission 106689 timed 38 of 43 and reported runtime errors at wl6 (`M=208`), wl14 (`M=144`), wl39 (`M=2053`), wl40 (`M=8192`) and wl41 (`M=2379`) [MEASURED, campaign plus card UUID mapping]. These cover two descriptor configurations of the delivered tree. Check the ragged output masking, SM100 launch resources and completion for those configurations first [ESTIMATE, concrete checks for an undetailed runtime failure]. The campaign source digest differs from D0.1. The locked GB300 D0.1 job passed and timed all 43, including those five, at a 0.0607 ms device-window geomean [MEASURED, job 1795797549]. The local result leaves the official SM100 failure cause and official performance open.

**Correctness defaults** [MEASURED, frozen `eval/leaderboard.py`]. The elementwise bound is `0.01 + 0.01 × abs(reference)` with matched ratio at least `0.99`, and the official sanity and integrity checks also apply.

**Paired representative footprint** [MEASURED, locked GB300 NCU jobs 1795797121 and 1795797744 on wl0]. Job 1795797121 ran the unchanged seed, whose source digest matches `prior/SOURCES.json`. Job 1795797744 ran the recorded D0.1 tree. Each job captured eight normal-entry calls.

| Reading | Seed reference | D0.1 |
|---|---:|---:|
| Kernel launches per call | 1 | 1 |
| Block threads | 256 | 128 |
| Grid CTAs | 128 | 128 |
| Static SMEM (B) | 0 | 0 |
| Dynamic SMEM (B) | 213,084 | 196,656 |
| Registers per thread observed | 255 | 79 |
| Local load/store sectors | 0 / 0 | 0 / 0 |
| Median `stall_barrier` (NCU reported units) | 8.885 | 3.22 |
| Median `tensor_pct` | 58.635% | 24.815% |

The representative `stall_barrier` upper band is 11.10625 in the same units [ESTIMATE, 1.25 × job 1795797121's median]. The delivered block footprint is the D0.1 starting footprint. The tensor share gap is an attribution reading for the different schedules.

**Reference schedule and cost** [MEASURED, job 1795759841 on the same card and locked GB300, with the seed's same compiled scheduling mechanisms and a B200-capped worker dispatcher]. The audit observed TMA operand loads, MMA descriptor reads, TMEM drain and TMA output stores, and verified that supply waits for prior reuse, MMA consumes a ready beat, and drain waits for completion. At wl0, the virtual non-accumulator working-set peaks in 32-bit words for prologue, supply, MMA, drain acquire, read/convert, exchange/store, and tail were `22, 25, 29, 26, 91, 57, 1` for the reference's segments. The six descriptor classes spanned 200,796–229,468 B of shared memory, 32–512 TMEM columns and one resident CTA per SM at their starting settings. Their audited work completed with zero spills. The reference's virtual role peaks give its resource bill. The delivered physical register allocation of 79 per thread at wl0 bounds simultaneously resident register state on that delivered CTA and is recorded for attribution.

**Delivered starting configurations** [MEASURED, normal-entry smoke job 1795797399 and its compiled SM103 artifacts, corroborated for wl0 by job 1795797744]. Tile and split settings come from D0.1's committed dispatch. The SMEM numbers are compiler allocation, including shared state. The TMEM numbers are compiled column reservations. These are starting observations.

| Descriptor route | Tile (M × N × K) | Operand stages requested | Splits | Dynamic SMEM (B) | TMEM columns | Observed registers/thread |
|---|---:|---:|---:|---:|---:|---:|
| 2 ≤ M ≤ 16 | 16 × 64 × 128 | 4 | 2 | 81,968 | 32 | 26 |
| 16 < M ≤ 32 | 32 × 64 × 128 | 4 | 2 | 98,352 | 32 | 38 |
| 32 < M ≤ 64 | 64 × 32 × 256 | 3 | 1 | 147,504 | 32 | 27 |
| 64 < M ≤ 128 | 128 × 32 × 128 | 4 | 1 | 163,888 | 32 | 46 |
| 128 < M ≤ 256 | 128 × 64 × 128 | 4 | 1 | 196,656 | 64 | 79 |
| M > 256 | 128 × 256 × 64 | 4 | 1 | 196,656 | 256 | 174 |

The smoke's vector, split finalizer and stride-aware specializations reserved 32 B, 2,048 B and 20,480 B of dynamic SMEM and used 68, 22 and 60 registers per thread, respectively, with zero TMEM columns [MEASURED, same job's compiled artifacts]. The compiled artifacts for the rows above reported zero local bytes and zero stack bytes [MEASURED, cubin resource reports]. The register allocations are observations for the live-set accounting. Inspect the delivered IR and PTX for exchange paths and live sets, then cite the job and compiled specialization in the probe report. SASS can substantiate the report where available.

**B200 envelope** [ESTIMATE, `prior/HARDWARE.md` target limits applied to the measured launch allocations]. Each CTA stays within 48 KiB default/static SMEM and 227 KiB opt-in total, with at most 228 KiB across simultaneously resident CTAs. Apply the 65,536 registers/SM, 255 registers/thread, 64 warps/SM, 2,048 threads/SM, 32 CTAs/SM and 1,024 threads/CTA ceilings with compiler allocation granularity. The TMEM ceiling is 512 columns/SM with allocation granularity. The starting descriptor routes use single-CTA clusters, and the representative route permits at most one resident CTA from the observed SMEM allocation. The local scheduling cap is 148 SMs. Account for all allocation sources and runtime headroom under the 180,000,000,000-byte HBM budget. The delivered packed split planes use at most 1 MiB on the card [ESTIMATE, `2 × 32 × 4096 × 4` bytes], with an additional global write and finalizer read of those planes.

**D1.1 official qualification and stage-depth trial.** The D0.1 audit synchronized all 43 workloads, including the five official failures listed above, and compiled both affected routes for SM100 at 196,656 B of dynamic SMEM per CTA [MEASURED, job 1795798905]. The official failure detail is empty and the source digest differs [MEASURED, submission 106689 and D0.1 audit]. Qualify all 43 on the exact exported control through the official B200 coordinator.

| Large descriptor route, `M > 256` | Stage setting | Dynamic SMEM per CTA | B200 CTA slots per SM |
|---|---:|---:|---:|
| Starting control | 4 | 196,656 B [MEASURED, SM100 compile in job 1795798905] | 1 [ESTIMATE, SMEM ceiling] |
| Trial | 2 | 98,352 B [ESTIMATE, `2 × 49,152 + 48` if per-stage payload and overhead carry over] | 2 [ESTIMATE, contingent on the compiled allocations] |

Two trial CTAs would use 196,704 B of dynamic SMEM before any additional allocation, against 228 KiB per SM [ESTIMATE, table above and B200 envelope]. The control's SM100 allocation is 256 TMEM columns and 174 registers/thread [MEASURED, job 1795798905], with 128 threads per CTA [MEASURED, D0.1 configuration]. At that footprint two CTAs use all 512 TMEM columns and fit the register, warp and thread budgets [ESTIMATE, verify allocation granularity on the trial]. Compile both settings and confirm padding, barriers, opt-in SMEM and all simultaneous allocations. The expected grid sizes at wl39, wl41 and wl40 are 272, 304 and 1,024 CTAs [ESTIMATE, row tiles from the card and the delivered column-tile count], so the extra slot could reduce scheduling waves at the B200 SM cap. Profile the seed and both depths on wl39 (ragged) and wl40 (tile-aligned) with the same NCU scope and protocol [ESTIMATE, paired mechanism test]. The measured wl0 seed gap above motivates this check. It is a reading on a different route. The large-route overlap gain and official timing comparison remain open.
