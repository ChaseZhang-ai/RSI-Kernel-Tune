# rsi-fb-010 milestone

## 0. Problem statement and target

- **Operator** — Destination-passing dense FP16 GEMM for the card's QKV projection. The benchmark group and its fixed dimensions are listed in Worked Example.
- **Reference** — The definition's `torch.matmul(A, B.T)` is the correctness reference. The official B200 architecture timing anchor is SOL-ExecBench's scoring baseline `T_b`, archived in `arch_baseline.json`. The board card runs through `gpu_entry.sh` and `eval/leaderboard.py`, with `eval/ncu_run.py` as the profiling entry. Submission 107431 is the seed for architecture and failure reproduction.
- **Timing and target** — Use the card's cold-L2, per-call CUPTI device span and aggregate the full group by geometric mean. [MEASURED] The B200 scoring baseline is 0.021029905 ms. The configured target is the geometric mean of the same workloads' board SOL times, 0.0088362181 ms, equivalent to about 2.380× the baseline throughput. Official success requires the leader score of 1.000000 SOL with full coverage. Sources are `arch_baseline.json`, `loop.toml`, the card's `sol_board` rows, and `prior/B200_CAMPAIGN.json`.

target_ms: 0.0088362181
target_window: device

- **Hardware** — Target B200 SM100/SM100a. Use GB300 SM103 for local compilation, correctness, and diagnostics. [ESTIMATE] The configured B200 bounds are 148 SMs, 48 KiB default/static and 227 KiB opt-in shared memory per CTA, 228 KiB shared memory and 65,536 32-bit registers per SM, 255 registers per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs per SM, and 1,024 threads per CTA. The portable cluster ceiling is 8 CTAs, with up to 16 only where explicitly supported and opted in. TMEM is bounded by 512 columns or 256 KiB per SM with the actual allocation granularity. The HBM ceiling is 180,000,000,000 bytes inclusive of inputs, outputs, all harness and allocator overhead, scratch, and native allocations. Apply the tightest concurrent-residency bound and keep runtime headroom. Model per-operation capacity at B200 = 1.0, and build the official variant for SM100.
- **Throughput budget** — [ESTIMATE] Use the published B200 ceiling of 2.25 PFLOP/s for dense FP16 from the diagnosis and the repository B200 profile's 8 TB/s HBM peak. These bound the resource model. Preserve the card's clock lock and select the device architecture at runtime.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype and layout |
| --- | --- | --- |
| A | `[M, K]` | FP16, logical row by reduction coordinate |
| B | `[N, K]` | FP16, logical output column by reduction coordinate |
| C | `[M, N]` | FP16, caller-owned destination with logical row and column |

- **Contract** — `run(A, B, C)` writes `C[i,j] = sum_k A[i,k] × B[j,k]` with the reduction evaluated at FP32 accumulator precision and the result converted to FP16. The tensor strides define storage addresses. Preserve both inputs and produce every logical output element.
- **Correctness checks** — Verify B's logical transpose, row-tail coverage, output layout, and the FP16 conversion against the card's reference and tolerance.

## 2. Decision DAG + phase order

| Phase | Order | Delivery |
| --- | --- | --- |
| M0 | D0.1 → M0-gate | Seed dispatch and resource contract, exact-launch diagnosis, isolated coverage repair |

- **Baseline evidence** — [MEASURED] Official B200 submission 107431 scored 0.396165 SOL with 42/43 workloads timed. The sole missing launch was a `RUNTIME_ERROR`. The score motivates the repair order. The gate uses the card's declared reference and coverage.
- **Reference profile availability** — `arch_baseline.json` has no NCU signature, and `loop.toml` disables the NCU collection path for this run. Use certified launch, compiled resource metadata, and correctness probes as the mechanism observations. Record static lowering evidence alongside those observations.

## 3. Decision details

### M0 — Seed architecture and first runnable delivery

#### D0.1 Seed dispatch and exact persistent-launch repair

- **Action** — Reproduce the exact seed dispatch and isolate the reported failure before delivering the smallest viable repair selected by layout or workload properties. [VERIFY: correctness]
- **Purpose** — Restore full official coverage while preserving the seed's destination ABI and single-kernel data flow per nonempty call.
- **Trigger condition** — The strongest seed has an official wide persistent launch error. Use its exact source, the failed case and small-row controls in Worked Example, and the unchanged card's input, correctness, and timing paths.
- **Cost** — A narrower accumulator ring reduces live TMEM and the overlap available between consecutive tiles' MMA and write-back. Descriptor, shared-memory, register, and barrier footprints still need compiled checks.
- **Depends on** — Root decision, with the card contract and verified seed in §0 as inputs.

**Algorithm and resource topology**

- Use a stride-aware, row-masked GEMM if any operand or destination is ineligible for the seed's descriptor route. Use the direct row reduction for the descriptor-eligible single-row case. Use persistent tiled GEMM for other descriptor-eligible calls, with FP16 tensor operands, FP32 `tcgen05_mma` accumulators, and one final FP16 write per output element. Select tile regimes as in Worked Example. The persistent grid is the minimum of total output tiles, the queried device SM count, and the positive `FK_TARGET_SMS` cap when set. Without the override, use the queried count. The inter-kernel and MMA-to-MMA operand ledgers are both empty.
- [GATHER: none] All routes use affine tensor coordinates. [PHASE: none] The persistent route has one MMA consumer role.
- [SYNC: mbarrier-pipeline] The persistent CTA has an operand producer, one MMA consumer, and a write-back role. CTA-local operand staging holds the paired A and B tiles from TMA fill until the MMA consumer releases the stage. Descriptor-backed shared operands feed MMA. CTA-local output staging holds the converted tile from the epilogue's shared write through TMA store completion. TMEM owns the persistent FP32 accumulators. Stage-ready and stage-free barriers govern the operand ring. Tile-ready and slot-free barriers govern accumulator reuse. No global intermediate workspace is required by the seed. These paths are transcribed from the local seed, with compiled footprints to be checked in the probe.

| Segment | Wait target and overlap | Live data and budget |
| --- | --- | --- |
| Operand supply | The producer fills available stages ahead of the current reduction beat. Reuse waits for the slot's previous use to retire. The consumer waits for both operands of the current beat. | Paired FP16 stages plus their ready/free state. Each supply stage covers one reduction beat. |
| Tile MMA | The consumer waits for the prior occupant of its accumulator slot to be released. Operand slots can refill after their MMA consumes them. Publication of a completed tile follows its final MMA. | One output tile per active accumulator slot. Bound all resident TMEM allocations together. |
| Write-back | The epilogue waits for the current output tile to become ready. It releases the accumulator once the result has been read and staged. Reuse of the output staging tile waits for the prior store to finish. The store can drain while the next MMA tile runs when a slot is available. | FP32 accumulator live through its read, FP16 registers and shared output tile live through staging, with no retained FP32 register copy after conversion. Check the compiled register and shared-memory budgets including metadata and padding. |

**Diagnostic and delivery order**

1. Confirm the starting source against the seed digest in Worked Example. Reconstruct the failed UUID from the card and record the actual shapes, dtypes, strides, pointer alignment, stream, device capability, compiler/driver versions, descriptor blocks, dispatch regime, launch grid, work per worker, and compiled shared memory, registers, and TMEM where exposed. Cross-compile the exact specialization and the exported candidate for SM100. Use synchronized GB300 launches through the unchanged entry point, including the card's correctness call and timed-buffer setup. Record the first compile, descriptor, launch, synchronization, or timing failure separately. If a local launch crashes, use the card's sanitizer triage on the smallest reproducer that still fails. If it hangs, inspect phase and slot ownership across ring reuse.
2. [ESTIMATE] If the exact launch isolates an accumulator reuse or allocation fault, or compiles and launches locally while the official error remains unexplained, test one accumulator slot in the wide persistent regime when peak tiles per worker exceeds twice the seed accumulator depth. Hold the tile, operand stage count, launch geometry, precision, and other routes fixed for the comparison. This is the first isolated hypothesis for TMEM headroom and repeated slot reuse. Falsify its coverage benefit if the exact UUID still fails on B200, a previously timed workload drops out, or the candidate cannot meet the SM100 resource or correctness predicates. If reproduction identifies a different prerequisite, repair only that prerequisite and record the evidence.
3. Mount any newly introduced launch-risk mechanism one at a time and run smoke after each. Record each isolated repair against the exact seed, with full-group synchronized smoke and its own full-card correctness reading. Use focused probes during build. The first whole-machine correctness reading for a pre-green delivery belongs to M0-gate. See Worked Example for the prior dispatch changes and control workloads.

#### M0-gate — Gate checklist

1. **Entry prerequisite** — A certified whole-machine smoke probe on the delivered tree lowers and synchronizes the dispatch selected for every card workload, including the failed UUID and the small-row controls. Exercise the stride-aware route separately and report the first exception by workload and route.
2. **Correctness** [VERIFY: correctness] — Full-group PASS under the unmodified suite checks in §5, with the representative stride-aware case checked by a focused probe.
3. **Architecture conformance** — [ESTIMATE] A launch probe sees one GPU kernel per nonempty call as derived from the seed's dispatch. On the persistent route the observed grid obeys the capped worker formula. The SM100 compiler resource record fits §0's CTA and concurrent-residency limits. Capture the selected accumulator depth and allocated columns for the target specialization where exposed.
4. **Mechanism-verification line** — A certified probe observes the expected wide persistent dispatch on the failed workload and verifies that repeated tiles pass through the configured accumulator ring with correct outputs and successful synchronized completion after ring wrap. [ESTIMATE] The expected mechanism outcome is zero missing or corrupted output tiles through reuse. For the one-slot candidate, the logical TMEM footprint must drop by half versus the exact seed, with physical allocation checked separately. [VERIFY: ncu-direct] If profiling is available, record `stall_barrier` and `tensor_pct` for attribution to the handoff and overlap. The current reference has no counter readings, so the certified ring-reuse probe supplies the gate evidence.

**Four-state ruling**

| State | Record |
| --- | --- |
| PASS | One line with the mechanism or criterion and its [MEASURED, job] result. Close only when mandatory mechanism and correctness lines pass. |
| N/A | Remove a line only if its structural inapplicability is discovered at runtime. |
| DEFERRED | Require measured same-envelope reference reachability, measured local nonresponse with mechanism explanation, and a later named gate with a falsifiable receiving decision. Correctness, structural closure, and criteria owned by this phase are rigid. Re-establish all three conditions at each hop and resolve every deferral at the last gate. |
| INFEASIBLE | Record the metric-by-metric reference comparison and counter-proof under §6. |

## 4. Known dead ends

- The current run stopped before evaluation because the milestone was missing. Its status ledger contains no student dead-end or hardware verdict.
- Official coverage history and the prior dispatch variants are in Worked Example. They motivate control cases for D0.1.

## 5. Global correctness / performance gate

- **Correctness and integrity** — Use the card's full SOL-ExecBench group, fresh inputs and official integrity checks. [ESTIMATE] The card's fixed judge defaults are `max_atol = max_rtol = 0.01` and a matched fraction of at least 0.99 per round using `|C - ref| ≤ max_atol + max_rtol × |ref|`. Apply the card's existing shape, dtype, nonfinite, and degenerate-output rules with the workload's own tolerance settings.
- **Coverage and ranking** — Require full timed workload coverage on official B200 before promoting a candidate. Rank by official B200 SOL only, using the per-workload board anchors from §0. Retain the highest verified full-coverage result while testing repairs. Use local readings to diagnose dispatch, lowering, resources, and correctness. M0 has no absolute timing condition.
- **Health criteria** — Descriptor or launch failures route to the exact seed dispatch and compiled resource check. A stall or hang across slot reuse routes to the recorded tile/phase handoffs and lifetime checks. A numeric mismatch routes to tail handling, B orientation, accumulator reuse, or write-back mapping. Missing profile data leaves these criteria probe-backed.

## 6. Rules

- **Delivery** — Commit independent repairs separately and keep the gate row separate from implementation deliveries. Use compile and targeted probes for build self-checks and retain the NEUTRAL build checkpoint. After first correctness PASS, each delivery uses the driver's whole-machine evaluation. A bundle ledger names shared budgets and knobs, joins member IDs with `+`, and attributes a single reading to the bundle.
- **Failure response** — After the same bundle fails whole-machine twice, unbundle it before another submission. Any temporary conservative form requires that failure trigger, a `[PLACEHOLDER: D<x>.<y> → <real form>]` record, and a `[RESTORED: D<x>.<y>]` record when restored. Clear the ledger before submitting the gate. Freeze the M0 signature and topology after acceptance.
- **Evidence** — Attach [MEASURED] with the source job or official record to observations and [ESTIMATE] with the derivation or configuration source to projections and starting budgets. Refresh the campaign and recent variants before selecting the next candidate. When official work is queued, prepare distinct authorized candidates independently and submit them through the coordinator's normal flow.
- **Source boundary** — Use the supplied card, its current checked-in seed, `prior/`, and the local hardware KB within the stated licence limits. Compare the seed in place. Obtain licence permission before copying from a prior file with unknown licensing. Oracle source, other restricted branches, and public implementation bodies are excluded from the milestone and from student probes. Public material may inform explanations in original words. Hardware-interface recipes require certified GPU evidence in the KB. Preserve the benchmark and evaluation files and reject changes that violate these boundaries or the card's integrity checks.
- **INFEASIBLE** — Require a metric-by-metric comparison with the reference and a reachability counter-proof. The driver's stop requires meta diagnosis `cause_class: INFEASIBLE` with reachability BLOCKED and a floor greater than the target by the configured margin.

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

- **Fixed card scope** [ESTIMATE] — The supplied `eval/leaderboard/problem.json` fixes `N=6144`, `K=4096`, and the following 43 `M` values in card order. All use FP16.

| Workloads | M values [ESTIMATE, card metadata] |
| --- | --- |
| wl0–wl14 | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144 |
| wl15–wl29 | 136, 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24 |
| wl30–wl42 | 16, 8, 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 |

- **Exact starting source** [MEASURED] — `kernel.py` and `prior/submission.py` both hash to `a891e687e61ed84a46b7bb0f5f6d96278ad5dad800c8dc78143d487b7103740b`, the source digest in the campaign for 107431.
- **Seed configuration** [ESTIMATE] — Starting values transcribed from the checked-in seed. Descriptor selection requires contiguous A, B and C and 16-byte-aligned pointers. Check the actual descriptors and allocation on each target. The named warp count is the launch setting, with additional specialized roles subject to the compiled CTA limit.

| Seed route | M regime on the card | Tile M×N×K | Operand stages | Swapped MMA operands | Accumulator slots | Launch `num_warps` |
| --- | --- | --- | --- | --- | --- | --- |
| Stride-aware | Any descriptor-ineligible input or destination | 32×64×64 | 3 | No | Register accumulator | 4 |
| Direct row | 1 | 4 output columns per CTA | Full K reduction | N/A | Register accumulator | 8 |
| Persistent | 2–16 | 16×64×256 | 3 | Yes | 1 | 4 |
| Persistent | 17–32 | 32×64×256 | 3 | Yes | 1 | 4 |
| Persistent | 33–64 | 64×64×256 | 3 | Yes | 1 | 4 |
| Persistent | 65–128 | 128×64×128 | 4 | Yes | 1 | 4 |
| Persistent | 129–192 | 64×128×128 | 4 | No | 2 | 4 |
| Persistent wide | 2048 < M ≤ 2560 or M ≥ 4096 | 128×256×64 | 3 | No | 2 | 4 |
| Persistent default | Remaining descriptor-eligible M | 128×128×128 | 3 | No | 2 | 4 |

| Official B200 evidence [MEASURED] | Workload impact and D0.1 use |
| --- | --- |
| 107431, 0.396165 SOL, 42/43 timed | Reproduce `wl40`, UUID `33a78bbf-0071-43b4-874b-60aee52b5f08`, `M=8192`, `RUNTIME_ERROR`. The grader supplied no detail. |
| 107744, 0.336599 SOL, 38/43 timed, latest completed | Timed `wl40` via the row-masked route, but `wl35/wl28/wl24/wl19/wl1` with `M=7/32/64/104/248` failed. Include these small-row controls in every repair's smoke. |
| 107660, 0.363842 SOL, 40/43 timed | Timed `wl40` with the wide persistent route retained. A successful launch on this route is possible in an official trial. |
| 107603, 0.374524 SOL, 40/43 timed | Earlier `wl40` row-masked dispatch trial. The one-slot hypothesis exercises a different mechanism. |

- **Exact wide launch** [ESTIMATE] — At `wl40` with contiguous FP16, record expected strides `A=(4096,1)`, `B=(4096,1)`, `C=(6144,1)` and confirm observed pointer alignment on the actual card buffers. The seed produces `64 × 24 = 1536` output tiles and uses `148` workers at the B200 cap, giving up to `ceil(1536 / 148) = 11` tiles per worker. The other timed wide cases use at most 4 tiles per worker, so the candidate's cutoff `> 2 × 2 = 4` selects the failing regime on this card.
- **Resource check for the isolated candidate** [ESTIMATE] — One `128 × 256` FP32 tile is `128 KiB` logical TMEM, or 256 columns. Two slots consume `256 KiB`, or 512 columns, at full row height. One slot leaves up to `128 KiB` logical headroom. Per CTA the paired FP16 operand rings and FP16 epilogue tile total `3 × (128 + 256) × 64 × 2 + 128 × 256 × 2 = 208 KiB` before barriers and padding. At that footprint B200 shared memory already bounds the wide path to one resident CTA per SM. Validate actual compiled allocations and the shared-memory opt-in. The slot reduction tests reuse and headroom within a CTA.
- **Reachability check** [ESTIMATE] — The diagnosis's optimistic compute floor is `geomean(2 × M × 6144 × 4096) / 2.25e15 × 1000 = 0.002034 ms` with no proven serial addend. The device target remains open.
