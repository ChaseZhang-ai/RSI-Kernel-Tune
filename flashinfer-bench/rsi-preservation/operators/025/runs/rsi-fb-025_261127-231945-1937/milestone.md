# RMSNorm milestone

## 0. Problem statement and target

| Item | Contract |
|---|---|
| Operator | Row-wise RMSNorm with a channel weight broadcast across rows. The frozen FlashInfer workload group is listed in the Worked Example. |
| Equivalence judge | `eval/leaderboard/problem.json` defines the eager golden reference. The unchanged card harness runs correctness, integrity, and timing through `gpu_entry.sh`. |
| Reference baseline | [MEASURED] `arch_baseline.json` supplies the full-group B200 board baseline `T_b` as a device-window geomean. It has an empty kernel list and NCU digest. The reference launch geometry, resource topology, and instruction signature are unavailable. |
| Timing target | [MEASURED] Match the archived `T_b` at the default equivalence ratio on the card's device window. Rank candidates separately by full-coverage official B200 SOL against the comparator in the Worked Example. |
| Hardware | Target B200 (SM100/SM100a). Use GB300 (SM103) for local correctness, compatibility, and diagnostics. Apply `prior/HARDWARE.md` to every configuration and normalize capacity estimates to B200. |

target_ms: 0.014883222483670928
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Storage | Role |
|---|---|---|---|
| `hidden_states` | `[B, H]` | BF16 | Activation rows |
| `weight` | `[H]` | BF16 | Channel weights shared across rows |
| `output` | `[B, H]` | BF16 | Destination passed to `run(hidden_states, weight, output)` |

For each row, take the reciprocal square root of the mean of the squared FP32 activations plus the card's epsilon. Multiply each FP32 activation by its row's inverse RMS and then by its FP32 channel weight. Round the result to BF16 in the destination. Address each tensor by its own strides and cover every valid output element.

## 2. Decision DAG + phase order

| Phase | Order | Delivery |
|---|---|---|
| M0 | `D0.1 → M0-gate` | Runnable fused RMSNorm with explicit output ownership and resource conformance for every dispatch regime. Freeze the destination-passing ABI and topology at closure. |

## 3. Decision details

### D0.1 Fused RMSNorm dispatch and resource topology

- **Action** — Fuse the full-row FP32 statistic and BF16 destination write in a single Triton launch per nonempty call, with the CTA ownership in the table below. [VERIFY: ncu-direct] [VERIFY: correctness]
- **Purpose** — Fill a sparse grid by sharing output ownership across more CTAs and amortize channel-weight loads across adjacent rows in the streaming regime. Each CTA can finish its assigned output directly.
- **Trigger condition** — Select the regime from row count and the effective SM budget. Compute `effective_sms` from the queried device count clamped by `FK_TARGET_SMS` when set, and use the queried count otherwise. Prefer the partitioned regime when rows are sparse and a legal split provides multiple owners. Use the streaming regime above its row threshold and the whole-row regime for the rest. An empty batch returns without a launch. Apply the same stride-aware ABI throughout.
- **Cost** — [ESTIMATE] With `P` output owners per row, aggregate CTA-issued full-row reads and statistic work grow by a factor of `P` per row before caching, plus the slice-only activation reads. In the streaming tile, weight reuse trades fewer weight loads for a larger simultaneous row live set and a masked tail where the tile exceeds the batch. Check rounded register and shared allocation jointly with warp, thread, and CTA limits on SM100. Falsify the load-reuse hypothesis if the streaming specialization reloads independent full weights per row. Use official B200 workload timings against the full comparator to price both mechanisms.
- **Depends on** — Root. Uses the card ABI and the B200 resource envelope.

| Regime | Dispatch and ownership | CTA-local exchange and live-set budget |
|---|---|---|
| Partitioned rows | Grid `B × P`, with `P` a power of two that divides `H`, respects the partition ceiling, and satisfies `B × P ≤ effective_sms`. One warp per CTA reduces a full row and owns a disjoint slice of its output. | [ESTIMATE] Warp-local register reduction, zero shared bytes. The statistic segment permits one full-row activation and its FP32 reduction fragments, plus owned-slice activation and weight data. End the full-width live range by completion of the inverse RMS. The epilogue keeps the scalar statistic and only the owned slice live. |
| Whole rows | Grid `B`, one multiwarp CTA per row with one full-width output tile. | [ESTIMATE] Retain the row activation in registers through its local FP32 reduction. Allow only FP32 warp partials in compiler-managed shared scratch for the CTA-local statistic exchange. The epilogue consumes the row activation, its completed statistic, and its weight vector, then ends FP32 output lifetimes at BF16 conversion. |
| Streaming row tiles | Grid `ceil(B/R)`, one multiwarp CTA per tile of `R` adjacent rows. Each row has an independent full-width statistic and output. A partial final tile masks invalid activation reads and destination writes. | [ESTIMATE] Keep up to `R` full-width activations and their reduction fragments plus one weight vector for the tile. Permit only FP32 warp partials for the independent row reductions in shared memory. Consume each row's statistic with the shared weight vector in the epilogue and release FP32 outputs at BF16 conversion. |

- **Intermediate consumption-path ledger** — None for MMA-produced operands. This path uses CUDA cores for BF16-to-FP32 conversion, FP32 normalization, and BF16 output. The only permitted shared buffer is compiler-managed multiwarp statistic scratch. Its producer and consumer are cooperating warps of the same CTA, using scalar FP32 shared stores and loads as the expected access atoms [ESTIMATE]. Its payload scales with participating warps and owned rows, and its lifetime ends at the CTA-local reduction. All regimes write directly to the destination without global intermediates, clusters, or tensor memory.
- **Issue and resource contract** — The local statistic must complete before its dependent output multiplication. Weight loads are independent of the statistic. Use register-resident activations and statistics within the segment limits above. If compilation spills, shorten temporary lifetimes and recheck the SM100 resource metadata before acceptance. No async supply ring or cross-CTA waits are required.
- [SYNC: none] CTA statistic exchange is a cooperative reduction by the output-owning threads.
- [GATHER: none] Addresses are affine in row, channel, and tensor strides.
- [PHASE: none] Each CTA finishes its own rows or slice without a stagger between consumer warpgroups.

### M0 Gate (M0-gate)

- [ ] **Whole-machine smoke prerequisite.** Obtain a passing GPU smoke certificate on the delivery tree before submitting this gate. Lower and synchronize a launch at the real shape of every official workload, covering every dispatch regime. Prioritize the failure replays in the Worked Example. Cross-compile the exported specializations for SM100 and record the target and resource metadata. Use local SM103 launches for smoke and official B200 results to confirm launch coverage on SM100.
- [ ] **Mechanism-verification line.** [VERIFY: ncu-direct] [ESTIMATE] For each regime, a traced nonempty call has `kernel_count = 1` and one launch per call. Grid and thread-block geometry must match the dispatch table and Worked Example. Measure candidate `grid_size` and `block_size` using NCU where available or record per-call CUPTI launch activity or a GPU launch probe verdict. The B200 `T_b` archive supplies timing and has no structural band. A second launch, wrong CTA grid, or hidden intermediate falsifies the fused ownership contract.
- [ ] **Resource conformance.** [VERIFY: ncu-direct] [ESTIMATE] Check zero shared allocation for the partitioned path and only scalar reduction scratch plus compiler padding for multiwarp paths. Check zero spill loads and stores and the B200 CTA and concurrent-SM limits with launch diagnostics and compiled metadata. Record actual registers and shared allocation in evidence. Spill traffic, full-row staging, or exceeding a resource ceiling falsifies the topology.
- [ ] **Correctness and ownership.** [VERIFY: correctness] Pass the unchanged judge on every official workload. With a separate GPU probe, perturb activation outside one partition owner's slice and confirm its output changes as the golden predicts, with an unrelated row unchanged. For streaming tiles, check row independence, correct use of the shared weight vector, and complete destination coverage on both even and odd batch sizes with no writes past the destination. Record a probe verdict and exercise shifted pointers and supported strides in the launch and correctness replays.

Record the candidate's full-group device reading alongside the B200 `T_b` window in §0. Close M0 on smoke, mechanism, resource conformance, and correctness. If the output passes while a mechanism predicate misses, attribute and fix that miss before closure.

| Gate ruling | Required disposition |
|---|---|
| PASS | Record the passing measurement or verdict with its job or probe ID. |
| DEFERRED | Requires [MEASURED] reference reachability within the same resource envelope, [MEASURED] non-response within the current phase with an explanation, and a named later gate that can falsify the mechanism. Correctness and topology predicates cannot transfer. At the final structural gate, settle any deferred line as PASS or INFEASIBLE. |
| INFEASIBLE | Apply the counter-proof and stop channel in §6. |
| N/A | Remove a line only when runtime evidence establishes structural inapplicability. The absent reference profile is an evidence gap. |

## 4. Known dead ends

| Evidence | Scope |
|---|---|
| [MEASURED] The campaign records runtime errors on both sparse and streaming cases in the incomplete B200 trials listed in the Worked Example. | The receipts establish the failed UUIDs and status. The launch or numerical root cause remains open. |

## 5. Global correctness / performance gate

- Preserve the card's input generation, per-workload tolerance and sanity checks, destination contract, and correctness and timing protocol. Full official B200 comparison requires all workloads correct and timed.
- Report the device-window geometric mean of the card's per-workload CUPTI spans. Use official B200 SOL against the full comparator and public leader to rank and promote candidates. Use local readings to diagnose the contract.
- On a runtime error, replay the failing card UUID with its shape and dtype. Inspect actual strides, pointer alignment, exported specialization, device and stream context, and launch prerequisites. Coverage repairs must generalize by input properties.

## 6. Rules

- Follow phase order and dependencies. Build substeps use compilation and local probes. Record the acceptance gate on a separate ledger row. Follow POLICY §3 for same-tree KEEP reuse, placeholders, and restoration.
- Mount and smoke high-risk launch mechanisms individually. If the same bundle fails twice in a row, unbundle the retry and follow the POLICY §3 restoration ledger.
- Record one sourced reading per evaluated commit except NEUTRAL build rounds. Tag observations [MEASURED] and derived costs [ESTIMATE]. Revert clear independent regressions outside measurement noise. For a declared companion bundle, log shared budgets, join the decision IDs with `+`, and attribute the measured verdict to the bundle until an unbundled test establishes member evidence.
- Use the card, workspace sources, supplied prior files, and certified Triton KB. Copy existing source only where its license permits. Describe public mechanisms in original words and certify them on GPU per the KB rules. Reject external solution code, oracle implementation bodies, online code copied into the milestone, KB, or probes, and changes to the frozen judge or harness.
- INFEASIBLE requires a metric-by-metric reference comparison and a counter-proof within the B200 envelope. Stop through meta's `cause_class: INFEASIBLE` only when the driver confirms blocked reachability and its required floor-to-target margin.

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

- **Frozen card.** `eval/leaderboard/problem.json` fixes `H = 4096`, epsilon `1e-5`, and the BF16 shapes below. `eval/leaderboard.py` owns the tolerance and integrity checks.
- **D0.1 starting configuration.** [ESTIMATE] Current run commit `a2435d776e8d` provides the source settings. Partition for `B ≤ 64` when at least two owners fit. Choose the largest legal power of two up to 16 owners per row and use one warp per owner. Other workloads below `B = 1024` use one row and four warps per CTA. At `B ≥ 1024`, use two rows and eight warps per CTA, including a masked last row when `B` is odd. All paths use a full-width statistic and start with one stage. The launch predictions below use `effective_sms = 148` and list active grid dimensions.

| Card workload | Rows `B` | `T_b` ms [MEASURED, card] | Regime | Grid [ESTIMATE] | Threads per CTA [ESTIMATE] |
|---|---:|---:|---|---|---:|
| wl0 | 7 | 0.007584 | Partitioned | `7 × 16` | 32 |
| wl1 | 1 | 0.0088 | Partitioned | `1 × 16` | 32 |
| wl2 | 34 | 0.007552 | Partitioned | `34 × 4` | 32 |
| wl3 | 170 | 0.007728 | Whole rows | `170` | 128 |
| wl4 | 14418 | 0.057104 | Streaming | `7209` | 256 |
| wl5 | 11832 | 0.048336 | Streaming | `5916` | 256 |
| wl6 | 64 | 0.007552 | Partitioned | `64 × 2` | 32 |
| wl7 | 16 | 0.007584 | Partitioned | `16 × 8` | 32 |
| wl8 | 10827 | 0.044864 | Streaming, odd tail | `5414` | 256 |
| wl9 | 8804 | 0.037856 | Streaming | `4402` | 256 |
| wl10 | 63 | 0.007552 | Partitioned | `63 × 2` | 32 |
| wl11 | 79 | 0.007584 | Whole rows | `79` | 128 |
| wl12 | 14509 | 0.057601 | Streaming, odd tail | `7255` | 256 |
| wl13 | 15 | 0.0075844999999999 | Partitioned | `15 × 8` | 32 |

- **Official B200 comparator.** [MEASURED] Live official feedback reports submission 107711 at 0.720692 SOL with 14/14 workloads timed and a public leader at 0.90406. Use 107711's full coverage and official workload results as the comparator for the current branch. The campaign associates 107711 with the earlier wide-warp sparse dispatch and one-row streaming candidate. Test the current sparse warp-local reduction and streaming weight reuse on B200 once coverage is established. Local correctness and profiling leave the official comparison open.
- **Targeted coverage replays.** [MEASURED] Submission 106673 reported `RUNTIME_ERROR` on wl7 (`a497c980-9e07-44cc-80c6-fc647ab29e84`) and wl8 (`d1337dc1-e869-4174-9dcc-0f68950d3fef`). Exercise the sparse partitioned grid on wl7 and the masked streaming tail on wl8. The latest completed and strongest incomplete trial in the live feedback, 107765, reported 0.6472 SOL with 13/14 workloads timed and `RUNTIME_ERROR` on wl5 (`cfddc087-69e0-4acb-a945-8cc6dff8afcf`). Replay wl5 to check the streaming specialization with a full final tile. Collect SM100 grader outcomes for these UUIDs and retain all official workloads in the gate.
- **Current candidate evidence.** [MEASURED, job 1795822895] The current delivery passed the local GB300 judge on 14/14 workloads. [MEASURED, job 1795825095] The wl0 GB300 launch profile showed a `7 × 16` grid, 32 threads per CTA, zero static and dynamic shared bytes, and zero spill load/store sectors. Capture the other regimes' launch and resource evidence at M0.
- **B200 residency estimate.** [ESTIMATE] CTA/warp/thread ceilings alone bound the starting partitioned, whole-row, and streaming configs to 32, 16, and 8 CTAs per SM respectively. Reduce those bounds by register and shared allocation rounding from the compiled SM100 specialization. Keep shared memory within 48 KiB per CTA without opt-in and within the 228 KiB per-SM budget, register allocation within 65,536 registers per SM and 255 per thread, and all HBM allocations within 180,000,000,000 bytes with runtime headroom (`prior/HARDWARE.md`). The largest workload accounts for 237,715,456 activation and destination bytes before weight reads, harness allocations, and cache effects. The partition cap controls sparse CTA replication. Streaming uses a regular nonpersistent grid.
