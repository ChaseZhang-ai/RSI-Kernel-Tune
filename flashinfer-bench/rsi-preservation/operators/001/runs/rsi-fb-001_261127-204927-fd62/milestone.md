# Fused Add + RMSNorm milestone

## 0. Problem statement and target

- **Operator** — Add hidden states and residual elementwise, then apply weighted RMS normalization independently per row. The frozen card fixes the hidden width and workload group listed in Worked Example. [Card definition](eval/leaderboard/problem.json)
- **References** — The board's frozen SOL-ExecBench `T_b` is the timing reference. The card's eager FP32 definition is the correctness reference. Use `gpu_entry.sh` with `eval/bench.py` for the gate and job probes for route evidence. This run's `arch_baseline.json` has an empty NCU baseline and `loop.toml` disables NCU collection. [Baseline](arch_baseline.json) [Runner](gpu_entry.sh)
- **Hardware** — Grade on B200 SM100/SM100a, with 148 SMs, 8 TB/s nominal HBM bandwidth and 5 PFLOP/s nominal dense FP8 throughput. FP8 throughput is a platform specification. This operator uses FP32 reduction. Develop and launch-check on GB300 SM103, with 152 observed SMs and the B200 scheduling cap. [ESTIMATE] Hardware specifications and launch bounds. [Hardware policy](prior/HARDWARE.md)
- **RSI stop** — The configured criterion below is 22.33% of the frozen `T_b` group baseline [ESTIMATE]. `T_b` is 0.0062792266902288955 ms over the complete group [MEASURED, B200 board baseline]. The stop applies to the same `cupti_kernel_span` window. [Baseline](arch_baseline.json) [Configured stop](student/governor_ledger.jsonl)
- **Official campaign goal** — Reach B200 SOL ≥ 0.721444 with full coverage. Seed submission 106232 is the best confirmed campaign artifact at 0.615563, with every workload timed [MEASURED, official B200 campaign]. The campaign score and the RSI stop are recorded independently. [Campaign ledger](prior/B200_CAMPAIGN.json)

target_ms: 0.0014023456
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype | Layout and access |
| --- | --- | --- | --- |
| `hidden_states` | `[B, H]` | BF16 | Dense row-major, read |
| `residual` | `[B, H]` | BF16 | Dense row-major, read |
| `weight` | `[H]` | BF16 | Dense, broadcast across rows, read |
| `output` | `[B, H]` | BF16 | Dense row-major, preallocated destination |

- **DPS interface** — `run(hidden_states, residual, weight, output)` writes the result on the caller's stream and preserves the inputs.
- **Math** — For each row `b` and column `j`, define `x[b,j] = FP32(hidden_states[b,j]) + FP32(residual[b,j])` and `m[b] = mean_j(x[b,j]²)`. The reference result is `BF16((x[b,j] × rsqrt(m[b] + epsilon)) × FP32(weight[j]))`. Use the fixed epsilon in Worked Example. [Card definition](eval/leaderboard/problem.json)

## 2. Decision DAG + phase order

| Phase | Order | Goal |
| --- | --- | --- |
| M0 | D0.1 → D0.2 → M0-gate | Establish the confirmed seed on the current lineage, including the routes implicated by previous B200 runtime failures and their reduction contracts. |

M0-gate is the prerequisite for later performance decisions. Begin evaluation from the workspace `kernel.py`, whose SHA-256 matches the confirmed seed in Worked Example. [Seed provenance](prior/SOURCES.json) [Campaign ledger](prior/B200_CAMPAIGN.json)

## 3. Decision details

### M0 — Establish the seed and verify route coverage

#### D0.1 — Validate the seeded fused reduction

- **Action** — Adopt the confirmed workspace seed as the fused single-launch foundation and certify its SM100 builds and GB300 launches through the public DPS entry point.
- **Purpose** — Establish full workload coverage on a known B200 artifact and isolate the reported runtime failures by recording each affected workload's dispatch route, build result, launch completion, and numerical verdict.
- **Trigger condition** — The lineage lacks an M0 reading. Prior official runtime errors identify the focused workloads in Worked Example. Use the current tree's selected routes and verify each alignment branch on those workloads.
- **Cost** — The small aligned route replicates the full-row statistic across CTAs that own disjoint output slices. The large aligned route reuses weights over a pair of rows and holds both rows' live values until normalization. CTA-local reduction state costs shared memory and a synchronization point on the native routes. Validation adds per-route build and probe work outside the timed call. The seed parameters and B200-safe bounds are in Worked Example and §5.
- **Depends on** — None.

[VERIFY: correctness] [SYNC: none] [GATHER: none] [PHASE: none]

| Contract group | Seed decisions |
| --- | --- |
| Algorithm contract | One fused kernel per call on the current stream. FP32 addition, square accumulation and normalization precede the BF16 output conversion. Each CTA completes its own row statistic and writes its assigned elements directly to the destination. The intermediate consumption-path ledger has no MMA-to-MMA operands. The only exchange is CTA-local reduction state with the lifetime of that CTA. There is no global intermediate or workspace. |
| Hardware architecture | Keep the seed's aligned small-row and paired-row routes and its existing Triton route for pointers outside the native alignment predicate. The native kernels use CTA-local inter-warp reduction and keep widened row values live through the normalization. The alignment-safe path owns a whole row per CTA. The Worked Example records the seed's launch geometry and dispatch starting values [ESTIMATE, seed source]. |

**Build self-checks**

1. Build the exact source intended for export for SM100, covering each executable kernel and the specializations selected by the focused workloads. Record target, source hash, route, build status, and available resource metadata. Check native and Triton paths independently. Use an SM103 build for the local launches.
2. On GB300, invoke the normal DPS entry point for each focused workload with aligned and deliberately offset contiguous BF16 buffers. Confirm which route actually executes, synchronize the caller stream to surface asynchronous errors, and compare each route's output with the card's reference and tolerance. Record launch and numerical verdicts separately.
3. File D0.1 with the certificate evidence for the verified seed tree. A passing seed may be filed with an evidence-only commit. Submit the acceptance row separately.

#### D0.2 — Certify the seed's per-route reduction contract

- **Action** — Record a route-matched probe of the delivered seed's shared-memory instruction families, issue dependencies, and segment live sets against the SM100 seed observations in Worked Example. An evidence-only decision commit is sufficient when the probe passes.
- **Purpose** — Complete D0.1's reduction contract before the M0 topology freeze so later decisions can identify the exchange and register pressure on the route they affect.
- **Trigger condition** — The D0.1 route certificate is available and the reduction probe is absent for the delivered tree. Include both native routes, the paired-row tail, and the Triton specializations with and without the output layout exchange.
- **Cost** — CTA-owned shared partials live from their first publication through the last reader. The blocking rendezvous and retained FP32 row fragments account for the exchange cost. The Triton output layout exchange, when selected, reuses the same shared allocation after the statistic retires and adds a reuse rendezvous and a publication rendezvous. Worked Example gives the exchange sizes and register bounds.
- **Depends on** — ⇐ D0.1.

[VERIFY: correctness]

The exchange contract covers the lowered kernel, including any output layout conversion introduced by Triton.

| CTA exchange and lifetime | Write family | Read family | Issue and synchronization dependency [MEASURED, SM100 seed cubins] |
| --- | --- | --- | --- |
| Native small-row statistic, through the output lanes' reads | Scalar FP32 `STS` | Vector `LDS.128` | Issue input and output-lane weight loads before the warp fold. Publish subgroup partials before the CTA `BAR.SYNC`. The output lanes read those same-pass partials after the rendezvous and finish the row statistic before normalization. |
| Native paired-row statistics, through each row's last reader | Scalar FP32 `STS` for each row | Vector `LDS.128` for each row | Issue both rows' inputs and the shared weight fragment before the warp folds. Publish both sets of same-pair partials before the CTA `BAR.SYNC`. The leading row's statistic is read and some leading-row scaling and weight preparation issue before the partner read. The partner read and store are bypassed on the tail after the common rendezvous. |
| Triton whole-row statistic, with the partial array reused for the final sum | Scalar FP32 `STS` for partials and final sum | Scalar FP32 `LDS` for partials and broadcast | After the local and warp folds, warp leaders publish this row's partials. The first CTA `BAR.SYNC` releases the reducing lanes to read and fold them. The reducing warp publishes the final sum in the same buffer. The second CTA `BAR.SYNC` releases the row lanes to reload that sum before normalization. |
| Triton output layout exchange when selected, from the packed output store to the layout consumer | Vector `STS.128` | Matrix `LDSM.16.M88.4` | The first epilogue `BAR.SYNC` retires all statistic readers before the shared buffer is overwritten. The next `BAR.SYNC` publishes this row's BF16 output fragments for the layout reload and final store. |

| Segment | Native small-row live fragments | Native paired-row live fragments | Triton whole-row live fragments |
| --- | --- | --- | --- |
| A — entry until the first shared partial store | Packed input fragments, their FP32 sums, output-lane weights and addressing temporaries. | Both rows' packed input fragments and FP32 sums, one reusable weight fragment and addressing temporaries. | Input and weight fragments, FP32 row values and addressing temporaries. |
| B — first partial store until the final reciprocal-square-root issue on the full path | Output-owned FP32 row values, weight fragments, partial reloads and addresses. | Both FP32 row fragments, weights being widened, leading-row scale and scaled values, partner partial reload and addresses. The tail bypasses the partner reciprocal-square-root issue. | FP32 row values, weight fragments and addresses across partial fold and final-sum broadcast. |
| C — final reciprocal-square-root issue through output, or until the layout reuse rendezvous | Row values, weights, scale, output address and BF16 pack fragments. | Both row epilogues' surviving values and scales, reused weights, addresses and packed outputs. | Row values, weights, scale, addresses and BF16 pack fragments. |
| D — layout reuse rendezvous through output, when present | — | — | Surviving FP32 multiply results during the remaining packs, then packed BF16 values, layout reloads and output addresses. |

- **Live-set check** — Pair each segment with its non-accumulator cap in Worked Example. End each converted fragment's upstream live range at its last use, including the FP32 fragment consumed by the final BF16 pack. If a segment spills, first retire dead conversion inputs and then remove redundant address or pack temporaries. If it still spills, report that segment as a contract miss and record a D0.1 schedule or live-set revision as an [ESTIMATE] candidate for a priced reopen.

#### M0 Gate

- [ ] Whole-machine smoke certificate [VERIFY: correctness]. On the delivered tree, lower and complete a synchronized GB300 launch at each real workload shape through `run`, covering every seed kernel in the delivery list. Include the focused alignment-route cases from D0.1. Record the smoke verdict separately from the numerical comparison.
- [ ] Architecture conformance [VERIFY: correctness]. Attach the route-specific SM100 build results, the focused GB300 route and numerical verdicts, and the available resource metadata checked against §5. A compile error, synchronized launch error, route mismatch, or card tolerance failure falsifies the corresponding contract.
- [ ] Reduction conformance [VERIFY: correctness]. Attach a D0.2 probe verdict for the delivered tree. Compare the SM100 build's shared write and read families, same-CTA producer/consumer ordering, and segment caps with the seed readings in Worked Example. Keep the disassembly and dataflow transcription as probe evidence. Fail the probe for an absent or extra shared exchange, a read or overwrite ahead of its required rendezvous, a segment over budget, or local spill. Use the D0.1 synchronized GB300 route and numerical verdicts for runtime coverage on the same tree. Use the frozen `T_b` for timing comparisons.
- [ ] Mechanism-verification line [VERIFY: correctness]. Use a warmed GPU activity trace of `run` with preallocated output to verify `kernel_count == 1` on each seed route [ESTIMATE, expected from the confirmed seed's dispatch]. Count kernels attributable to the call and record the selected kernel for the focused routes. Expected change from the seed is zero added launches. A missing, extra, or unexpected kernel fails the probe. The B200 timing reference supplies no launch-count profile, so record the trace as probe evidence. [Seed source](prior/submission.py) [Timing baseline](arch_baseline.json)
- [ ] Full-card correctness and timing [VERIFY: correctness]. Run the frozen workload group without a scope override. Require a passing card verdict and a valid device reading for every workload. Record each latency and the group geomean against the frozen `T_b` in §0 and Worked Example. M0 closes on coverage and the structural checks above. Apply the numeric stop separately.

| Gate ruling | Required record |
| --- | --- |
| PASS | One line with the result and `[MEASURED, job N]` evidence. |
| DEFERRED | For an applicable performance line, show the ref meets it under the same resource envelope, measured local levers fail to move it with a mechanism explanation, and a named later structural gate can close it. M0 is the final structural gate in this graph, so settle all applicable lines here. |
| INFEASIBLE | Supply the metric-by-metric ref comparison and apply the reachability rule in §6. |
| N/A | Remove a line when a runtime finding establishes that it is structurally inapplicable. |

## 4. Known dead ends

The current RSI ledger contains no measured decision attempts. The official runtime errors in Worked Example guide D0.1 coverage. [Run ledger](student/governor_ledger.jsonl) [Campaign ledger](prior/B200_CAMPAIGN.json)

## 5. Global correctness / performance gate

- **Correctness** — Require the card's SOL-ExecBench verdict for each workload under its seeded fresh-input rounds and integrity checks. The card requires at least 0.99 of output elements within `|actual − ref| ≤ 0.01 + 0.01 × |ref|` in each round, with output shape and dtype checks and numerical sanity checks [ESTIMATE, card acceptance settings]. A failed workload fails the group. [Judge](eval/leaderboard.py)
- **Resources** — Enforce the B200 ceilings during SM100 builds and local checks [ESTIMATE, hardware-policy bounds]. Limit shared memory to 48 KiB per CTA by default, 227 KiB with opt-in and 228 KiB in aggregate per SM. Limit registers to 255 per thread and 65,536 per SM, with at most 1,024 threads per CTA and 2,048 threads, 64 warps and 32 CTAs per SM. Use the portable 8-CTA cluster ceiling and require explicit SM100 support and opt-in for widths up to 16. Respect the 512-column TMEM ceiling per SM. Keep all process allocations within the 180,000,000,000-byte HBM budget with runtime headroom. Use the strictest effective residency limit. For scheduling resources sized by SM count, clamp `FK_TARGET_SMS` to the queried count when set and use the queried count otherwise. [Hardware policy](prior/HARDWARE.md)
- **Timing** — Use the card's locked-clock, cold-L2, full-group device timing. Check workload coverage and timer basis before calculating a ratio to `T_b`. A changed window basis cannot certify the RSI stop. Use local readings for validation and diagnostics. Use full-coverage official B200 readings for SOL comparisons and candidate selection. [Timed window](window.toml) [Judge](eval/leaderboard.py)

## 6. Rules

- **Delivery** — Choose commit granularity within the DAG. Build-phase decision commits are NEUTRAL and use local build checks and probes. Keep the gate as a separate ledger row. After green, an eligible gate may reuse the same tree's evaluated KEEP via the driver. Freeze the DPS signature and resource topology at M0.
- **Measurement** — Record one measurement per evaluated tree and attach its source with `[MEASURED]`. Use `[ESTIMATE]` for static expectations and configured bounds. Revert clear regressions outside declared companion-group intermediates and keep comparisons within the run's noise discipline.
- **Bundles** — Join bundled IDs with `+`, state shared budgets and knobs, and attribute a revert to the composite entry. Mount new high-risk mechanisms one at a time with a smoke probe after each mount. If the same bundle FAILs twice in a row, unbundle it and isolate the failing mechanism before retrying. Track any temporary conservative form via `[PLACEHOLDER: D<x>.<y> → <real form>]` and clear it with `[RESTORED: D<x>.<y>]` before gate acceptance.
- **L0 and integrity** — Read the current workspace `kernel.py`, permitted `prior/` files, the milestone, the frozen harness, and the applicable `hw_kb/` and installed DSL sources. Reuse prior code only under a permitting license. Read public material for mechanisms and independently certify those mechanisms on GPU per the KB rules. Oracle sources, equivalent upstream implementations and other branches are outside the student's reading scope. The harness rejects edits to protected evaluator files. L0 restricts the milestone to decisions and short interfaces. Online code and optimized oracle bodies are prohibited in the milestone, KB and probes. Preserve inputs, workload coverage, the timing protocol and official integrity checks.
- **INFEASIBLE** — Compare each failed metric with the reference at the same resource envelope. A metric met by the reference within that envelope supplies reachability evidence. The run stops through meta diagnosis `cause_class: INFEASIBLE` only when reachability is BLOCKED and `floor_opt > 1.20 × target` [ESTIMATE, driver decision rule].

### Tightness rules for performance metric lines

```text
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
```

## Worked Example

- **Card constants** — `H = 2048` and `epsilon = 1e-6` [ESTIMATE, fixed values from the card definition]. Inputs and output use BF16 storage. [Card definition](eval/leaderboard/problem.json)
- **Seed identity** — `e8cdfd8fd54725feb46ea6ad91cf93308ad89851a3657ba5dd1fee3ca252e44d` is the SHA-256 of the current kernel and official seed 106232, which timed 7/7 [MEASURED, source hash and official B200 evaluation]. [Seed provenance](prior/SOURCES.json) [Campaign ledger](prior/B200_CAMPAIGN.json)

| Card workload | Batch `B` [ESTIMATE, card input] | B200 board `T_b` (ms) [MEASURED] | Aligned seed dispatch [ESTIMATE, seed source] |
| --- | ---: | ---: | --- |
| wl0 | 6 | 0.003280 | Small-row, 2 CTAs per row |
| wl1 | 1 | 0.003264 | Small-row, 16 CTAs per row |
| wl2 | 34 | 0.0031995 | Small-row, 2 CTAs per row |
| wl3 | 79 | 0.003072 | Small-row, 2 CTAs per row |
| wl4 | 16254 | 0.0385445 | Paired-row, up to 2 rows per CTA |
| wl5 | 12383 | 0.0318875 | Paired-row, up to 2 rows per CTA, with a final partial pair |
| wl6 | 64 | 0.002976 | Small-row, 2 CTAs per row |

- **Launch geometry** — Native routes use 128 threads per CTA. The aligned small-row route uses 64 bytes of explicit CTA-local partials, and the aligned paired-row route uses 32 bytes. The seed requests a preferred cluster width of 4 for the aligned singleton and the smaller even batches listed above, with a base cluster width of 1. Any pointer failing 32-byte alignment selects the Triton whole-row route with 4 warps per CTA [ESTIMATE, static seed settings]. Check total resource usage from each available compiled artifact. [Seed source](prior/submission.py)
- **Reduction evidence (D0.2)** — Patch-time offline SM100 builds of the seed above used NVRTC 13.2 for the native pair of kernels, Triton 3.6.0 for the fallback, and `nvdisasm` 13.1.115 for instruction families, order and live GPR counts [MEASURED, seed build and disassembly]. The Triton alignment mask is the compiler's 16-byte divisibility bitset in pointer order `hidden_states, residual, weight, output`, least significant bit first. All 16 masks were compiled. Masks 1–7 add the BF16 layout exchange over the statistic allocation and use 4,096 dynamic shared bytes per CTA. Mask 0 and masks 8–15 use 16 dynamic shared bytes per CTA. Neither native route nor any Triton mask emitted local spill loads or stores [MEASURED, seed cubins and metadata]. The synchronized GB300 seed probe passed the aligned card launches and the focused offset cases, including a layout-exchange case [MEASURED, GB300 seed probe]. [Seed source](prior/submission.py) [Seed route certificate](student/status.jsonl)

| Seed route | CTA shared exchanges and blocking rendezvous [MEASURED, SM100 cubins] | A | B | C | D |
| --- | --- | ---: | ---: | ---: | ---: |
| Native small-row | Four FP32 partials per warp, 64 bytes, one rendezvous | 43 | 46 | 36 | — |
| Native paired-row | One FP32 partial per warp per row, 32 bytes, one rendezvous | 56 | 58 | 56 | — |
| Triton whole-row, statistic only | One FP32 partial per warp, then final-sum broadcast in the same buffer, two rendezvous | 46 | 43 | 40 | — |
| Triton whole-row with output layout exchange | Same statistic exchange and two further rendezvous for shared reuse and BF16 publication | 41 | 40 | 40 | 22 |

- **Register budget derivation (D0.2)** — Columns A–D are the segment maxima of live 32-bit per-lane GPRs from `nvdisasm --life-range-mode count` on the SM100 seed cubins, maximized across the applicable masks and paths [MEASURED, static liveness]. Use those maxima as conservative non-accumulator caps [ESTIMATE]. The count charges the FP32 square-sum accumulators to the bound as well, so it upper-bounds the non-accumulator subset without relying on a compiler-assigned register count. Use the existing §5 resource checks on the compiled allocation. Use the per-workload `T_b` table above for latency.
- **Focused route cases** — For `wl6` (batch 64) and `wl3` (batch 79), the aligned native grid contains 128 and 158 CTAs respectively, with base cluster width 1 and no preferred cluster request. These are finite work grids. The offset-buffer check should select the Triton route with 64 or 79 row CTAs respectively [ESTIMATE, seed dispatch]. For both workloads, check both routes through `run` and record SM100 build status, GB300 launch and numerical verdicts, kernel identity and the activity count. [Seed source](prior/submission.py) [Card definition](eval/leaderboard/problem.json)
- **Failure evidence** — Submission 107502 timed 5/7 and reported `RUNTIME_ERROR` on `wl3` and `wl6` with empty error detail. The same status appeared on `wl3` in 107456 and on `wl6` in 106670. Submission 107478 timed 7/7 at 0.538098 [MEASURED, official B200 campaign]. Submission 107572 is pending in the campaign snapshot and already explores single-launch Triton routing with whole-row CTAs and four-row streaming. [Campaign ledger](prior/B200_CAMPAIGN.json) [Workload map](prior/baseline-b200.json)
