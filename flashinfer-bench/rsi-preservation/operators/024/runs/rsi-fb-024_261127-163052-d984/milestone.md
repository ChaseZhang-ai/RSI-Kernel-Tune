# rsi-fb-024 milestone

## 0. Problem statement and target

- Destination-passing BF16 RMS normalization across the hidden dimension with a weight vector shared by the rows. The official workload group is in the Worked Example.
- Use the FP32 definition in `eval/leaderboard/problem.json` for numerical truth. Use `eval/bench.py --mode all` with the unchanged card runner. The card profiler entry point is `eval/ncu_run.py`.
- [MEASURED, `arch_baseline.json`] The architecture timing anchor is the official B200 scoring baseline `T_b`, with a group geometric mean of 0.009170267872262413 ms in the CUPTI device span. The run's device-window stop threshold comes from `student/governor_ledger.jsonl`.
- [MEASURED, `prior/B200_CAMPAIGN.json`] Match or exceed the official B200 leader's SOL of 0.815575 with all 7 workloads timed. The confirmed starter scored 0.677491 with 7/7 timed on submission 106629. Official SOL is separate from the RSI device-time stop threshold.
- Grade on B200 SM100/SM100a. Use GB300 SM103 for local compilation, correctness and dispatch checks under the locked card runner. Apply the ceilings in `prior/HARDWARE.md` to every candidate. Use official B200 evidence and the B200 resource model to rank candidates.

target_ms: 0.0012134203
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Dtype and access |
|---|---|---|
| `hidden_states` | `[B, H]` | BF16 CUDA input, read-only, caller's strides |
| `weight` | `[H]` | BF16 CUDA input, read-only, caller's stride |
| `output` | `[B, H]` | BF16 CUDA destination, caller-allocated with caller's strides |

- `run(hidden_states, weight, output)` writes the entire logical destination on the active stream. An empty batch is a no-op.
- For FP32 values \(a_{r,c}\) and \(w_c\) of the inputs, the row mean square is \(m_r = \sum_c a_{r,c}^2/H\). Each output is the BF16 conversion of \((a_{r,c}/\sqrt{m_r+\varepsilon})w_c\). The fixed width and epsilon are in the Worked Example.

## 2. Decision DAG + phase order

- **M0 — B200-confirmed public dispatch.** Preserve the starter's fused computation and establish that the public entry selects a valid specialization for the whole card.
- **Order** `D0.2 → D0.3 → M0-gate`. Establish the public dispatch, then certify the CTA schedule and live-set budget of its specializations. Submit the closing gate row separately.
- **Reference anchors.** `arch_baseline.json` supplies time anchors without NCU readings. The launch predicate is derived from the exact B200-confirmed starter's public dispatch and checked with a GPU launch trace. The official coverage anchor is submission 106629.

## 3. Decision details

### D0.2 Public Triton dispatch and workload coverage

- **Action** — Keep the public entry wired to the B200-confirmed workspace starter's fused Triton paths. Select the row-shard path for contiguous small batches, the streaming row path for eligible large contiguous calls, and the stride-aware full-row path for the remaining layouts. Use the regime conditions and starting launch values in the Worked Example.
- **Purpose** — Give each logical output element one CTA owner and preserve a complete FP32 row statistic in every branch. Keep a runnable public path for the smallest official workload and cover every official workload through the same destination-passing entry.
- **Trigger condition** — The current trajectory is empty and the public dispatch decision is missing. Start with the official workload that previously returned a runtime error, identified in the Worked Example. Compile, invoke `run` with the real card inputs and caller-provided output, synchronize, and log the selected specialization and launch geometry in a GPU build self-check. Use the unchanged card setup, including shifted buffers when exercising timing. Verify eligible stream, odd-tail and alignment/stride fallback behavior when checking the reachable branches, without changing the official workload set. Cross-check the reachable specializations for SM100 using the export's launch conditions.
- **Cost** — [ESTIMATE, starter topology] Output sharding repeats the row-statistic computation and activation reads across CTAs to expose parallel work when there are few rows. Streaming assigns multiple complete rows to a CTA, requires its alignment contract, and must bound the final tile's writes. The remaining layout path honors caller strides. Check compiled register and shared-memory use, including reduction scratch, against the B200 residency envelope. A launch failure, wrong branch or incomplete output coverage falsifies the dispatch hypothesis. Only the exact candidate's official reading establishes its B200 coverage and score.
- **Depends on** — None. The checked-in starter supplies the fused row and streaming paths.
- [VERIFY: ncu-direct] Check the selected kernel, grid and CTA size with a GPU launch trace or the card profiler. Report compiled resource metadata for each reached specialization. Use a same-tree smoke probe and its driver verdict even if the existing dispatch already meets the contract.
- **Resource topology** — Keep the full FP32 row reduction and weighting within each CTA and write BF16 directly to the destination. Output shards recompute their own complete statistic and own disjoint columns. Stream CTAs own independent rows, with stores confined to valid rows. Live row or output-shard values span the reduction and are consumed by scaling before the store. Use compiler-managed registers and reduction scratch within the B200 ceilings.
- **Intermediate consumption-path ledger** — None. CTA-local reductions use compiler-managed scratch. The starter uses no cross-kernel statistic, explicit staging buffer or tensor-memory allocation.
- [SYNC: none] Reduction exchanges stay within the CTA, with no producer-to-consumer role handoff.
- [GATHER: none] Tensor addresses derive from logical coordinates, strides and shape bounds.
- [PHASE: none] Each CTA completes its own output without a phase exchange with other CTAs or consumer roles.

### D0.3 CTA issue order and segmented register budget

- **Action** — Pair each dispatch specialization's CTA-local load, FP32 reduction and BF16 store schedule with the live fragments and non-accumulator register caps below. Use the issued order of the compiled starter and the per-specialization budgets in the Worked Example.
- **Purpose** — Preserve the activation fragments across the reduction and bound the overlap of activation, weight and address values. Each CTA finishes its own FP32 statistic before scaling its output.
- **Trigger condition** — Once the dispatch smoke identifies the reached specializations, collect the issue order and live-range report on the same starter source. Use the official card and the alignment, stride and row-tail cases exercised by the dispatch smoke. Compare any additional specialization under identical compile options and argument layout using the same starter as the reference.
- **Cost** — Output shards carry their own activations across the statistic and fold in transient activations from the other shards. The streaming path holds activation fragments through the reduction and brings weights into the epilogue. The Worked Example accounts for register and shared-memory use. [ESTIMATE, live-range yield order] If a segment exceeds its cap or spills, first retire consumed addressing and temporary unpack values, then shorten the lifetime of converted results up to their next use. If the cap or spill check still fails, report the failing specialization and segment as a contract miss.
- **Depends on** — ⇐ D0.2. The dispatch establishes the CTA ownership and selects the specialization whose budget applies.
- **Load and unpack** — Each row CTA issues activation loads for its assigned row and keeps the output-owned activation fragment. Sharded CTAs also issue activation loads for the other shards of that row to supply their statistic. A stream CTA issues packed activation loads for its own rows, using a bounded load row on the odd tail. Live non-accumulator fragments are activations or their FP32 unpack values, address and index values, and any alignment or tail state.
- **FP32 reduction** — Row CTAs fold squares within each thread, reduce within warps and exchange FP32 partials through CTA shared scratch. Weight loads for the owned outputs issue during the warp reduction. The stream CTA folds packed pairs into FP32 lane partials, then reduces independently for each row with CTA-local exchange. It issues weight loads after the row reciprocal RMS is available. The live set includes retained output activations and addressing, plus the issued weight fragment on the row paths. Temporary activation values used only for statistics expire after their last square. The shared partials and their register fragments expire as the row scale is formed.
- **Scale and store** — Apply the FP32 row scale, multiply by the owned or row-broadcast weight, narrow to BF16 and store the owned output. The streaming tail predicates the destination store. Live fragments are the row scale, the unconsumed activation and weight fragments, the result being narrowed, the packed output awaiting store, and output-address or tail state. Narrowing ends the corresponding FP32 result's live range. The measured misaligned-output fallback exchanges packed BF16 results through compiler-owned CTA shared scratch before scalar stores.
- [VERIFY: ncu-direct] Use a same-tree smoke probe and the launch trace to report allocation, shared scratch and local memory for each exercised specialization. Pair the launch report with the compiled segment order and register-liveness accounting from the Worked Example. Compare register ceilings within the matched local toolchain and device.

### M0-gate

- [ ] **Entry prerequisite.** Obtain a whole-machine smoke certificate on the delivered tree with `PROBE_REQUEST: notes/<name>.py`. Start with the priority workload in the Worked Example, then launch and synchronize the public entry on every other real card workload. Require the driver's `PROBE PASS max_diff=n/a` and a log of the exercised workloads. Numerical judgment belongs to the full card gate.
- [ ] [VERIFY: correctness] Run the unchanged full card gate on the same tree. Require every workload to pass the card judge and integrity checks and produce a valid timing row.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] [ESTIMATE, launch footprint derived from the starter matched to submission 106629] Require one fused GPU kernel per nonempty public call, with the branch, grid and CTA size from the Worked Example for the actual argument layout. Observe kernel identity and launch dimensions using NCU or the GPU probe's CUDA activity trace and launch metadata. Missing or extra launches or a geometry mismatch falsify the dispatch contract even when outputs pass. Check compiled resource use against `prior/HARDWARE.md`.
- [ ] [VERIFY: ncu-direct] In the same-tree smoke report, require `regs_per_thread` at or below the matching allocation ceiling in the Worked Example on the same local toolchain and device, with zero per-thread local memory as on the measured starter. The probe verdict must confirm D0.3's issue relations and non-accumulator caps. Attach the segment-order transcription and peak counts for each exercised specialization as report evidence.
- **Close.** Submit `M0-gate` separately and record the device geometric mean next to the baseline in §0. The smoke, correctness and dispatch predicates decide M0 closure. The device-time stop threshold remains a separate run condition.
- **Official promotion.** After the local gate, link the source SHA-256 of the exact export to the coordinator's official B200 result. [MEASURED, submission 106629] The coverage anchor is 7/7 timed. Require 7/7 timed and a valid correctness and integrity verdict for the exact candidate before promotion. Reuse verified official evidence only for the matching hash. For any missing workload, report its UUID, verdict and available detail, and keep the strongest confirmed B200 artifact as the incumbent. Compare eligible candidates with the incumbent and leader using official SOL.
- **Four-state ruling per line.** Record a clean PASS on one line with [MEASURED, job] or the matched official submission. Remove a line as N/A only if it proves structurally inapplicable at runtime. DEFERRED requires measured reachability under the same reference envelope, measured local nonresponse with a mechanism explanation, and a named receiving gate with a falsification test. Correctness, architecture conformance and official coverage are rigid. The last gate settles every deferred line. Use §6 for INFEASIBLE.

## 4. Known dead ends

| Delivery | Symptom and trigger | Retry precondition |
|---|---|---|
| Archived `D0.1+D0.2` bundle, iteration 0, export `e929de324e43a1f83deaf5e01ad6e85f78294ca98b46f85678daad9325f114c2` | [MEASURED, archived `student/status.jsonl` and official submission 106672] Local GB300 correctness passed. Official B200 timed 6/7 and returned `RUNTIME_ERROR` with empty detail on the priority workload in the Worked Example. The runtime cause and effects of individual bundle members are unresolved. | Use the B200-confirmed dispatch as the starting tree. Investigate the failing workload before retrying that combination and verify full official coverage on the exact new artifact. |

## 5. Global correctness / performance gate

- **Correctness.** Use the unchanged full SOL-ExecBench judge. Its default tolerances are in the Worked Example. Preserve type, dtype, shape, nonfinite, all-zero and integrity checks.
- **Performance.** Use the complete workload group's device-span geometric mean for the RSI stop comparison, and the official complete-group SOL for B200 ranking. Preserve the card's shifted buffers, cold L2, locked clocks and per-call device timing window.
- **Health.** Resolve launch errors and geometry discrepancies at the dispatch branch and specialization. Check reduction axis, denominator, epsilon, weight broadcast and destination ownership for numerical misses. Apply the B200 shared-memory, register, residency, cluster, TMEM and HBM limits in `prior/HARDWARE.md`. For any persistent grid, SM-scaled split count or per-SM workspace, clamp `FK_TARGET_SMS` to the queried device count and use that count when the override is absent.

## 6. Rules

- Deliver dependency-respecting slices. Build-phase slices get compile and local probe self-checks and a NEUTRAL record. After green, record one whole-machine reading per changed tree and reuse the reading for an unchanged tree. File gate rows separately and freeze the signature and resource topology on M0 acceptance.
- Keep the post-green performance watermark within measurement noise and revert clear independent regressions. Join bundled decision IDs with `+`, log shared knobs and budgets, and assign the verdict to the bundle. Unbundle before retry unless the original precondition changed. Mount new launch-sensitive mechanisms individually with a smoke certificate per mount. If the same multi-decision bundle FAILs twice in a row, unbundle it and temporarily use a conservative form only if needed, tracking `[PLACEHOLDER: decision → real form]` and clearing it with `[RESTORED: decision]` before closure. Use a declared step package when a coupled restoration requires phased delivery.
- Mark observations [MEASURED, job] and expected quantities [ESTIMATE], with their sources. Cite the input defining each configuration value.
- Read the checked-in starter, supplied `prior/` evidence and sources, card, local DSL documentation and operator-agnostic `hw_kb/`. Work from the checked-in starter. The `prior/` manifest records an unknown mirror license, so importing from that mirror requires a license permitting reuse. Oracle source and equivalent optimized external implementations are outside the read set. Online source code may be studied for mechanisms under the run's rules and may never be copied into a milestone, KB or probe. The driver rejects prohibited source reuse and harness changes.
- An INFEASIBLE ruling requires a metric-by-metric reference comparison and measured attempts. A metric the reference meets in the same envelope cannot support it. The driver stops only on a meta diagnosis of `INFEASIBLE` with reachability BLOCKED and a proven floor above the target by the required margin.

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

- [ESTIMATE, exact definition constants in `eval/leaderboard/problem.json`] `H = 2048` and `ε = 1e-6`.
- [ESTIMATE, exact default judge configuration in `eval/leaderboard.py`] `atol = rtol = 0.01`, with matched fraction at least `0.99` for `|out − ref| ≤ atol + rtol × |ref|`.
- [MEASURED, `prior/B200_CAMPAIGN.json` and official submissions 106629 and 106672] The confirmed starter's SHA-256 is `f21be2479b207d02f46262624afc51df8db7e4398949a189fb655c0ca0b31b53`. Smoke priority is `wl1`, `B = 1`, UUID `b8b3dda7-8959-4a11-bd6a-59863bc6fffc`, the workload that failed in the archived export.
- [ESTIMATE, exact starting settings from the confirmed `kernel.py`] Select the first matching dispatch regime below for a nonempty call. A shard owns `H / shards` output columns, and each shard computes the statistic over all `H` columns. The stream path requires all tensors to be contiguous, all three pointers aligned to 32 bytes and queried compute capability major version at least 10. Its partial last tile bounds the row read and predicates invalid stores. The starter uses one configured stage and disables FP fusion in both launch paths.

| Argument regime | Selected specialization | Grid | Warps per CTA |
|---|---|---|---:|
| Contiguous, `B ≤ 6` | `_rms_rows`, 4 output shards per row | `(B, 4, 1)` | 8 |
| Contiguous, `6 < B ≤ 34` | `_rms_rows`, 4 output shards per row | `(B, 4, 1)` | 4 |
| Contiguous, `34 < B ≤ 79` | `_rms_rows`, 2 output shards per row | `(B, 2, 1)` | 4 |
| `B > 79` and stream conditions hold | `_rms_stream`, 2 rows per CTA | `(ceil(B / 2), 1, 1)` | 8 |
| Other nonempty calls | `_rms_rows`, 1 full row per CTA with caller strides | `(B, 1, 1)` | 4 |

- [MEASURED, exact submission 106629 source hash above, locked GB300 `notes/dispatch_smoke.py` launch capture and cubins, Triton 3.6.0 and `nvdisasm` 13.1.115] D0.3's issue order and the ceilings below come from local SM103 builds of the B200-confirmed starter. Count live 32-bit per-thread GPRs at each instruction using the disassembler's liveness output. Exclude words live solely as FP32 square-sum partials, including cross-lane reduction temporaries. Count address words, output fragments and row scale in the working set. The segments run from entry up to the first square, from the first square through reciprocal RMS, and from the following instruction through the destination stores. Each cap is the observed maximum within that segment. The separate allocation ceiling comes from the launch trace. All listed launches reported zero local bytes per thread. The misaligned-output cubin used 4,096 bytes of shared scratch with vector writes and matrix-fragment reads for its packed output exchange. The other launches used 16 or 32 bytes of shared reduction scratch as shown below.

- [ESTIMATE, logical tile elements divided by CTA threads from `kernel.py`] The tile fragment column gives the number of output-owned activation elements and corresponding weight elements per thread. Each stream fragment has eight BF16 pairs and its lane square sum uses two paired FP32 accumulator chains before folding to a scalar. In a sharded row CTA, each other shard contributes one statistic-only fragment of the same logical width.

| Exercised specialization | Tile fragment, elements/thread per operand | Load / unpack cap | FP32 reduction cap | Scale / store cap | Allocation ceiling, registers/thread | Shared bytes/CTA |
|---|---:|---:|---:|---:|---:|---:|
| 4 shards, 8 warps (`wl0`, `wl1`) | 2 | 14 | 14 | 9 | 18 | 32 |
| 4 shards, 4 warps (`wl2`) | 4 | 16 | 16 | 13 | 22 | 16 |
| 2 shards, 4 warps (`wl3`, `wl6`) | 8 | 18 | 20 | 20 | 25 | 16 |
| 2 rows, even stream tile (`wl4`) | 16 | 19 | 26 | 29 | 32 | 32 |
| 2 rows, odd stream tile (`wl5`, odd-tail smoke) | 16 | 21 | 27 | 30 | 32 | 32 |
| Full-row fallback, 16-byte-aligned input | 16 | 22 | 31 | 34 | 38 | 16 |
| Full-row fallback, input offset by one BF16 element | 16 | 21 | 31 | 34 | 39 | 16 |
| Full-row fallback, weight offset by one BF16 element | 16 | 27 | 38 | 36 | 45 | 16 |
| Full-row fallback, output offset by one BF16 element | 16 | 24 | 32 | 34 | 39 | 4,096 |
| Full-row fallback, column stride 2 on input, weight and output | 16 | 24 | 40 | 42 | 48 | 16 |

- Workload axes are fixed card inputs. Time anchors in ms are [MEASURED, `eval/leaderboard/problem.json`, B200 board snapshot].

| Workload | Batch size `B` | Board `T_b` | Board `T_SOL` |
|---|---:|---:|---:|
| wl0 | 6 | 0.005184 | 0.0004 |
| wl1 | 1 | 0.006272 | 0.0004 |
| wl2 | 34 | 0.0051045 | 0.0004 |
| wl3 | 79 | 0.005088 | 0.0005 |
| wl4 | 16254 | 0.0401125 | 0.0178 |
| wl5 | 12383 | 0.03184 | 0.0136 |
| wl6 | 64 | 0.0050565 | 0.0005 |
