# rsi-fb-010 milestone

## 0. Problem statement and target

target_ms: 0.0088362181
target_window: device

- Deliver the FlashInfer FP16 projection GEMM through the card's destination-passing entry. The Worked Example gives the official workload group and launch parameters.
- [MEASURED, `arch_baseline.json`] The SOL-ExecBench scoring reference `T_b` has a B200 device-time geomean of 0.021029904675352106 ms over the full group. Use the card's one-call CUPTI kernel-span timing and eager matmul correctness judge. See `window.toml` and `eval/leaderboard.py`.
- [MEASURED, `task.toml` and card `t_sol_ms` values] The configured target is the rounded board SOL-time geomean. [ESTIMATE, target divided by measured `T_b`] It is 0.420174× the reference geomean. The official SOL and coverage goals are in the Worked Example.
- Target B200 SM100/SM100a. Use locked-clock GB300 SM103 for compilation, launch and correctness checks, and diagnostic timings. Use official B200 results for candidate coverage and speed.
- [ESTIMATE, `prior/HARDWARE.md` specification ceilings] Apply 48 KiB static/default or 227 KiB opt-in shared memory per CTA and 228 KiB total per SM, with padding and concurrent buffers counted. Apply 255 registers per thread, 65,536 registers per SM, 1,024 threads per CTA, and per-SM limits of 64 warps, 2,048 threads and 32 CTAs. Apply the 512-column TMEM limit across resident CTAs with allocation rounding. The portable cluster ceiling is 8 CTAs. Budget inputs, outputs, harness, and all other allocations within 180,000,000,000 HBM bytes with runtime headroom. Use the strictest effective residency limit.
- Size persistent work with the real queried SM count clamped by `FK_TARGET_SMS` when set. Keep the export portable and derive the device architecture at runtime.

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Type and role |
| --- | --- | --- |
| `A` | `M × K` | FP16 activation input, output position by reduction index |
| `B` | `N × K` | FP16 weight input, output channel by reduction index |
| `C` | `M × N` | FP16 caller-provided destination |

- `C[i,j] = Σₖ A[i,k] B[j,k]`.
- `run(A, B, C)` writes into the supplied destination and respects the card's supported layouts and strides.

## 2. Decision DAG + phase order

| Phase | Decision order | Closing gate |
| --- | --- | --- |
| M0 | `D0.1` establishes seed-based launch and workload coverage, then `D0.2` verifies the inherited persistent schedule and its live-set budget | `M0-gate` |

- [MEASURED, `arch_baseline.json` and `loop.toml`] The reference has group device timings. Its NCU signature is unavailable in this run. Use launch observation and a correctness probe for the dispatch mechanism.

## 3. Decision details

### M0 — Launch and workload coverage

### D0.1 — Isolate explicitly masked row-tail dispatch [VERIFY: correctness]

- **Action** — Starting from the exact checked-in seed, route the named descriptor-eligible partial-row cases through its existing explicitly row-masked, stride-aware Triton GEMM in an isolated dispatch comparison.
- **Purpose** — Test whether explicit row bounds recover official timing for the reported short-row failures and establish a fully covered foundation for speed tuning.
- **Trigger condition** — The latest official trial reported runtime errors on the partial-row cases in the Worked Example. Compare the seed and row-tail-only candidate with the seed's original large-row route in both. Use the campaign's separate large-row-only result as the other control. Once the row-tail-only route passes local smoke and correctness checks, prepare its combination with the recorded large-row exception as a distinct candidate if the large-row workload still needs coverage. The worked cases give the exact variant settings. Keep dispatch keyed to the named cases.
- **Cost** — [ESTIMATE, seed launch topology] The targeted calls use a nonpersistent output-tiled grid, with possible extra CTA scheduling and weight rereads. They reuse the seed's arithmetic and require no new global scratch. Check compiled resources against §0. A wrong route, damaged destination guard, launch failure, incorrect result, or missing official timing falsifies the corresponding coverage claim.
- **Depends on** — None.

| Contract | D0.1 scope |
| --- | --- |
| Algorithm and precision | One kernel for each nonempty call, FP32 accumulation and direct FP16 destination write. The intermediate ABI and MMA-to-MMA consumption-path ledger are both empty. |
| Masked route | One CTA owns each output tile. Affine stride addressing uses zero-filled invalid activation rows and suppresses stores outside the logical destination rows. The CTA-local accumulator survives the reduction, with compiler-managed operand staging and no inter-CTA workspace. [SYNC: none] [GATHER: none] [PHASE: none] apply to this route's explicit topology. |
| Dispatch contract | Preserve empty-input behavior and compatibility-route precedence. Verify each candidate's selected kernel and grid through the normal entry. Inherited routes use the seed's launch configuration, including its operand and accumulator rings, staged epilogue and SM-clamped grid on the persistent path. |

### D0.2 — Verify the inherited persistent issue order and live-set budget [VERIFY: ncu-direct]

- **Action** — Before closing M0, record a same-tree diagnostic proving the inherited persistent route's issue order and segmented live-set budget below.
- **Purpose** — Preserve the overlap between operand supply, tensor-core issue and output handling when dispatch changes. Identify the wait target and register cost together so a correct but serialized pipeline cannot satisfy the topology check.
- **Trigger condition** — Run after D0.1 on the exact delivery tree wherever the normal entry still selects the persistent route. [ESTIMATE, measured seed topology below] Expect the retained route to preserve the same tile-relative waits and live-set bounds. Use the largest multi-tile workload that selects this route in both the seed and delivery for the paired NCU check. Reference equivalence remains unverified because the official B200 baseline supplies timing only.
- **Cost** — The diagnostic needs lowered code and a local profile. Each MMA chain carries FP32 state in TMEM. The epilogue's transient readback and pack is the peak register segment. If local-memory spill appears, first shorten address and phase temporaries, then shorten readback and pack lifetimes while preserving the waits and release points. If spill persists or a wait targets a different tile, report the contract miss before M0 closure.
- **Depends on** — ⇐ D0.1.

Let `t` be the CTA-local output-tile ordinal, `q` the CTA-local reduction-beat ordinal across output tiles, `S` the operand-ring depth, and `A` the accumulator-ring depth. The paired rows transcribe the [MEASURED, exact seed lowered PTX and SM103/SM100 disassembly, Worked Example] compiled order and the live fragments it permits. The caps are the measured peaks in the Worked Example. Count live per-thread GPR words including transient FP32 readback, with uniform register words tracked separately. The resident TMEM accumulator is outside that GPR bill.

| Segment | Issue order, overlap and wait target | Coexisting fragments and working-set cap |
| --- | --- | --- |
| Operand supply | The producer waits for release of beat `q-S` from the previous use of the slot before starting both operand transfers for `q`. Ready for `q` requires both transfers. The initial empty phase permits filling up to `S` slots ahead, with the first MMA beat requiring only its own operand pair ready. Later operand address, handshake and copy work can run while earlier MMA beats are in flight, including across an output-tile boundary. | Operand payload stays in the shared ring. Transfer coordinates and descriptors, slot/phase state and address temporaries coexist. Use the supply cap. |
| MMA issue and commits | At output-tile entry the MMA role waits for epilogue release of `t-A` from the previous use of that accumulator slot. The initial empty phase satisfies first use. For beat `q` it waits for the producer's ready signal for that same beat, then issues the FP16 MMA atoms into the current TMEM tile. The beat commit releases operands for `q` after consumption. The output-ready commit follows the final beat of `t`. Earlier beats may remain in flight during later beat preparation and issue. | The current TMEM tile, shared operand descriptors, MMA descriptors and slot/phase, loop and address state coexist. Use the MMA cap for the register working set. |
| Epilogue readiness | Wait for the current epilogue tile `t` to finish its MMA chain before reading TMEM. With a second accumulator slot, readiness and drain for `t` can overlap the MMA chain for `t+1`. With a single slot, `t+1` waits for the epilogue release below. | Completed FP32 TMEM state, output coordinates and slot/phase state coexist. Use the readiness cap. |
| Readback, conversion and staging | The TMEM load wait covers readbacks of `t`. Readback and conversion of `t` may run before the output-stage reuse wait for the previous store `t-1`. That wait protects the shared stage before any write for `t`. With a second accumulator slot, this readback and pack can overlap the next tile's MMA chain. | Pending FP32 readback fragments, packed FP16 fragments of `t`, and addressing state may coexist while the prior store owns the shared stage. Each conversion ends the upstream FP32 fragment's register lifetime. Use the conversion and staging cap. |
| Release, store and drain | Release the accumulator for `t` after staging its FP16 values. Publish the shared stage and issue its asynchronous store, which may overlap the MMA chain for `t+1` at either accumulator depth. The exit wait drains the last issued store's read of the shared stage. | Store coordinates, descriptors and handshake state coexist with the staged FP16 output. The FP32 readback and packed register fragments have ended by release. Use the store and drain cap. |

#### M0-gate

- **Prerequisite** [VERIFY: correctness] — On the exact delivery tree, obtain a whole-machine smoke certificate before submitting the gate row. Launch through the normal entry at every official workload's real shape and synchronize after each call. Check a representative supported strided view. Record per-workload completion and the GPU probe verdict.
- **Mechanism-verification line** [VERIFY: correctness] — Record observed kernel symbols and grids for seed and candidate under the same SM cap. [ESTIMATE, seed dispatch and Worked Example tile arithmetic] Require the masked launch on every designated case at its predicted grid and zero route mismatches elsewhere. In the row-tail-only control, verify the seed launch on the large-row case. Verify that padded destination guard rows remain intact on the masked partial tiles and that the logical outputs pass the card judge. A mechanism miss keeps the gate open regardless of aggregate timing.
- **Mechanism-verification line** [VERIFY: ncu-direct] — For D0.2, record a probe verdict for the segment bounds and tile-relative waits on the exact delivery, with lowered-code observations in the probe report. Compare `tensor_pct` and local-load/store spill sectors on the same retained persistent workload and GB300 profiling job. [ESTIMATE, same-job seed control and Worked Example] Require `tensor_pct` at least 90% of the seed reading and zero spill sectors. This floor allows local variation while screening for lost overlap. Use the reading for topology diagnostics. Official B200 timing and coverage govern the official result.
- **Architecture conformance** [VERIFY: correctness] — Verify the single-kernel destination-passing route, compiled specialization footprints against §0 including concurrent residency, the persistent grid cap, and an SM100 build of the export. Record launch footprints from compiled metadata where available.
- **Card correctness and official timing** [VERIFY: correctness] — Use the gate row for the unchanged local full-group card judge after smoke. Give the coordinator each distinct locally correct coverage candidate with its source hash and per-workload launch records. Close coverage and start speed tuning only after the exact accepted export passes official B200 correctness and supplies finite positive timings for the complete card group. Record its submission ID, per-workload results, geomean and SOL. Report timing against the measured `T_b` from §0. This gate evaluates timing coverage. The speed target applies in §5.

| Gate ruling | Evidence and disposition |
| --- | --- |
| PASS | Record the satisfied line once with its [MEASURED, job or official submission] evidence. |
| N/A | Remove a line only when runtime evidence establishes structural inapplicability. |
| DEFERRED | Require measured reference reachability in the same envelope, measured local nonresponse with a mechanism explanation, and a named planned receiving gate with a falsification test. Correctness, structural completion and locally controlled metrics are ineligible. The last structural gate closes every deferred line with PASS or INFEASIBLE. |
| INFEASIBLE | Apply §6's metric comparison and reachability proof. |

## 4. Known dead ends

- No student experiment rows exist for this run. The Worked Example records the official controls and their failure patterns.

## 5. Global correctness / performance gate

- Apply the unchanged `eval/bench.py` and `eval/leaderboard.py` numeric, integrity, coverage, and timing checks. [ESTIMATE, card default tolerance parameters] At least 0.99 of elements must satisfy the absolute difference bound `0.01 + 0.01 × abs(reference)` where the defaults apply. The card governs overrides.
- Require every official workload to pass and time on the exact B200 export. Compare its complete device-window geomean to §0 and its official SOL to the goal in the Worked Example. Keep the strongest official seed and any confirmed full-coverage successor identified by source hash.
- Attribute runtime failures by workload, actual route, and available grader detail. Use local GB300 results for diagnosis. Use official B200 data for candidate speed comparisons.

## 6. Rules

- Freeze the destination-passing signature and the M0 resource topology at closure. Pipeline depth values are starting values. Tuning requires a later recorded decision.
- Build sub-steps are NEUTRAL and use compile and local contract probes. The gate row carries the whole-machine evaluation. Mount launch-sensitive mechanisms one at a time with a smoke after each. If the same multi-decision bundle fails whole-machine twice, unbundle it. Any temporary conservative form requires that failure trigger and a `[PLACEHOLDER: D<x>.<y> → <real form>]` record. Clear the ledger with `[RESTORED: D<x>.<y>]` before gate acceptance.
- Choose delivery granularity within dependency and companion constraints. Record acceptance on its own gate row. After green, a `[CLOSES: M<k>-gate]` delivery can supply the same-tree reading to a separate gate row. A notes-only gate may reuse the same tree's last KEEP reading.
- Measure each post-green commit once, with provenance. Revert clear independent regressions beyond measured noise. Join bundled decision IDs with `+`, record shared budgets and knobs, and measure, rule, and record dead ends at bundle granularity. Unbundle or change the failed precondition before retrying a failed bundle.
- Mark readings with [MEASURED, source] and expectations with [ESTIMATE] and their basis. Record official B200 evidence by submission ID and exact export hash.
- Allowed student sources are this milestone, the checked-in `kernel.py`, permitted `prior/` material, the card and harness files, and certified `hw_kb/triton/sm100/` entries. Reuse the seed entry directly. Copying from a prior requires a permitting licence. The oracle, sealed reference internals, unrelated branches and equivalent upstream implementations are forbidden student inputs. Public technical material may inform an original mechanism description. Reject any iteration that copies online code into a milestone, KB entry or probe, discloses any kernel body in the milestone, or uses a forbidden source.
- An INFEASIBLE ruling requires a metric-by-metric reference comparison. [ESTIMATE, template criterion] Only a meta diagnosis with BLOCKED reachability and `floor_opt > 1.20 × target` stops the loop on infeasibility.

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

| Item | Value and evidence |
| --- | --- |
| Official scope and goal | [MEASURED, `eval/leaderboard/problem.json`, `arch_baseline.json`, and `prior/B200_CAMPAIGN.json`] Require 43/43 correct and timed workloads, `wl0` through `wl42`, with `N=6144`, `K=4096`, and `M` ranging from 1 to 8192. Use the exact card group. The public B200 leader and official SOL goal are 1.000000. |
| Seed control | [MEASURED, submission 107431 and checked-in SHA-256] `kernel.py` matches the campaign hash `a891e687e61ed84a46b7bb0f5f6d96278ad5dad800c8dc78143d487b7103740b`. It timed 42/43 at reported SOL 0.396165. Its sole runtime error was `wl40` at `M=8192`. |
| Large-row-only control | [MEASURED, submission 107603 and recent variant record] The documented change routes only `M=8192` through the stride-aware GEMM. It timed `wl40` and 40/43 overall at reported SOL 0.374524. Runtime errors occurred on `wl1` (`M=248`), `wl17` (`M=120`), and `wl18` (`M=112`). The seed timed those three cases. The grader supplied no underlying error details. The campaign records no full-coverage best or in-flight trial. |
| Row-tail hypothesis | [ESTIMATE, seed dispatch table and card shapes] The swapped descriptor specialization has a 128-row tile at `M=112` and `M=120`, with 112 and 120 valid rows in the only row tile. The default descriptor route at `M=248` uses 128-row tiles, with 120 valid rows in the last tile. The masks test whether explicit row bounds change the observed failure pattern. |
| Row-tail-only dispatch | [ESTIMATE, `kernel.py` stride-aware launch config] Select `_strided_gemm` for descriptor-eligible `M=112,120,248` using the existing `(32,64,64)` tile, four warps and three starting stages. Expected grids from ceiling division are `(4,96)`, `(4,96)`, and `(8,96)`, with 16, 24, and 24 valid rows in their last tiles, respectively. Verify `wl40` retains the original wide persistent path in this comparison. |
| Combined coverage candidate | [ESTIMATE, independent control comparison] Add the `wl40` exception from 107603 to the locally correct row-tail candidate if needed for coverage. The documented large-row route uses the same masked kernel configuration with grid `(256,96)`. Verify both route changes and synchronize all 43 cases on the combined tree. Use its exact official result to test whether the independently selected routes deliver full coverage together. |
| Resource check | [ESTIMATE, tile arithmetic and `prior/HARDWARE.md`] The masked route's unpadded operand payload for three stages is `3 × (32+64) × 64 × 2 = 36 KiB` per CTA. Check the compiled totals including padding, registers, and any TMEM, with concurrent residency, against §0. Use the local `FK_TARGET_SMS=148` cap for the inherited persistent launches. |
| Persistent schedule evidence | [MEASURED, seed hash above, Triton 3.6.0 GB300 probe and offline SM100 builds] The launches `wl0/wl8/wl16/wl24/wl28/wl30/wl40` span the seven persistent configurations. Their operand-ring depths were `3/4/4/3/3/3/3`, their accumulator-ring depths were `2/2/1/1/1/1/2`, and their MMA atoms per reduction beat were `8/8/8/16/16/16/4`. PTX and disassembly show the slot-reuse and ready waits in D0.2, plus the prior-output store-read wait before stage reuse. All sampled GB300 launches passed the card tolerance. |
| Persistent live-set caps | [MEASURED, same seed and builds, CUDA 13.1 `nvdisasm`] Across the sampled configurations, maximum live GPR words per thread and separately tracked uniform words were **5/44** for supply, **8/57** for MMA, **13/14** for epilogue readiness, **209/16** for readback/conversion/staging, and **12/15** for release/store/drain. The conversion GPR peak came from the wide specialization. The liveness parser required a metadata-only adjustment on disassembly copies. The instruction bytes were identical to the untouched cubins, and the reported segment counts were invariant under two accepted metadata values. |
| Persistent overlap diagnostic | [MEASURED, same-job GB300 NCU capture, seed and row-tail commit `656bcb1`, SM cap 148] Seed and row-tail tensor activity was 67.91% and 67.95% on `wl40`, and 53.50% and 53.72% on `wl41`. All four launches passed card tolerance and had zero local-load and local-store sectors. Use `wl40` while both sides retain its persistent route, or `wl41` if the delivery masks `wl40`. [ESTIMATE, 90% of the observed seed readings] Example floors are 61.12% and 48.15%, respectively. Use the live paired seed reading when checking M0. |
