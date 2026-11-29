# Ragged causal GQA prefill milestone

## 0. Problem statement and target

- Compute ragged, bottom-right causal grouped-query attention prefill through the card's destination-passing `run` entry point. The fixed workload group is in Worked Example.
- Use the eager definition in `eval/leaderboard/problem.json` for correctness and the card's `eval/bench.py --mode all` for the local gate. `arch_baseline.json` records the scoring reference, the B200 geometric mean of the board's per-workload `T_b` in the CUPTI kernel-span window [MEASURED] **0.09891694713202798 ms**.
- Match or exceed the public official B200 SOL of **0.965848** [MEASURED, submission 102864 in `prior/baseline-b200.json`] with full correctness and timing coverage. The driver uses its configured device-time target from `task/task.toml`.

target_ms: 0.000109712

target_window: device

- B200 is the grading target (CC 10.0, SM100/SM100a). Use GB300 (SM103) for local correctness, compilation and launch diagnostics. `target/B200.json` gives the B200 bandwidth ceiling of 8.0 TB/s [ESTIMATE from target specification] and the locked board clocks of 1500 MHz SM and 3996 MHz memory [MEASURED, card board metadata]. Use official B200 results for performance decisions.

## 1. Problem contract (Math Spec)

**Interface** — `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` writes both supplied destinations.

| Tensor | Layout and dtype |
|---|---|
| `q`, `output` | `[total_q, H_q, D]` token-major, BF16 |
| `k`, `v` | `[total_kv, H_kv, D]` token-major, BF16 |
| `qo_indptr`, `kv_indptr` | `[batch + 1]` INT32 prefix offsets into the respective token axes |
| `sm_scale` | FP32 scalar |
| `lse` | `[total_q, H_q]` FP32 |

- Within a sequence of lengths `L_q` and `L_kv`, local query position `i` may attend to local key position `j` when `0 ≤ j < L_kv` and `j ≤ i + L_kv − L_q`. Query head `h` maps to KV head `floor(h / (H_q / H_kv))`.
- For each query and head, the visible logit is the real-valued Q/K dot product times `sm_scale`. The output is the softmax-weighted sum of the corresponding V vectors, stored as BF16. LSE is the natural-log log-sum-exp of the visible logits divided by `ln(2)`, stored as FP32.
- A sequence with no queries has no output rows. For a sequence with no keys, the reference yields zero output and negative-infinite LSE. Preserve the definition's mask and both output contracts.

## 2. Decision DAG + phase order

| Phase | Delivery | Closing gate |
|---|---|---|
| M0 | D0.1 fixes dispatch and launch coverage. D0.2 records the MMA consumption paths of the seeded routes. | M0-gate |

- D0.1 is the root. A launchable, fully covered candidate is the prerequisite for any later speed decision.
- The scoring reference has a positive `T_b` for every official workload [MEASURED, card `group[].sol_board`]. The archived reference NCU record is empty and the run has `ncu_available = false`. Use synchronized launch records and per-workload timing presence as the coverage observables.
- Trial 106746 returned runtime errors with empty detail on the two priority cases in Worked Example [MEASURED, `prior/B200_CAMPAIGN.json`]. Its source hash differs from the workspace seed. Collection child 106085 previously timed both cases [MEASURED, `prior/baseline-b200.json`]. The failing mechanism remains unresolved.

## 3. Decision details

### M0 — Dispatch and launch coverage

### D0.1 Validate dispatch and launch coverage [VERIFY: correctness]

- **Action** — Make the seeded dispatcher select a launchable SM100 route from the input geometry and layout and the runtime capabilities, using the one-key, short single-sequence, packed ragged and descriptor-backed long routes under their respective preconditions.
- **Purpose** — Guarantee that every nonempty official call launches a fused kernel that writes both destinations through the normal card entry point.
- **Trigger condition** — Apply at the first runnable delivery. Start with the long ragged and one-key cases in Worked Example. Use their exact card inputs to identify the selected route and isolate lowering, launch and synchronization failures. Choose routes by input and launch predicates such as descriptor and layout eligibility. Keep the existing packed route for supported inputs outside the specialized predicates.
- **Cost** — Host dispatch and per-route launch checks. The dispatcher adds no intermediate tensor ABI or workspace. Check compiled resource metadata where available before benchmarking, including allocation and concurrent-CTA residency for the descriptor route. A compiled over-budget route, failed launch or missing timing falsifies coverage for that candidate.
- **Depends on** — None.

**Dispatch contract**

- Keep one fused attention launch per nonempty call, with both outputs written by the selected route [ESTIMATE, architecture from the supplied seed's entry point]. Keep Q/KV sequence and group-head ownership local to that route. Use the seed's existing route internals as the starting point for launch repair.
- The dispatch boundary carries only the input and output ABI. Consumption-path ledger for new buffers in this decision — none.
- Host dispatch adds no cross-role handoff, indirect GPU operand feed or consumer staggering. `[SYNC: none]` `[GATHER: none]` `[PHASE: none]` apply to this decision's dispatch layer.

**B200 launch envelope** — Use the hardware limits in `prior/HARDWARE.md` [ESTIMATE from target specifications].

| Resource | Bounds |
|---|---|
| Shared memory | 48 KiB static/default per CTA, 227 KiB per CTA with opt-in and 228 KiB aggregate per SM, including padding and dynamic storage |
| Registers and residency | 255 registers per thread, 65,536 32-bit registers per SM, 1,024 threads per CTA, 2,048 threads, 64 warps and 32 CTAs per SM. Apply the strictest residency bound across resources. |
| Clusters and TMEM | Up to 8 CTAs per cluster under the portable limit. Use up to 16 only with explicit SM100 support and opt-in. Respect TMEM allocation granularity and 512 columns total per SM across resident CTAs. |
| HBM | 180,000,000,000 bytes for the candidate and harness combined, including native allocations and runtime headroom |
| SM-sized resources | For persistent grids, splits and per-SM workspaces, use `FK_TARGET_SMS` clamped to the queried count when set, and the queried count otherwise. The local override is 148. |

### D0.2 Record seeded MMA consumption paths [VERIFY: correctness]

- **Action** — Establish the operand residency and both faces of every shared-memory tensor exchange from the disassembly of each seeded tensor-core route and relevant lowering, starting with the softmax probabilities consumed by PV.
- **Purpose** — Make the MMA feed and intermediate buffer inventory part of the M0 resource topology before it freezes.
- **Trigger condition** — After route selection and synchronized launch are available, trace the exact specialization selected by each representative call, including the packed fallback and its full and masked PV consumers where present. Trace each shared store to its matching load or MMA descriptor and follow that read to the named consumer. Pair SASS with lowered IR to identify tensor and layout ownership.
- **Cost** — Disassembly and route-specific probe evidence. Account for each observed exchange in the existing B200 launch envelope, including live shared buffers and TMEM columns across resident CTAs. The ledger itself adds no allocation.
- **Depends on** — ⇐ D0.1.

**Intermediate consumption-path ledger** — `P` is the BF16 softmax weight tile used by PV before final row normalization. The QK producer owns query rows on M and key positions on N. PV A needs the same query rows on M and key positions on its reduction axis. A query row includes the query head when the route packs heads. The ledger records the compiled lane or storage mapping as well as these logical axes. The local seed observations are [MEASURED, locked GB300 probe `rsi-mma-ledger.x7shCzIs`]. Worked Example identifies the specializations.

| Route and consumer | Producer to consumer residency | Write atom | Read atom and falsifier |
|---|---|---|---|
| Short single-sequence, PV A | QK register accumulator → softmax → `P` in shared memory, then the HMMA A register fragment [SOURCE: smem]. QK accumulator and PV A differ in lane ownership. | `STSM.16.M88.4` | `LDSM.16.M88.4` feeds HMMA A. A different storage path or a load that feeds only another operand falsifies the row. |
| Packed ragged, HMMA lowering, PV A | QK register accumulator → softmax → shared `P` → HMMA A register fragment [SOURCE: smem]. The shared exchange establishes PV A's lane layout. | `STSM.16.M88.4` | `LDSM.16.M88.4` feeds HMMA A. A different storage path or a load that feeds only another operand falsifies the row. |
| Packed fallback, TCGEN05 lowering, PV A in the full and masked paths | QK writes the score tile to TMEM and softmax reads it with `LDTM`. Softmax writes `P` to TMEM in the PV A layout. | `STTM` to the probability tile | `UTCHMMA` reads A directly from TMEM. An A descriptor for shared memory or a TMEM address belonging only to C falsifies the row. |
| Descriptor-backed long, PV A in the loop and final drain | QK writes the score tile to TMEM and softmax reads it with `LDTM`. Softmax writes `P` to TMEM in the PV A layout. | `STTM` to the probability tile | `UTCHMMA` reads A directly from TMEM in both consumers. A shared A descriptor or a mismatched probability tile address falsifies the row. |

- For the packed HMMA recurrence, the prior FP32 PV result stays in the query-row by value-feature register accumulator layout through rescaling and feeds C of the next PV. For packed TCGEN05 and descriptor-backed long, C stays in TMEM, with `LDTM` and `STTM` when rescaling is required [MEASURED, same probe]. Check the C address or register chain separately from A. Keep each live operand tile valid through its last reader, including retirement of asynchronous MMA reads. The one-key and tiny reduction routes have no MMA-to-MMA intermediate [MEASURED, same probe].

**Other shared-memory tensor exchanges** — The following rows identify the observed allocations or reused scratch by consumer and transcribe the two access families [MEASURED, same probe]. Control state and barriers are tracked separately from MMA tensor operands.

| Observed route | Exchange and consumer | Write atom | Read atom |
|---|---|---|---|
| Short single-sequence and packed HMMA | Q and K staging, QK A and B respectively [SOURCE: smem] | `STS.128` for Q and K | `LDSM.16.M88.4` for Q and K |
| Short single-sequence and packed HMMA | V staging, PV B [SOURCE: smem] | `STS.128` | `LDSM.16.MT88.4` |
| Short single-sequence and packed HMMA | Softmax row-max and row-sum reductions and their redistribution before PV [SOURCE: smem] | Scalar `STS` | Scalar `LDS` |
| Short single-sequence and packed HMMA | Output layout conversion for destination stores [SOURCE: smem] | `STSM.16.M88.4` | `LDS.128` |
| Packed fallback, TCGEN05 | Q staging, QK A [SOURCE: smem] | `STS.128` | `UTCHMMA` shared descriptor |
| Packed fallback, TCGEN05 | K and V staging, QK B and PV B respectively, in the full and masked paths [SOURCE: smem] | `LDGSTS` global-to-shared | `UTCHMMA` shared descriptor for each |
| Packed fallback, TCGEN05 | Output layout conversion and, where present, LSE layout conversion for destination stores [SOURCE: smem] | `STS.128` for output, `STSM.16.M88` for LSE | `LDSM.16.M88.4` for output, `LDSM.16.M88` for LSE |
| Descriptor-backed long | Q, K and V staging, QK A, QK B and PV B respectively [SOURCE: smem] | `UTMALDG.4D` for Q, `UTMALDG.3D` for K and V | `UTCHMMA` shared descriptor for each |
| Descriptor-backed long | Cross-warp reduction for the accumulator rescale predicate [SOURCE: smem] | Scalar `STS` | Scalar `LDS` |

- **Evidence gap** — The official B200 reference has no archived operand or exchange signature in `arch_baseline.json`. Use the GB300 observations as a local seed transcript. Verify the same paths in the candidate's SM100 export by disassembling its SM100 lowering. Keep official reference comparison open until a B200 signature is available.

#### M0 Gate — M0-gate

- [ ] **Entry prerequisite** — Obtain a passing whole-machine smoke certificate on the candidate tree. First run the two priority cases separately, then exercise each dispatched kernel at its real card shapes. Record route and launch dimensions per workload, and synchronize after each call to confirm completion. The smoke certifies launch only. Check SM100 lowering and launch eligibility for the source prepared for export.
- [ ] **Correctness [VERIFY: correctness]** — The locked GB300 runner's whole-card `eval/bench.py --mode all` passes for both destinations, with every official workload judged and all card integrity checks enabled. Use unscoped evaluation (`FK_LB_WORKLOAD_SCOPE` unset or `all`).
- [ ] **Mechanism-verification line [VERIFY: correctness]** — The smoke records one completed fused launch on the intended eligible route for each nonempty card workload [ESTIMATE, seeded launch structure]. The same candidate's local gate produces a positive finite device timing for every official workload, matching the reference's full timing coverage [MEASURED, card `T_b` entries]. A skipped dispatch, launch failure or missing timing fails this line even when an aggregate timing is available.
- [ ] **MMA consumption-path mechanism-verification line [VERIFY: correctness]** — Require a passing route-specific probe on the candidate, with launch and binary identity, PV A residency, C recurrence where present, and both access faces of each shared tensor exchange accounted for. Use the measured seed ledger to check attribution and inspect the SM100 export lowering for the same paths. Report any unresolved operand or unmatched exchange face as a probe failure. The B200 reference signature is an evidence gap.
- [ ] **Official coverage before speed tuning [VERIFY: correctness]** — Use the coordinator's official B200 verdict for the exact candidate export, matched by source SHA-256. Require a passing official correctness and integrity verdict, plus a positive finite official timing for every UUID in Worked Example. Carry the coverage gate open until that verdict arrives.

**Four-state ruling**

- **PASS** — Record each passing line once with `[MEASURED, job N]` for a local job or the matching official submission ID and observed value.
- **DEFERRED** — For eligible metrics, require measured reference reachability in the same resource envelope, measured non-response to local levers with a mechanism explanation, and a named receiving milestone with a falsification test. Correctness, launch and timing coverage are rigid.
- **INFEASIBLE** — Apply §6 after the metric-by-metric comparison and reachability counter-proof.
- **N/A** — Remove only a line proved structurally inapplicable at runtime. Close every deferred line by the last structural gate.

## 4. Known dead ends

- Student trajectory has no recorded decision verdicts. The official failure cases in §2 are diagnostic inputs.

## 5. Global correctness / performance gate

- Both outputs must pass the unchanged SOL-ExecBench judge in `eval/leaderboard.py`. The card uses `max_atol = 0.01`, `max_rtol = 0.01` and `required_matched_ratio = 0.99` per tensor [ESTIMATE, acceptance constants from the card judge]. The judge allows matching negative infinities as specified per workload and applies its sanity and integrity checks.
- Preserve the card's inputs, deadlines, reference, full workload coverage and timing protocol. `window.toml` defines the boundary. The local driver reads the device-time geometric mean only from the whole group. M0 judges correctness, launch and timing coverage, with performance reported against the measured reference in §0. Official score and coverage come from the matching B200 submission.

## 6. Rules

- Deliver decisions at any granularity allowed by the DAG. Submit `M0-gate` as a separate acceptance row. Before first green, delivery rows use compilation and GPU probe self-checks and are recorded NEUTRAL. The gate settles the whole-card correctness account.
- Mount each newly introduced high-risk launch mechanism individually with its own synchronized smoke. After the same bundle fails whole-machine twice, unbundle before retrying and apply the triggered fallback and restoration ledger from POLICY §3. Record shared budgets and a joined decision ID for multi-decision delivery. Keep the signature and resource topology frozen once accepted.
- After first green, use one whole-machine reading per code delivery, reuse the matching KEEP reading for a notes-only row, and revert regressions beyond the noise tolerance outside declared companion groups. Settle companion-group performance at the closing gate and attribute failed bundles to the composite decision.
- Source every measured reading with `[MEASURED]` and its job, submission or baseline record. Use `[ESTIMATE]` with a derivation or specification for expected quantities. Report an unresolved launch with the last reached stage, workload UUID, source hash, route and observed error.
- Allowed inputs include the supplied workspace kernel, `prior/` materials, card and harness, and applicable hardware KB. Use public materials for research and describe their mechanisms independently. Apply license requirements to any reuse. Keep ORACLE and hidden implementation paths out of student access. Apply the harness source and integrity checks to every delivery and reject copied online implementation bodies. The milestone carries decisions and contracts only.
- For INFEASIBLE, provide a metric-by-metric reference comparison and the measured or derived reachability counter-proof. The driver stops only on a meta diagnosis of INFEASIBLE with BLOCKED reachability and `floor_opt > 1.20 × target` [ESTIMATE, template A.6 margin].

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

**Fixed card inputs** — `H_q = 32`, `H_kv = 4`, `D = 128` [MEASURED, card definition axes]. Workload identities, shapes and reference times below are [MEASURED, fixed card group and board `T_b` metadata].

| Workload | Official UUID | Sequences | Q tokens | KV tokens | B200 reference `T_b` (ms) |
|---|---|---:|---:|---:|---:|
| wl0 | ebf7188b-4b31-4746-b57b-fa25b53f5e3e | 1 | 6 | 6 | 0.0390085 |
| wl1 | 9350509c-c2da-4d5e-9585-dec9aff01725 | 1 | 1 | 1 | 0.032896 |
| wl2 | 3ca7457e-e4b1-42a4-b6c7-c0b37c461054 | 1 | 34 | 34 | 0.040112 |
| wl3 | 1f97930e-1a06-4e84-9875-09a22fff8a7c | 3 | 172 | 172 | 0.2263205 |
| wl4 | 007ddabb-3c8c-48a1-a693-c0618d32243c | 33 | 16294 | 16294 | 3.93559 |
| wl5 | 5c51d2e8-4c3e-42db-8f9c-73c09ab81e29 | 27 | 12251 | 12251 | 2.8822765 |
| wl6 | bc3eb7f5-4695-4087-9683-146d3864843a | 1 | 6 | 6 | 0.040592 |
| wl7 | 3860876f-aa97-4b4c-8016-592689ef76ef | 1 | 1 | 1 | 0.032896 |
| wl8 | 1cf13773-8521-47d9-a8e6-5652c5b77d47 | 1 | 34 | 34 | 0.04008 |
| wl9 | 3f33d63c-822e-410e-802e-615126af8cf5 | 1 | 34 | 34 | 0.040192 |
| wl10 | 53aaac2c-44a8-478e-ad97-96cb90372730 | 1 | 6 | 6 | 0.040592 |
| wl11 | 121a7fdc-3a6a-4c84-8481-233af59214d6 | 1 | 1 | 1 | 0.032896 |
| wl12 | 221384a1-1d62-48aa-b062-cc91b0f949fc | 1 | 34 | 34 | 0.039072 |
| wl13 | 9200effe-dc13-4348-a484-6fdaf015f175 | 1 | 34 | 34 | 0.03904 |
| wl14 | b3445888-8668-4721-9359-9da119ab9f34 | 15 | 969 | 969 | 1.466914 |

**Priority smoke cases**

| Case | Expected seeded route [ESTIMATE, `prior/submission.py`] | Evidence to collect on the exact candidate |
|---|---|---|
| wl5 | Descriptor-backed long route on eligible card layouts | Route and launch dimensions, actual ragged offsets and tile bounds, descriptor and compiled resource eligibility, completed launch after synchronization |
| wl7 | Dedicated one-key route | Route and launch dimensions, completed launch after synchronization. At correctness, the visible value supplies the output and the scaled Q/K dot product supplies base-2 LSE. |

- Both returned `RUNTIME_ERROR` on trial 106746 with 13/15 timed and partial SOL 0.795596 [MEASURED, `prior/B200_CAMPAIGN.json`]. Acceptance requires 15/15 official timings from one correct export, including both priority UUIDs [MEASURED reference coverage, card board metadata].

**MMA ledger probe cases** — The locked GB300 probe `rsi-mma-ledger.x7shCzIs` launched and synchronized the supplied seed (`prior/SOURCES.json` SHA-256), then disassembled each launched cubin [MEASURED, local seed probe]. The fallback probes use a stride-altered Q view with the same values to exercise descriptor-ineligible dispatch. They are separate from official evaluation inputs.

| Cases | Observed route | PV A instruction anchors [MEASURED, local seed probe] |
|---|---|---|
| wl2 | Short single-sequence | `STSM` at `0x1230`, `LDSM` at `0x1290`, then `HMMA` |
| wl3 | Packed ragged, HMMA | `STSM` at `0x1e90`, `LDSM` at `0x1ed0`, then `HMMA` |
| wl14 and wl5, stride-altered Q | Packed fallback, TCGEN05 | `STTM` at `0x34b0` and `0x44c0`, respectively, then `UTCHMMA` with TMEM A |
| wl4, wl5 and wl14 | Descriptor-backed long | `STTM` at `0x8770`, `0x8350` and `0x59e0`, respectively, with TMEM A in both PV consumer sites |
| wl7 and wl0 | One-key and tiny reductions | No MMA instruction in either sampled binary |
