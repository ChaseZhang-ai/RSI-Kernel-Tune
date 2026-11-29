# Fused Add + RMSNorm milestone

## 0. Problem statement and target

Implement the card's destination-passing `run(hidden_states, residual, weight, output)` on the caller's CUDA stream for the full workload group in `eval/leaderboard/problem.json`. Judge equivalence with the card's correctness and integrity checks.

target_ms: 0.0062792266902288955
target_window: device

- [MEASURED] The B200 architecture timing reference is the group geometric mean of SOL-ExecBench's frozen scoring baseline `T_b`, as recorded in `arch_baseline.json`. The target uses the run's default equivalence ratio of 1.0. The device window is a single call after L2 flush, measured by CUPTI kernel span. The in-tree PyTorch reference supplies numerical outputs.
- Rank and promote candidates by full-coverage official B200 SOL. Use GB300 runs for correctness, compilation and diagnostics. Use the B200 limits in `prior/HARDWARE.md` for launch and tuning bounds on both devices, including concurrent CTA residency and allocation granularity. Size SM-dependent work from the queried SM count, clamped by `FK_TARGET_SMS` when set. Check SM100 compilation for every route.

## 1. Problem contract (Math Spec)

For a batch of `B` rows of width `H`, both input matrices and the destination have shape `[B,H]`. The weight has shape `[H]`. All four tensors use BF16 storage. In FP32, form the sum of the two inputs, compute the inverse RMS of each full summed row with the card's epsilon, and multiply each summed element by its row's inverse RMS and its column's weight. Round the final result to BF16 in `output`. The inputs are read-only. See the card definition and Worked Example for constants.

## 2. Decision DAG + phase order

- `M0 → D0.1 → M0-gate`. D0.1 is the root and the sole delivery decision.
- **Reference signature** — the official B200 `T_b` launch split and hardware signature are **unverified**. `arch_baseline.json` has timing with empty `kernels` and `ncu` records. The launch and resource predicates in §3 test the candidate contract using analytic bounds. The GB300 observations in Worked Example support the choice of topology.

## 3. Decision details

### D0.1 Fused launch and row ownership

- **Action** — Use a single fused Triton launch per nonempty call, with a whole-row FP32 statistic computed inside each owning CTA, disjoint destination ownership, and direct stores to the supplied output. [VERIFY: ncu-direct] [VERIFY: correctness]
- **Purpose** — Keep the add result and RMS statistic local to their consumers, avoid a global intermediate or a separate reduction launch, and expose enough parallel CTAs for underfilled batches.
- **Trigger condition** — Apply to every card call. When a supported aligned, contiguous batch would underfill the effective SM count, a row group may use replicas that each compute the full statistic and own a disjoint column slice. When independent row groups already fill the device, use unreplicated CTAs that can reuse the same weight fragment across rows. Select the stride-aware, unreplicated whole-row route when any participating tensor fails the fast path's verified alignment or stride requirements. Guard incomplete row groups and output slices.
- **Cost** — Replication multiplies logical input reads and reduction work per row by the replica count [ESTIMATE, full-row computation per replica]. Grouping rows amortizes weight loads and extends the live set. Budget registers for the live fragments of the CTA's assigned rows, its weight fragment and row statistics. Check allocated resources against the B200 residency envelope.
- **Depends on** — none.

| Topology item | Contract and falsifier |
|---|---|
| Launch and intermediate ABI | The call dispatches one route. The selected CTA owns the complete reduction of each assigned row. The inter-kernel intermediate ledger is empty. An additional launch, global temporary, or inter-CTA reduction violates this contract. |
| Issue order and live set | Keep the summed element fragments and private FP32 partials through row-stat formation, then consume each fragment with the inverse RMS and its weight. Retire that FP32 fragment at BF16 conversion. Warp reductions exchange only row-stat partials through CTA-local storage when needed. Exchange storage lives from the partials' publication through their consumption. A full-row shared buffer, global staging, or a spill falsifies the live-set budget. Reduce simultaneous live fragments within the CTA and recheck if it spills. |
| Access and execution roles | Loads and stores follow affine tensor strides. Use the wide access route only when its alignment and strides are supported. Warps cooperate in the same row-reduction role. The MMA-to-MMA intermediate consumption-path ledger is empty. [SYNC: none] [GATHER: none] [PHASE: none] |

#### M0-gate

1. **Whole-machine smoke certificate** [VERIFY: correctness] — On the gate tree, every dispatched kernel lowers at its real workload shape and completes its launch. Cover the aligned replicated and unreplicated routes, the incomplete row group, and the stride-aware dispatch with controlled inputs if the card cases do not exercise it.
2. **Full-set correctness** [VERIFY: correctness] — All official workloads pass the unchanged evaluator and integrity checks. Route probes verify complete, disjoint output coverage, input preservation, and correct tail bounds.
3. **Mechanism-verification line** [VERIFY: ncu-direct] — Exactly one device kernel launch per nonempty call [ESTIMATE, the fused contract's launch count]. Use a complete per-call trace or scoped NCU capture with warmup excluded, checking `total_launches == measured_call_count` and `kernel_count == 1` for repeated calls to a fixed route. A second launch, including a repeat of the same kernel, fails even when correctness and timing pass. Collect a trace for each card workload on the gate tree. Use an explicit scoped GPU job when the automatic NCU hook is off.
4. **Grid and resources** [VERIFY: ncu-direct] — Check `grid_size == ceil(B / rows_per_CTA) × replicas` and `block_size == warps_per_CTA × warp_size` against the route configuration [ESTIMATE, CTA ownership and warp accounting]. For replicated dispatch require the grid to fit the effective SM count. The replica slices must cover the full output width exactly once. Check `smem_static + smem_dynamic <= rows_per_CTA × align_up(warps_per_CTA × sizeof(FP32), warp_size × sizeof(FP32))` [ESTIMATE, one FP32 partial per participating warp per row with up to warp-width padding per row]. Check `spill_ld_sectors == 0` and `spill_st_sectors == 0` [ESTIMATE, register-resident row fragments], and use the compiled resource metadata to check the B200 limits in §0. The stated bounds are falsified by excess scratch, spills or a launch footprint inconsistent with the declared ownership.

**Gate ruling** — Record PASS in one line with a measured job. DEFERRED requires simultaneous evidence that the reference meets the line in the same resource envelope, that local levers failed to move it with a mechanism explanation, and that a named later gate has a lever that can falsify the explanation. Correctness and topology predicates are binary. N/A removes only a genuinely inapplicable line discovered at runtime. INFEASIBLE requires the §6 comparison. The final structural gate must close or rule INFEASIBLE on every deferred line.

## 4. Known dead ends

No causal dead ends have been established. The campaign's runtime failures and their affected cases are recorded in Worked Example.

## 5. Global correctness / performance gate

- Use the SOL-ExecBench tolerance from `eval/leaderboard.py` and any workload overrides in the card. Keep the card's validity, fresh-input and integrity checks. See Worked Example for the evaluator's numeric defaults.
- M0 closes on smoke, correctness, topology and the mechanism line in §3. The device-window target in §0 is the driver's reference-anchored stop threshold. Compare official B200 SOL only across full-coverage valid results. Use reported stalls, bandwidth, and compiler-allocated registers as diagnostic observations.

## 6. Rules

- Keep `M0-gate` as a separate acceptance row. Use compile and local probe evidence for build-phase substeps and mark them NEUTRAL before first whole-machine green. Smoke-test each launch-sensitive mechanism separately as it is added. If the same bundle fails the whole-machine check twice in a row, unbundle it per POLICY §3 and smoke-test the isolated components before redelivery.
- Record one reading per delivered commit after green, including the shared budgets and knobs for any bundle. Revert clear regressions outside a declared companion group. Apply the driver's noise tolerance and the same-stage comparison when a prior gate reading exists. Freeze the topology at M0 closure. Later lever sweeps require their own decisions.
- Label observations [MEASURED] with their job or record and analytic predictions [ESTIMATE] with their basis. Treat official SOL as a different quantity from the group device-window time.
- Read the card, workspace implementation, permitted `prior/` sources and `hw_kb/` material. Verify the source license before copying from a prior implementation. External public material is for mechanism research in the student's own words. Reject copied external code in the milestone, KB or probes, and reject oracle or sealed reference source access, kernel bodies in the milestone, and harness changes that alter coverage, correctness or timing.
- Before ruling INFEASIBLE, compare the failed lines metric by metric against the reference and document the resource bound. Submit any stop request through meta's INFEASIBLE diagnosis and the driver's reachability and floor check.

### Tightness rules for performance metric lines (template §B)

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

- **Card constants** — `H = 2048` and epsilon `1e-6` from `eval/leaderboard/problem.json`. The evaluator defaults are `atol = rtol = 1e-2` and a minimum matched fraction of `0.99` under `|error| <= atol + rtol × |reference|`.
- **GB300 candidate evidence** — [MEASURED, job 1795819503] the Triton tree `02c8007` passed correctness on all seven workloads and the integrity recheck. [MEASURED, job 1795819635] on `wl0`, NCU captured eight repeats of one kernel with a 48-CTA grid, 128 threads per CTA, 16 B dynamic and 0 B static shared memory, and zero local spill sectors. The 40 registers/thread are a diagnostic reading. [MEASURED, job 1795818939] the campaign seed's local `wl0` capture used a 12-CTA grid, 128 threads per CTA, 64 B static and 0 B dynamic shared memory, and zero spill sectors.
- **B200 campaign evidence** — [MEASURED, submission 106232] the seed in `prior/submission.py` scored `0.615563` with all seven workloads timed. [MEASURED, submission 104624] the public leader scored `0.721444`. Submission `107709` for the GB300-tested Triton tree is pending in the injected campaign snapshot.

| Card case | Batch (card) | B200 `T_b` ms [MEASURED, card snapshot] | Aligned candidate rows/CTA × replicas → CTAs [ESTIMATE, tree `02c8007` dispatch using the 148-SM cap] |
|---|---:|---:|---:|
| wl0 | 6 | 0.00328 | 1 × 8 → 48 |
| wl1 | 1 | 0.003264 | 1 × 16 → 16 |
| wl2 | 34 | 0.0031995 | 1 × 4 → 136 |
| wl3 | 79 | 0.003072 | 1 × 1 → 79 |
| wl4 | 16254 | 0.0385445 | 2 × 1 → 8127 |
| wl5 | 12383 | 0.0318875 | 2 × 1 → 6192 |
| wl6 | 64 | 0.002976 | 1 × 2 → 128 |

- **Candidate starting configuration** — [ESTIMATE, source dispatch and SM budget] the example uses four warps per CTA, one stage and 32-byte alignment for its wide path. These are starting configuration values. The `wl5` group has a masked final row slot.
- **Coverage regressions to replay** — [MEASURED, submissions 107456 and 107502] both reported `RUNTIME_ERROR` for `wl3` (`7fd454c3-9611-4376-a920-3d1c30639790`). [MEASURED, submissions 107502 and 106670] `wl6` (`1602b8db-16e2-4d3f-b63d-68d4ee32e2cc`) also failed with `RUNTIME_ERROR`. The records identify the failed workloads and status. For the gate replay, capture strides, pointer alignment and the selected route from the unchanged harness.
