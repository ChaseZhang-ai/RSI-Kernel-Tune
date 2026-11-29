# 023_rmsnorm_h1536 milestone

## 0. Problem statement and target

- **Operator** — Row-wise RMS normalization with a shared weight vector and a destination-passing output. The official workload group is in the Worked Example.
- **Architecture reference for timing** — The SOL-ExecBench board baseline `T_b` has a device-window geometric mean of 0.01593172598755206 ms [MEASURED, B200, `arch_baseline.json`, `cupti_kernel_span`]. `eval/bench.py` drives the card and `eval/ncu_run.py` is its profiler entry point. The definition reference in `eval/leaderboard/problem.json` supplies the correctness golden.
- **Target provenance** — The governor sets the device-window target below [ESTIMATE, configured threshold from `student/governor_ledger.jsonl`]. Relative to the measured reference, it is `T_b / 15.52665` [ESTIMATE, implied equivalence ratio]. `window.toml` defines the call boundary. Track official SOL through `prior/B200_CAMPAIGN.json`.
- **Hardware** — B200 SM100/SM100a [ESTIMATE, target specification] with 148 SMs and 180,000,000,000 bytes of HBM. GB300 SM103 is the development target [MEASURED, local hardware profile] with 152 SMs observed. Use the card runner and locked clocks.
- **B200 resource bounds** [ESTIMATE, target specification in `prior/HARDWARE.md`] — 48 KiB default and 227 KiB opt-in shared memory per CTA, 228 KiB total per SM, and at most 65,536 registers, 64 warps, 2,048 threads and 32 CTAs per SM. Cap each CTA at 255 registers per thread and 1,024 threads. Count simultaneous allocations, including static and dynamic shared memory. The portable cluster limit is 8 CTAs. Larger clusters through 16 CTAs require explicit SM100 support and opt-in. TMEM is capped at 512 columns per SM. Include reference, harness, framework and native allocations in the HBM budget and leave runtime headroom. Clamp `FK_TARGET_SMS` to the queried count for any persistent or per-SM launch sizing and use the queried count when the override is absent.

target_ms: 0.0010260893
target_window: device

## 1. Problem contract (Math Spec)

- `run(hidden_states, weight, output)` writes the caller-provided output on the current stream. `hidden_states` and `output` are BF16 tensors of shape `(B, H)`. `weight` is a BF16 vector of length `H`, shared across rows. The card uses contiguous tensors. The seed also honors valid input, weight and destination strides.
- For each row `r`, let `m[r] = Σ_c x[r,c]² / H` over the complete hidden dimension. The output is `y[r,c] = BF16((x[r,c] / √(m[r] + ε)) × w[c])`. Interpret inputs and weight in FP32, compute the normalization and scaling in FP32, and round the result to BF16. Use the fixed definition epsilon from the Worked Example.

## 2. Decision DAG + phase order

| Phase | Goal | Decision order | Closing gate |
|---|---|---|---|
| M0 | Establish the hash-matched seed as the runnable foundation on this card | `D0.1` → `D0.2` | `M0-gate` |

`arch_baseline.json` has a device-time reading and an empty NCU signature. `loop.toml` records NCU unavailable for this run. Use the completed-launch trace and the smoke verdict as the topology evidence. The official campaign seed authenticates the starting source and coverage. Its SOL score and the board reference device time serve their respective measures.

## 3. Decision details

### M0 — Runnable seed and resource topology

#### D0.1 Adopt and certify the full-coverage seed [VERIFY: ncu-direct]

- **Action** — Adopt the supplied seed already present in `kernel.py`, with its fused row reduction, destination-passing write, and layout- and row-count-based dispatch.
- **Purpose** — Establish a runnable foundation and expose any compile or launch failure on the workload flagged by the latest official submission before the full correctness run.
- **Trigger condition** — Enter on the initial lineage with an empty student ledger. Verify `kernel.py` against the confirmed B200 seed digest in the Worked Example and start the smoke probe with the flagged workload.
- **Cost** — The split-output native regime repeats input reads and the row reduction across its output partitions. Native warp groups exchange row partials within a CTA and pay for the launch's shared-memory reservation. The multirow regimes amortize dispatch and must handle incomplete row tiles. Check the seed launch sizes and compiled resource metadata against the B200 bounds, including aggregate residency, using the Worked Example. A launch error, an unexpected footprint, or a B200 resource overrun falsifies the local foundation certificate.
- **Depends on** — None.

**Topology contract**

- Each nonempty call launches one fused kernel [ESTIMATE, direct consequence of the seed dispatcher]. Independent rows or output partitions own disjoint stores. The native split-output path computes a complete statistic for each partition and uses CTA-local shared memory solely for the warp partials. The partials live through the row reduction and use scalar writes and vector reads [ESTIMATE, seed source]. Input fragments needed for the owned stores stay local through normalization. Preserve the seed's Triton exact-width large-row path and its strided or misaligned path. The Worked Example records CTA mapping, launch settings and the stride/alignment contract.
- The intermediate consumption-path ledger is empty for inter-kernel tensors and MMA operands. Tensor memory allocation is zero [ESTIMATE, seed source].
- [SYNC: none] Same-role threads synchronize on row partials within native CTAs. The seed's programmatic launch dependency orders optional launch paths with respect to stream dependencies.
- [GATHER: none] Input, weight and output addresses are affine in row and feature indices.
- [PHASE: none] Each row reduction is a scalar FP32 reduction across its assigned threads. Producer and consumer warpgroups are absent.

#### D0.2 Record the native warp-partial exchange [VERIFY: sass-derived]

- **Action** — Complete D0.1’s intermediate consumption-path ledger for the native warp-partial exchange and cite the probe in the decision record.
- **Purpose** — Identify which threads own the exchange and verify how they publish and consume its partials.
- **Trigger condition** — After D0.1 adopts the hash-matched seed, account for the native dispatch paths before closing M0.
- **Cost** — The exchange occupies static shared memory and requires a rendezvous among threads assigned to the same row [ESTIMATE, seed source]. Account for its allocation with the native launch bounds in the Worked Example.
- **Depends on** — ⇐ D0.1.

**Intermediate consumption-path ledger for `D0.1`**

| Buffer and path | Producer | Consumer | Lifetime and ownership | Write atom | Read atom |
|---|---|---|---|---|---|
| Native FP32 warp partials, `partial` [SOURCE: smem] | Selected lanes of each participating warp publish its half-warp sums [ESTIMATE, seed source]. | Threads assigned to the same valid row read the published partials to form the full row statistic for normalization [ESTIMATE, seed source]. | Static CTA-local storage with a separate region per row subgroup. Live from publication through a CTA rendezvous for single-row CTAs or a row-subgroup rendezvous for multirow CTAs, ending after the consumer’s final shared load [ESTIMATE, seed source]. | Predicated scalar `STS` in every native entry point [MEASURED, job 1795813162, GB300 seed cubin]. | `LDS.128` plus `LDS.64` on split-output entry points and `LDS.128` on whole-row and paired-row entry points [MEASURED, job 1795813162, GB300 seed cubin]. |

- **Build self-check** — Cite the hash-matched seed’s job-backed `PROBE PASS max_diff=n/a` for the native exchange [MEASURED, job 1795813162]. The probe matches the launched native symbols to disassembly of the loaded cubin and checks scalar publication before the row rendezvous and the listed vector loads after it. A missing symbol or a mismatched exchange sequence fails the probe.
- **Board-side exchange comparison** — N/A. The board reference in `arch_baseline.json` supplies device timing only and has an empty NCU signature and kernel list.

**M0-gate — mandatory checklist**

- [ ] **Entry prerequisite — whole-machine smoke certificate.** Use the existing `PROBE_REQUEST` channel on the current tree. Start from a fresh process on the flagged workload in the Worked Example. Record native compilation/module-load status, launch status and stream synchronization status so a failure is localized to its layer. Then lower, launch and synchronize every official workload at its real shape through `run`, and exercise the stride-aware seed branch once. Record a job-backed `PROBE PASS max_diff=n/a` after the launches complete. Use the runtime crash triage in `agent/student.md` if launch or synchronization fails.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — In the smoke job, use a GPU activity trace of synchronized calls to observe `kernel_count = 1` per official workload, with the flagged workload's native `grid_size` and `block_size` matching the Worked Example [ESTIMATE, seed dispatch and launch geometry]. Record the actual readings as [MEASURED, job N]. This catches extra passes and an unintended dispatch on the flagged workload.
- [ ] **Correctness** [VERIFY: correctness] — Run the unmodified card eval and require a PASS on all official workloads at the tolerances in §5. Record the full-workload result [MEASURED, job N].
- [ ] **Timing record** — Record every official workload's valid device-window timing and the group geometric mean [MEASURED, job N]. Compare the aggregate with the reference and target in §0. M0 closes on smoke, topology and correctness, with timing recorded for the global gate.

**Gate rulings**

- **PASS** records one evidence line for each condition met, with [MEASURED, job N].
- **N/A** removes a structurally inapplicable line discovered at runtime. Smoke and correctness apply throughout the official workload group.
- **DEFERRED** requires all three conditions [ESTIMATE, template rule] together: measured reference reachability within the same resource envelope, measured local nonresponse with a mechanism explanation, and a named planned receiving milestone with a falsification test. Correctness and structural completion are mandatory at M0. Resolve any mechanism miss before closing the gate. The last structural gate settles every deferred item.
- **INFEASIBLE** requires the comparison and stop channel in §6.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| — | Student ledger is empty | — | — |

## 5. Global correctness / performance gate

- **Correctness** — Require a card PASS for every official workload, including shape, dtype and finite-value checks. The SOL-ExecBench evaluator applies `|y − ref| ≤ atol + rtol × |ref|` with `atol = rtol = 0.01` and matched fraction `>= 0.99` [ESTIMATE, evaluator-specified defaults in `eval/leaderboard.py`]. Use the workload-specific tolerance whenever the card provides one.
- **Performance** — Require a complete group timing result and use the geometric mean of the per-workload device readings on the configured basis. The global time criterion is the §0 machine target. A missing workload or mismatched window invalidates the comparison. Use the official full-coverage B200 SOL result for campaign comparisons.
- **Mechanism health** — A compile, launch or synchronization failure goes to the corresponding smoke-stage diagnosis. A footprint mismatch goes to the dispatch and resource contract. A numerical failure with a matching footprint goes to the row reduction, masking, weighting and output conversion.

## 6. Rules

- **Delivery** — Deliver within the decision DAG at any commit granularity. File `M0-gate` as its own acceptance row after the smoke certificate. Freeze the signature and topology on M0 PASS. During the pre-green build, record sub-step commits as NEUTRAL and use job-backed probes for self-checks. Smoke-test newly mounted high-risk mechanisms one at a time. If the same bundle fails twice [ESTIMATE, template rule], unbundle it under the failure-path rules in `agent/student.md`.
- **Measurement** — After green, measure each code-changing commit and record one evidence-linked verdict. Revert clear regressions outside the companion-group exception. Keep differences within the measurement noise at parity. For a bundled commit, join its decision IDs with `+`, state shared budgets and knobs, and attribute the measurement and any revert to the whole bundle. Unbundle an unsuccessful combination before assigning blame to a member.
- **Evidence labels** — Use [MEASURED, job N] for job readings, [MEASURED, official B200] for official results, and [ESTIMATE] with its source or derivation for expected values. Keep the card's correctness, timing and integrity checks intact.
- **Source permissions** — Use the current workspace's `kernel.py`, licensed files under `prior/`, the milestone, the card's read-only harness and configuration, the supplied DSL sources and the certified `hw_kb/` entries. Keep the seed's SPDX notice when reusing it. Paths under the card's reference-source exclusions, the oracle, equivalent upstream implementations and other branches are forbidden. Public technical material is available for mechanism research. Exclude copied online code from the milestone, KB and probes. A source-access or copying violation voids the iteration under the card's L0 rules.
- **INFEASIBLE** — Provide a metric-by-metric comparison to the reference within the same resource envelope. Escalate through meta diagnosis `cause_class: INFEASIBLE` only with BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, driver rule]. A matching-envelope reference that meets the line rules out this disposition.

**Performance-line tightness** (template section B)

> Performance metric lines may appear in early milestones in a relaxed form as health checks, but
> **the comment must state what exactly is being caught and what is let through**; the tightened
> version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
> the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
> DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
> INFEASIBLE.
>
> Performance relaxation during the rebuild phase is distinguished by companion group, not applied
> across the board: **intermediate commits inside a companion group** (declared in the ledger) are
> expected to regress (let through, not refined; the performance account is settled at the group's
> end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can be
> estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
> this step before freezing, rather than letting it through and freezing.
> **Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
> implementation" cannot be told apart from "the concept is useless at this shape", so no forced
> judgment — just A/B and accept the result.
>
> Correctness lines and structural completion items are not subject to tightness tiers — rigid /
> binary throughout, with no relaxed version and no deferral.

## Worked Example

**Card and seed.** `H = 1536` and `ε = 1e-6` [ESTIMATE, fixed card definition]. Start on `wl1`, batch size 1, UUID `88f9970d-0b80-4ccf-9b9a-7790fd916b48` [ESTIMATE, card workload definition]. Submission 107412 reported RUNTIME_ERROR there, timed 7/8, and supplied an empty error detail [MEASURED, official B200, `prior/B200_CAMPAIGN.json`]. Its hash differs from the seed. Submission 106230 timed 8/8 at SOL 0.829062 and submission 106708 timed 8/8 at 0.813159 [MEASURED, official B200]. The recorded leader is 0.929768 [MEASURED, official B200, `prior/baseline-b200.json`]. The seed SHA-256 is `4d294ae5cded66441711e9a517b2e9e897819d61af2933a264f691b725c55639` [MEASURED, current `kernel.py` and `prior/submission.py`, cross-checked with submission 106230]. The source carries an Apache-2.0 SPDX identifier.

**Aligned contiguous seed launch footprint** [ESTIMATE, derived from `kernel.py` and the real shapes in `eval/leaderboard/problem.json`]. Verify at runtime. The grid column counts CTAs, including cluster padding. PDL denotes programmatic dependent launch.

| Workload | Batch | Path | Grid | Threads per CTA | Cluster CTAs | Dynamic shared memory | PDL |
|---|---:|---|---:|---:|---:|---:|---|
| wl1, smoke first | 1 | Native, two output partitions per row | 2 | 96 | 2 | 0 | On |
| wl0 | 7 | Native, two output partitions per row | 14 | 96 | 7 | 48 KiB | Off |
| wl2 | 32 | Native, one row per CTA | 32 | 192 | 8 | 48 KiB | On |
| wl3 | 18 | Native, two output partitions per row | 36 | 96 | 9 | 48 KiB | Off |
| wl4 | 539 | Native, two rows per CTA | 270 | 384 | 2 | 48 KiB | Off |
| wl5 | 14521 | Triton, two rows per program | 7261 | 64 | 1 | Toolchain metadata | Off |
| wl6 | 11949 | Triton, two rows per program | 5975 | 64 | 1 | Toolchain metadata | Off |
| wl7 | 64 | Native, two output partitions per row | 128 | 96 | 16 | 100 KiB | Off |

- **Source-derived bounds** [ESTIMATE] — The aligned native dispatch applies through 1024 rows. Its static row-partial arrays are 192 B for the split-output CTA, 384 B for a one-row CTA, and 768 B for a two-row CTA. The largest native shared-memory request is 100 KiB + 192 B, so the 228 KiB SM limit permits at most two such CTAs per SM by shared memory alone. Apply the stricter register, thread and cluster placement limits from the target and compiled metadata. The seed opts in for the 9- and 16-CTA launches. Require explicit SM100 launch support for those configurations, with the full-coverage official seed result as evidence for this exact source. Check the export against SM100 and compile the local job for the queried GB300 architecture.
- **Triton geometry** [ESTIMATE, seed source] — Above the native dispatch limit, the aligned path covers the full width in three 512-feature slices per row, with two rows and two warps per program and a masked row tail. The contract uses 16-byte alignment for all three contiguous buffers. A valid noncontiguous or misaligned buffer selects the stride-aware path with one row and four warps per program and a masked 2048-element tile.
- **HBM accounting** [ESTIMATE, `2BH + H` BF16 elements at 2 B each] — At the largest card workload the input, weight and output payload totals 89,220,096 bytes per call. Include allocations by the runner, reference and framework, and account for any native allocations separately under the §0 B200 cap.

