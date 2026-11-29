# rsi-fb-020 milestone

## 0. Problem statement and target

- Compute the local expert contribution of grouped, block-scaled FP8 MoE with DeepSeek routing. The frozen card at `eval/leaderboard/problem.json` specifies the destination-passing `run` interface, workload group and eager correctness reference. The SOL-ExecBench judge controls equivalence and integrity.
- [MEASURED, `arch_baseline.json` and frozen card] The performance reference is the official B200 scoring baseline `T_b`. Use the full-group geometric mean over the configured `cupti_kernel_span` device window. The timing anchor and official score objective are in the Worked Example.
- Grade on B200 SM100. Use GB300 SM103 for local correctness, compatibility and diagnosis. Apply the B200 ceilings in the Worked Example, including concurrent CTA allocations. Clamp `FK_TARGET_SMS` to the queried SM count and use the queried count when the override is absent.

target_ms: 0.1102790173
target_window: device

## 1. Problem contract (Math Spec)

Let `T` be token count, `E` global experts, `L` local experts, `H` hidden width, `I` intermediate width and `Q` scale-block width. Let `G` be the group count, `P` the number of scores summed per group, `J` the number of retained groups and `K_r` the number of selected experts.

| Input or output | Storage axes | Type |
|---|---|---|
| Routing logits and bias | `[T,E]` and `[E]` | FP32 and BF16 |
| Hidden states and scales | `[T,H]` and `[H/Q,T]` | E4M3FN and FP32 |
| Gate/up weights and scales | `[L,2I,H]` and `[L,2I/Q,H/Q]` | E4M3FN and FP32 |
| Down weights and scales | `[L,H,I]` and `[L,H/Q,I/Q]` | E4M3FN and FP32 |
| Local expert offset and routing factor | Scalars | INT32 and FP32 |
| Output | `[T,H]` | Caller-owned BF16 |

- **Routing** — Compute sigmoid scores and add bias for selection. Rank contiguous groups by the sum of their highest `P` biased scores. Select the highest `K_r` biased expert scores in the retained `J` groups. Normalize the selected unbiased scores by their sum plus the card epsilon, then apply the routing factor. Include remote selections in the denominator and accumulate contributions within the local expert interval. The card governs selection boundaries.
- **Expert output** — Dequantize inputs and weights using their block scales. The first projection produces halves `x1` and `x2`, in that order. The down projection consumes `x1 × x2 × sigmoid(x2)`. Sum routing-weighted local contributions per token and store the final BF16 result. Tokens with no local assignments contribute zero.

## 2. Decision DAG + phase order

| Phase | Goal and dependency | Closing gate |
|---|---|---|
| M0 | D0.1 adopts the staged seed and establishes repeatable workload coverage on that lineage. Root decision. | `M0-gate` |

- [MEASURED, `arch_baseline.json`] The board reference anchors the timing report and has no per-kernel NCU record. Use the hash-matched seed's GB300 preflight for mechanism comparison and its official B200 result for candidate promotion.

## 3. Decision details

### M0 — seed adoption and workload coverage

#### D0.1 Adopt the verified seed and replay the official failure [VERIFY: correctness]

- **Action** — Adopt the staged seed byte for byte, then replay the reported failed workload against the exact seed and failed submission sources with matching card inputs and launch checks.
- **Purpose** — Restore an executable foundation and identify whether the official failure reproduces on the local setup, so a later candidate can be evaluated against a verified full-coverage control.
- **Trigger condition** — The current student ledger is empty and the run stopped before any decision executed. [MEASURED, `prior/B200_CAMPAIGN.json`] Submission 106686 is the full-coverage seed. Submission 107841 is the latest completed result and returned `RUNTIME_ERROR` for the workload in the Worked Example.
- **Cost** — Two isolated diagnostic runs and a full seed correctness run. Preserve the seed and card files. Use the same frozen tensor inputs and scalars for both arms, including the same realized random tensors. Match shapes, dtypes, strides, alignment, destination allocation, runtime versions, device and stream setup. Capture cold and warmed launch outcomes and the selected dispatch and launch configuration. If a launch fails, use a synchronized diagnostic replay to record the first failing call or launch role and the original error. Compare the SM100 target, specialization and compiled resource metadata where available. Record the hashes, job IDs and both outcomes in the ordinary decision ledger, including when the error does not reproduce locally.
- **Depends on** — None.

**Seed data flow and intermediate consumption ledger** [MEASURED, staged source and archived hash-matched SM100a compiler record]

| Producer → consumer | Ownership and lifetime | Check |
|---|---|---|
| Clear → route and down | Stream-ordered reset of expert counts and token-major FP32 output scratch. | Verify the seed writes zero local output for a token with no local assignments. |
| Route → plan → projections and SwiGLU | Global per-expert token IDs and FP32 route weights feed a packed row plan. Prefix offsets and the tile-to-expert map preserve the same row ownership across both projections. | Check that live tiles cover the routed rows and that invalid rows cannot reach a projection store or the scatter. |
| Gate/up → SwiGLU → down | Gate/up holds FP32 tile sums across reduction blocks and writes row-major FP32 scratch. SwiGLU writes packed E4M3FN terms per channel block with separate block-major FP32 scales. The down CTA stages the packed activation terms in its own shared operand buffer [SOURCE: smem]. Its companion shared buffer stages the weight tile for reuse across the terms. | Match the compiled producer and consumer access families in the Worked Example and attribute them to the operand buffers. A missing or mismatched family falsifies the staging evidence. |
| Down → finish | Down holds the FP32 tile sum, weights each row, and adds it by token into cleared FP32 output scratch. Finish consumes the scratch and casts once to BF16. | Verify output overwrite, repeated-token accumulation and input integrity with the frozen judge. |

- **Dispatch and live set** — Each projection CTA owns one expert row tile and one output-channel tile. Both projection grids use a capacity bound and guard against the live tile count. Only the pointwise SwiGLU launch uses persistent scheduling in the long-sequence regime. At entry retain tile ownership, route/address state and validity. During the loop retain scales, current operand fragments and partials, and the running FP32 sum. Release the current partial after scale promotion. At drain retain the sum and destination indices through writeback. Count operand and scale staging, compiler-managed completion and any reduction scratch against simultaneous residency.
- [SYNC: none] Projection supply and consumption are compiler scheduled inside the same CTA. Stream order publishes cross-launch intermediates. [PHASE: none] There are no independently scheduled same-role consumer warpgroups.
- [GATHER: serial] Tile metadata resolves before dependent operand addresses. Gate/up reuses routed token IDs across reduction blocks. Down reads packed rows and resolves token IDs and weights for output scatter.
- **Issue order** — For sparse projection consume the supplied block after its same-trip completion, including TMEM readback before partial promotion. For standard projection preissue blocks in the prologue, wait for the block being consumed and let younger copies overlap its MMA and scale promotion. Drain outstanding copies at exit. The Worked Example records the seed's starting depths. The contract freezes the supply and consumption relationship and the intermediate ABI.

#### M0-gate — seed smoke, correctness and mechanism

- [ ] **Entry prerequisite** — Obtain a passing whole-machine smoke probe of the hash-matched seed on the representative card inputs in the Worked Example. Record the job that confirms all launch roles lower and complete.
- [ ] **Correctness and identity** [VERIFY: correctness] — Run the full frozen card judge and integrity checks on the seed, verify its source hash, and link the matching full official B200 result. Record the local device-window geomean against `T_b` using the same call boundary for the timing ledger.
- [ ] **Paired replay** — Attach both hash-matched replay results with their dispatch, launch outcomes and resource checks. If both arms complete locally, record the official failure as unresolved. Keep the verified seed as the promotion control in either outcome.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Match the seed's ordered launch roles, grids and CTA sizes on the replay input, with zero local-load and local-store sectors in both projections and `stall_long_sb` within the Worked Example bounds. Confirm shared operand staging with a recorded compiled-footprint probe and report its instruction families as evidence. Check B200 resource compliance using the actual rounded SM100 allocations. Attribute a mechanism miss before closing M0.

**Advisory NCU analysis** — Compare the two local arms on matching dispatches for launch footprint, `stall_long_sb` and local-memory sectors. Use these measurements to localize differences. Official B200 completeness and score govern promotion.

## 4. Known dead ends

| Evidence | Decision implication |
|---|---|
| [MEASURED, official B200 campaign and hash-matched diff] Submission 107841 failed the sparse replay workload. Its changed effective depth is restricted to long-sequence down projection. | Replay the observed workload before attributing the error to the depth change. |

## 5. Global correctness / performance gate

- Preserve the frozen card inputs, outputs, tolerance, integrity checks, workload coverage and timing protocol. Use the replay workload for diagnostic reproduction only. Select any eventual repair or fallback by general input or runtime properties.
- Retain the verified seed while coverage or payoff is pending. Promote a candidate only when the exact submitted source meets all official B200 workloads and improves on the seed's official SOL. Use GB300 measurements for correctness, compatibility and diagnosis.

## 6. Rules

- Deliver decisions at any granularity allowed by the DAG. Record one sourced reading per commit. Before first green use NEUTRAL compile and local-contract probes. After green preserve the performance watermark beyond measurement noise. A bundled delivery joins decision IDs with `+`, names the shared budgets and receives one ruling as a unit.
- File each gate as its own acceptance row. After green, a notes-only gate may reuse a same-tree KEEP reading. A kept delivery with `[CLOSES: M<k>-gate]` files a separate gate row for that reading. Freeze the M0 signature and resource topology at closure.
- Smoke new high-risk launch mechanisms individually. If the same build bundle fails twice in succession, unbundle it. Mark any temporary conservative substitute with `[PLACEHOLDER: D<x>.<y> → <real form>]` and restore the intended form with `[RESTORED: D<x>.<y>]` before gate acceptance.
- Label observed readings [MEASURED] and derived bounds [ESTIMATE], with their sources. **PASS** takes one dated or job-linked evidence line. **N/A** removes a line found structurally inapplicable at runtime. **DEFERRED** requires a comparable reference meeting the line, measured local insensitivity with an explanation and a later gate that can falsify it. Resolve every deferred line at the last gate. **INFEASIBLE** requires a metric-by-metric reference comparison and a driver-accepted meta reachability ruling. A comparable reference that meets the line rules out INFEASIBLE.
- Read the staged source, its `prior/` records, the identified replay artifact, the frozen `eval/` card and licensed public references. Use the existing replay sources in place for diagnostics. Oracle-only paths are forbidden student inputs. Keep kernel bodies out of this milestone and hardware-interface examples in the certified KB. The harness rejects copied online code, unlicensed reuse, guard edits and workload lookup or output shortcuts.

### Tightness rules

- An early performance health check must identify the failure it catches and the variation it allows. Tighten it in the phase that owns the lever. A miss beyond the relaxed band uses the three-condition DEFERRED analysis or the INFEASIBLE ruling.
- Intermediate regression inside a declared companion group is settled at that group's closing gate. Refine an independent regression within its step when the expected gain can be estimated as positive. Use A/B when the magnitude is unknown.
- Correctness and structural completion are binary at every gate and are ineligible for relaxation or deferral.

## Worked Example

- **Card and timing** [MEASURED, `arch_baseline.json`, frozen card, `prior/B200_CAMPAIGN.json`] — The B200 `T_b` device geomean is `4.842529581887931 ms` over `19` workloads. The `T_SOL` geomean is `0.1102790173 ms` and the official leader objective is `1.000000`. [ESTIMATE, quotient of the two geomeans] The target is `43.9116×` versus `T_b`. [ESTIMATE, fixed card literals] `E=256`, `L=32`, `H=7168`, `I=2048`, `Q=128`, `G=8`, `P=2`, `J=4`, `K_r=8`, epsilon `1e-20`. Judge defaults are `atol=rtol=1e-2` and a matched ratio of at least `0.99`. Smoke on `wl0`, `wl4`, `wl8` and `wl9` exercises short, standard direct and long-sequence dispatch.
- **Seed arm** [MEASURED, current source hash and official B200 campaign] — Submission **106686** scored **0.932883**, **19/19** workloads. Current `kernel.py` and `prior/submission.py` match SHA-256 `74989d7b871da2f56140eefa81153d42f9c1f3ee01f9316dfca995ebcc244231`.
- **Failed arm** [MEASURED, archived source hash and official B200 campaign] — Submission **107841** scored **0.883864**, **18/19** timed. Replay the archived `.artifacts/rsi-fb-020_261128-004452-fa28/best/kernel.py` relative to the instance root, SHA-256 `11731c72e47827c2c3d740d588be07fc9115f5804e4b8618a8f301c135c2e1d0`. The official `RUNTIME_ERROR` had no attached detail. It maps to `wl0`, UUID `b8f4f012-a32e-4356-b4e1-7665b3d598af`, `T=7`. Both arms select sparse dispatch with one stage in each projection on that workload. The diff changes down depth from three to two only at `T≥2048`. [ESTIMATE, based on the frozen card] Compare the saved routing tensors, the card-generated FP8 inputs and block scales, the expert offset `192` and routing factor `2.5` in both arms.
- **Seed settings** [MEASURED, hash-matched staged source] — Sparse `T≤80` is weight-first with a row tile of `16` and stage depth `1`. Standard `T>80` is activation-first with a row tile of `32` and starting depth `3`. Both use `128` output and reduction widths and `4` warps per projection. Planning uses `1` warp. Route capacity is `8T` packed rows and `ceil(8T/M)+32` tiles at projection row tile `M`. SwiGLU stores `3` E4M3FN terms per block. It uses `4` rows per direct CTA and, at `T≥2048`, `8` rows per persistent CTA with `8 × effective_sms` CTAs.
- **SM100 precision and resource controls** [MEASURED, archived aligned seed SM100a compilation and disassembly job 1795827734] — Sparse uses dense E4M3 `tcgen05.mma.cta_group::1.kind::f8f6f4` with FP32 partials. Standard unpacks E4M3 to FP16 for `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`. Both accumulate in FP32. Recorded dynamic shared bytes and TMEM columns per CTA are `(18440,32)` and `(22536,64)` for sparse gate/up and down, then `(41224,0)` and `(57608,0)` for standard gate/up and down. Sparse shared operands use `STS.128` to MMA shared-descriptor reads. Standard shared operands use `LDGSTS.E.BYPASS.128` to `LDSM.16.M88.4`. Use the compiler record for resource accounting and the instruction families as diagnostic report evidence.
- **Local mechanism control** [MEASURED, current GB300 preflight job 1795841061] — On `wl0`, ordered launch grids for clear, route, plan, gate/up, SwiGLU, down and finish are `25, 7, 32, 1152, 14×16, 2016, 25`. Planning uses `32` threads and the other launches use `128`. Both projections report zero local load/store sectors. The maximum sampled `stall_long_sb` is `9.82` for gate/up and `8.26` for down. [ESTIMATE, measured maxima plus 25%, rounded up] Match the launch footprint and zero spill exactly. Allow `stall_long_sb` up to `12.28` and `10.33`, respectively, to catch substantial dependent-load regression while allowing sampling variation.
- **B200 capacity bounds** [ESTIMATE, the capacity model in `prior/HARDWARE.md` and the run policy] — Normalize each verified operand type and instruction path to a B200 ceiling of `1.0`. Cap local scheduling at `148` SMs with the runtime override. Shared limits are `48 KiB` static/default per CTA, `227 KiB` with opt-in and `228 KiB` per SM. Register limits are `65536` 32-bit words per SM and `255` per thread. Also enforce `64` resident warps, `2048` resident threads, `32` resident CTAs per SM, `1024` threads per CTA, `8` CTAs per portable cluster and `512` TMEM columns (`256 KiB`) per SM. Apply allocation granularity and the strictest concurrent residency limit. Include native allocations, harness allocations and runtime headroom within `180000000000` HBM bytes.
