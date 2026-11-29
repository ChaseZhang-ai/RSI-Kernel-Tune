# rsi-fb-025 milestone

## 0. Problem statement and target
target_ms: 0.0020090193
target_window: device

- **Operator** — FlashInfer-track RMSNorm with a fixed hidden dimension, a shared weight vector, and a destination-passing output. The immutable shape set is in the Worked Example and [the card](eval/leaderboard/problem.json).
- **References** — The card's eager FP32 definition is the numeric judge. The official B200 scoring baseline is `T_b` from [arch_baseline.json](arch_baseline.json). Submission `106242` is the M0 seed and launch-coverage reference. Use [the card runner](gpu_entry.sh), [the bench](eval/bench.py), and [the profiler entry point](eval/ncu_run.py). This run has no collected reference NCU signature.
- **Hardware** — Grade on B200 SM100 and build and check locally on GB300 SM103 under the locked runner. Use B200 limits for resource accounting on both. The resource envelope is in [the hardware policy](prior/HARDWARE.md).
- **Target basis** — Use the full-card geometric mean in the `cupti_kernel_span` device window. The configured threshold is the measured B200 `T_b` device reference divided by the run's equivalence ratio [ESTIMATE] approximately 7.4082 from the reference and configured target. The campaign tracks the official B200 SOL leader. [Run configuration](student/governor_ledger.jsonl), [B200 evidence](prior/B200_CAMPAIGN.json)

## 1. Problem contract (Math Spec)

| Tensor | Shape and dtype | Layout and role |
|---|---|---|
| `hidden_states` | `[B,H]`, BF16 | Batch rows with the hidden axis last |
| `weight` | `[H]`, BF16 | Per-hidden-element weight shared by all rows |
| `output` | `[B,H]`, BF16 | Caller-allocated result in input-row order |

- With `x` and `w` promoted to FP32, let `s[b] = sum_j(x[b,j]^2) / H`. The output element is `BF16((x[b,h] * rsqrt(s[b] + epsilon)) * w[h])`. The card fixes `H` and `epsilon` as listed in the Worked Example.
- The entry point `run(hidden_states, weight, output)` writes the supplied output on the current CUDA stream. The card governs the reference, comparison, and timed boundary. [Definition](eval/leaderboard/problem.json), [Window contract](window.toml)

## 2. Decision DAG + phase order

| Phase | Decision order | Closing row |
|---|---|---|
| M0 seed adoption | D0.1 → D0.2 | M0-gate |

## 3. Decision details

### M0 — Adopt the B200-confirmed architecture

Complete the seed delivery and establish a full-card green checkpoint before B200 tuning.

#### D0.1 Adopt and certify the checked-in seed

- **Action:** Adopt the checked-in `kernel.py` as the M0 implementation and record its seed hash and whole-card GPU smoke evidence under `notes/` for the D0.1 delivery. [VERIFY: correctness]
- **Purpose:** Establish a runnable foundation whose real-shape launch coverage can be compared with the confirmed official seed, including the two workloads that failed in a later submission.
- **Trigger condition:** The lineage has no delivered M0 decision or full-card correctness result, and `kernel.py` matches the official seed SHA-256 in the Worked Example.
- **Cost:** Retain the seed's existing per-call dispatch, FP32 row reduction and weighting, and BF16 output write. The fused launch owns its row result and uses no inter-kernel ABI, global scratch, or TMEM. The eligible native path uses a CTA-local warp-sum exchange, with duplicated row statistics in the split-output regime. Other calls use the seed's stride-aware Triton path. The activation live range spans the native exchange. The source fixes the launch geometry and exchange sizing in the Worked Example. [ESTIMATE, checked-in source] No tensor MMA intermediate consumption paths or dedicated producer/consumer roles. [SYNC: none] [GATHER: none] [PHASE: none]
- **Depends on:** none

#### D0.2 Certify the adopted seed's reduction topology

- **Action:** Record the seed's CTA-local reduction exchange, dependency order, and segmented live-set contract for every dispatch route in the M0 certificate. [VERIFY: correctness]
- **Purpose:** Establish which FP32 statistic fragments travel through shared memory and which activation and weight fragments remain resident across the exchange.
- **Trigger condition:** The seed-adoption smoke has established dispatch coverage and the reduction topology certificate is missing.
- **Cost:** The native single-row CTA and split-output routes publish warp partials to a CTA-owned shared buffer and synchronize before the output owners read and merge the partials. Split CTAs each finish their own row statistic before the partition's output. Both native routes issue weight loads ahead of the local reduction and carry the weights and widened activations across the rendezvous. The stride-aware Triton route uses a CTA-owned shared buffer for warp partials, then reuses it for the row-total broadcast and synchronizes before the broadcast read. Its activation fragment spans both handoffs. Weight issue starts after the broadcast rendezvous and can overlap the final statistic read and inverse RMS calculation. The Worked Example records the store and load families, fragment sets, live-set caps, and rendezvous counts observed on the seed. Keep the upstream FP32 output fragment dead after BF16 packing. If the probe exposes spills, shorten conversion live ranges first, then reuse dead address and conversion temporaries. Persistent spills falsify the live-set contract and require a report to meta. B200 reference parity is unverified.
- **Depends on:** ⇐ D0.1

#### M0-gate — Gate checklist

- [ ] **Entry prerequisite — whole-machine smoke certificate.** On the delivered seed hash, use the locked GPU runner and the real card inputs and DPS outputs. Invoke the normal entry point on every workload and synchronize each launch. Record successful lowering, launch, and completion by workload name, with explicit `wl7` and `wl8` results. Record the certified smoke probe as `PROBE PASS max_diff=n/a` after all launches complete.
- [ ] **Architecture conformance.** Check the delivered SHA-256 against the official seed hash in the Worked Example. Confirm the launch selections and compiled resource metadata where exposed against the seed configuration and the B200 envelope.
- [ ] **Reduction topology conformance [VERIFY: correctness].** Require a same-seed GPU probe PASS covering the native single-row CTA, native split-output, and Triton routes. Verify synchronized completion and CTA-owned exchange storage within the route budgets in the Worked Example. Require zero spills or zero bytes of per-thread local storage, according to the available metadata. Attach the binary's store/load families, dependency trace, and segment live-set readings as report evidence. A missing exchange phase, a broken producer-consumer dependency, or a spill falsifies conformance. Record B200 reference parity as unverified.
- [ ] **Mechanism-verification line [VERIFY: correctness] — dispatch coverage.** The synchronized smoke must complete every expected dispatch, with zero missing or failed workload launches [ESTIMATE, parity with the measured coverage of submission 106242]. Confirm device activity separately for `wl7` on the eligible native single-row CTA path and `wl8` on the Triton path using the GPU probe or the card's device activity collector. Aggregate timing alone cannot close this line.
- [ ] **Correctness [VERIFY: correctness].** Submit `M0-gate` as a separate row for the same tree. Require the unscoped card's correctness PASS and a valid device-time result for every workload, with individual evidence for `wl7` and `wl8`. Record the geometric mean and its ratio to the measured `T_b` reference. M0 closes on launch coverage, architecture conformance, and correctness. The run stop threshold applies independently.

| Gate ruling | Required record |
|---|---|
| PASS | One line per satisfied item with the `[MEASURED, job N]` evidence. |
| DEFERRED | A measured same-envelope ref pass, measured local nonresponse with mechanism, and a named later gate that can close the line. M0 smoke, correctness, and structural completion require closure here. |
| INFEASIBLE | Apply the Rules stop clause with a metric-by-metric reference comparison. |
| N/A | Remove a line only when runtime evidence shows it is structurally inapplicable. Full-card coverage, including the two named workloads, is required. |

## 4. Known dead ends

- [MEASURED, official B200 submission 106673] A different source returned `RUNTIME_ERROR` on `wl7` and `wl8` with empty grader details. This run has no measured failure mechanism. Use the M0 smoke to localize any reproduction by workload and dispatch path. [Campaign record](prior/B200_CAMPAIGN.json)

## 5. Global correctness / performance gate

- Apply the SOL-ExecBench judge on the full immutable workload set. For finite values the default match bound is `abs_error <= 0.01 + 0.01 * abs(reference)` with a matched fraction of at least `0.99` per output, as specified in [the card evaluator](eval/leaderboard.py). Preserve its sanity, input integrity, stream, and timing checks and any card-level overrides.
- A missing device reading or launch error is a coverage failure. For a runtime crash, localize the first failing workload and run the student's sanitizer triage on that path. For a completed launch with a numeric mismatch, use the card's per-output diff to check the reduction, weight broadcast, and output conversion.
- Record the unchanged device window and full-set geometric mean against the matching `T_b` reference. Use local GB300 results for correctness and diagnostics and official full-coverage B200 results for SOL ranking.

## 6. Rules

- Use the prescribed phase order. Deliveries may bundle compatible decisions and must record shared budgets and knobs under their joined IDs. Run build self-checks with GPU probes and record ungated build steps as NEUTRAL. Use a separate gate row for acceptance. After green, price each code change once on the measured tree and protect the best watermark within the noise floor. Record failures of a bundle against the composite ID. Reuse the last same-tree KEEP reading for eligible notes-only rows.
- Mount new high-risk launch mechanisms individually and run a smoke after each. If the same whole-machine bundle FAILs twice in a row, unbundle before retrying. Use the placeholder and restored ledger tags for any temporary fallback under POLICY §3. Close every deferred item at the last structural gate as PASS or INFEASIBLE. Preserve the M0 signature and topology on close.
- Mark observations `[MEASURED]` with the job or official submission and mark derived expectations `[ESTIMATE]` with their basis. Apply all B200 resource ceilings locally and on export, including the framework's `FK_TARGET_SMS` clamp for SM-sized resources. Preserve the card's inputs, checks, and timing protocol.
- **Source boundary** — The student may read the workspace seed `kernel.py`, the card and its runner, `prior/` provenance and campaign data, the Triton hardware KB, and permitted public docs. Teacher-only oracle, recon, and reference-source trees are forbidden. Reject protected-source copies, implementation bodies in the milestone, and public code copied into a milestone, probe, or KB. Record provenance and reuse code only with a permitting license.
- **INFEASIBLE** — Give metric-by-metric same-window reference evidence and a measured or grounded lower bound. A reachable ref within the same envelope cannot justify this ruling. The stop is issued through a meta diagnosis of `cause_class: INFEASIBLE` only when reachability is BLOCKED and `floor_opt > target × 1.20`, as required by POLICY.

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

- **Card constants** — `H = 4096`, `epsilon = 1e-5`, BF16 storage and FP32 computation. [Card definition](eval/leaderboard/problem.json)
- **Seed identity** — [MEASURED, official B200 submission 106242 and local SHA-256] `kernel.py` and `prior/submission.py` both hash to `2686d9d2a4cf13114fd6f47d63c36952398dbeed2ecde12d55e12f742fdfbd00`. The submission timed 14/14 workloads at SOL 0.715703 and 0.00765143 ms geometric mean. [Official seed results](prior/baseline-b200.json)
- **Launch contract** — [ESTIMATE, from the seed source] The native path applies to positive batches up to 256 with contiguous tensors, 32-byte pointer alignment, and compute-capability major 10. It uses 256 threads per CTA and 32 bytes of logical shared storage for warp sums per CTA. The single-batch case uses 8 output partitions, each reducing the full row. The other eligible batches use 1 CTA per row. The stride-aware Triton path uses 4 warps and 1 CTA per row. Each route fuses the row reduction and weighted output into one device kernel launch per call.
- **Reduction exchange** — [MEASURED, locked GB300 seed capture, 2026-11-27 18:51 UTC, and job 1795804944] The `wl7`, `wl1`, and `wl8` launches represent the native single-row CTA, native split-output, and Triton routes respectively. The same Triton binary served every Triton workload on the card. The instruction order below is static SASS evidence for the launched SM103 seed. B200 reference parity for this topology and its live sets is unverified.

| Route and CTA-owned buffer | Store family | Load family | Dependency and overlap order |
|---|---|---|---|
| `one_row` and `split_row` spend 32 B per CTA on 8 FP32 warp partials, live from publication through the owner reads | Predicated scalar 32-bit `STS`, one partial per warp | Two `LDS.128` reads per participating thread | Lane accumulation and warp shuffle reduction precede publication. One CTA barrier orders the stores before the reads. All threads consume the partials in `one_row`. In `split_row` the non-owners exit after the barrier and only the output-owning warp consumes them. Weight loads issue before lane reduction. Weight unpacking interleaves with the post-barrier FP32 merge before inverse RMS. |
| `_rmsnorm` spends 16 B per CTA on 4 FP32 warp partials and reuses the buffer's first slot for the row total | Predicated scalar 32-bit `STS` for partial publication and again for the total | Predicated scalar 32-bit `LDS` for the partials, scalar 32-bit `LDS` for the broadcast | Warp shuffles precede partial publication. The first CTA barrier orders that publication before the merge lanes load and shuffle the partials. The merged total replaces slot zero. The second CTA barrier orders its store before all threads read it. The first weight load issues after that barrier and before the final shared read and inverse RMS. Later weight loads interleave with output arithmetic. |

- **Segment live-set bill** — [MEASURED, register liveness from the same seed cubins with `nvdisasm -lrm narrow`] The native output owners carry 16 widened FP32 activation words and 8 packed BF16 weight words per thread across the CTA barrier. The Triton route carries 32 widened FP32 activation words per thread across both barriers. Each cell shows the observed total peak followed by the non-accumulator cap in 32-bit live GPR words per thread. Caps subtract only identified FP32 reduction values where the live total exceeds the cap. The inverse RMS scalar counts toward the cap.

| Segment | Coexisting fragments besides address and conversion temporaries | `one_row` total / cap | `split_row` total / cap | `_rmsnorm` total / cap |
|---|---|---:|---:|---:|
| Load and lane accumulation | Packed and widening activation, FP32 square partials, early packed weight in native output owners | 33 / ≤31 | 34 / ≤31 | 43 / ≤42 |
| Warp reduction and partial publication | Widened activation, FP32 shuffle partials, packed weight in native output owners | 30 / ≤28 | 31 / ≤29 | 45 / ≤43 |
| Barrier through CTA partial merge | Native activation and weight fragments, including early weight unpacking, coexist with warp partials through inverse RMS. Triton carries widened activation through the merge and total publication. | 34 / ≤30 | 34 / ≤30 | 42 / ≤42 |
| Broadcast rendezvous through inverse RMS | Triton widened activation, first weight fragment, and row total or inverse RMS | — | — | 47 / ≤47 |
| Weighted output and pack | Activation or normalized FP32 fragments, inverse RMS, weight fragments, and packed BF16 output | 30 / ≤30 | 30 / ≤30 | 49 / ≤49 |

- **B200 resource check** — [ESTIMATE, from job 1795804944 launch metadata and the B200 envelope] With per-warp register allocation rounded to 256 words, the 40-register native launches bound residency to 6 CTAs per SM and the 52-register Triton launch to 9 CTAs per SM. Shared storage at those bounds is 192 B and 144 B per SM respectively. Job 1795804944 reported zero local bytes per thread for both native kernels and zero Triton spills [MEASURED, GB300].
- **Reference and campaign** — [MEASURED, official B200 `T_b` snapshot] `0.014883222483670928 ms` full-set device geometric mean. [MEASURED, official B200 submission 104799] SOL leader `0.904060` in the campaign snapshot. [Reference](arch_baseline.json), [Campaign record](prior/B200_CAMPAIGN.json)

| Workload | Batch size (card) | B200 `T_b` ms [MEASURED, board] | B200 seed ms [MEASURED, submission 106242] |
|---|---:|---:|---:|
| wl0 | 7 | 0.007584 | 0.003296 |
| wl1 | 1 | 0.008800 | 0.003088 |
| wl2 | 34 | 0.007552 | 0.003169 |
| wl3 | 170 | 0.007728 | 0.003600 |
| wl4 | 14418 | 0.057104 | 0.041343 |
| wl5 | 11832 | 0.048336 | 0.035280 |
| wl6 | 64 | 0.007552 | 0.003248 |
| **wl7** | **16** | 0.007584 | **0.003200** |
| **wl8** | **10827** | 0.044864 | **0.032860** |
| wl9 | 8804 | 0.037856 | 0.027839 |
| wl10 | 63 | 0.007552 | 0.003296 |
| wl11 | 79 | 0.007584 | 0.003312 |
| wl12 | 14509 | 0.057601 | 0.041696 |
| wl13 | 15 | 0.0075845 | 0.003216 |

- **Priority smoke cases** — `wl7` is `a497c980-9e07-44cc-80c6-fc647ab29e84`. `wl8` is `d1337dc1-e869-4174-9dcc-0f68950d3fef`. Their official-derived timings above describe the seed reference and do not impose per-workload latency gates.
