# rsi-fb-018 milestone

## 0. Problem statement and target

```text
target_ms: 0.0008546855
target_window: device
```

- SOL-ExecBench 227, operator 018 MLA paged decode, runs natively on actual B200 SM100. The target above is the existing theoretical stop for the full-card device geomean.
- [MEASURED, `measured.json`] Forge job 1796485916 is the control for the supplied `kernel.py`: 47 passed, 47 timed, 0.9421 local mean SOL and 23.8 µs CUPTI device-span geomean. Jobs 1796488812, 1796489890 and 1796490703 independently passed and timed all 47, at 0.9419, 0.9420 and 0.9420 SOL and 23.8 µs each. The first native student delivery is D1.1 and its candidate measurement.
- **Promotion requires a distinct candidate that passes and times all 47 and reaches local mean SOL ≥ 0.971078**, the supplied live public B200 v1.1 tenth-place cutoff, official ID 61345. The public entry's 12.035 µs latency is context. Use the reported local mean SOL directly for the promotion decision.
- [MEASURED, `regimes.json`] Batch 1 averages 0.925607 across 15 cases and batch 16 averages 0.936888 across 16. Together they account for 78.1% of the mean deficit to SOL 1. Batch 64 averages 0.962731 across 16. [ESTIMATE, score arithmetic] With batch 64 held at that mean, the other 31 cases need a combined mean of approximately 0.979384. D1.1 covers eight cases averaging 0.918525, with 0.013868 of full-card score headroom to SOL 1 versus the required gain of about 0.0316. The first gate tests the mechanism. The later gates test whether its gains extend across enough cases.

## 1. Problem contract (Math Spec)

- Each row visits its half-open CSR interval. For each head and indexed occurrence, compute the sum of the content and positional dot products, scaled by the supplied `sm_scale`. Return the softmax-weighted sum of the selected CKV vectors in BF16 and the base-two log of the softmax denominator in FP32. Empty rows write zero BF16 output and negative-infinite FP32 LSE.
- Honor repeated and out-of-order page IDs, nonuniform lengths, empty rows and legal inputs outside the measured ranges. Each visit uses the supplied offsets and indices. Retain the ordinary BF16 dot operands and value weights of the tensor-core route, FP32 logits and online softmax state, and destination-passing interface. Preserve the split numerator's storage rounding where the existing route uses it. The candidate can change reduction grouping, subject to official correctness on both destinations.
- The inputs, evaluator, clock, correctness and timing protocol are frozen.

## 2. Decision DAG + phase order

| Phase | Goal | Decision | Closing gate |
|---|---|---|---|
| M0 | Accept the exact measured control | D0.1 | M0-gate |
| M1 | Fuse the split handoff for moderate batch-1 rows | D1.1 | M1-gate |
| M2 | Apply row-owned split work to batch 16 while sharing each cache tile across heads | D2.1 | M2-gate |
| M3 | Parallelize the short batch-1 route within one launch | D3.1 | M3-gate |

```text
D0.1 -> M0-gate PASS -> D1.1 -> M1-gate
M1-gate KEEP -> D2.1 -> M2-gate
M1-gate REVERT -> stop this design
M2-gate KEEP -> D3.1 on D1.1 + D2.1 -> M3-gate
M2-gate REVERT -> D3.1 on D1.1 -> M3-gate
M3-gate KEEP -> retain D3.1
M3-gate REVERT -> retain the last accepted artifact
Any candidate gate that meets the promotion rule -> stage that exact artifact and stop the search
```

KEEP means retain an experimentally supported change for further tuning. The theoretical device stop is checked independently at every measured gate.

## 3. Decision details

### D0.1 Accept the measured control

- **Action** — Record job 1796485916 and the three confirmations against the supplied source. Label the unchanged source as the comparison control.
- **Purpose** — Establish the paired comparison for the first changed native delivery.
- **Trigger condition** — Start of this milestone.
- **Cost** — Use the four completed jobs. Proceed directly to D1.1.
- **Depends on** — The supplied source and measurement record.

### M0-gate

- [x] Mechanism-verification line [VERIFY: correctness] The supplied record ties the exact baseline to B200 job 1796485916, with all 47 passing and timed. The supplied current regression status confirms that wl37 and wl46 both passed on that baseline.
- [x] Record the device geomean, local SOL and three independent confirmations from §0.

### D1.1 Fuse the batch-1 split producer and merge in a thread-block cluster

- **Action** — Add one separately reversible native route for batch 1 with total index count in the coarse range above 128 through 1024. Keep the existing 32-page split and tile math. Launch one eight-CTA thread-block cluster per four-head group. Inside each cluster, use the actual CSR interval to assign consecutive 32-page splits as evenly as possible across ranks. Each rank loads its query group once, computes each split's existing FP32 peak, denominator and numerator, and folds its splits into one FP32 rescaled summary. Publish one summary per rank in distributed shared memory. After a cluster barrier, stripe the 512 output columns across ranks so each rank combines the peer summaries for its own columns and writes those columns directly. One designated rank writes each group's LSE. Use a final cluster barrier before any rank exits while peers may still read its shared memory. This path replaces the producer launch, global `Partial`/`Stats` buffers and merge launch with one kernel.
- **Purpose** — Remove a kernel boundary and global materialization of wide partials for eight low-scoring cases while keeping parallel KV gathering. The head groups provide independent clusters for batch 1. The existing split producer issues about 7–32 CTAs on these cases and the new grid issues 32, including ranks that can be idle on shorter rows. [ESTIMATE, source arithmetic] Each old live split stores 32 KiB of FP32 numerators across 16 heads, plus stats, and the merge reads those numerators back. The new design has at most 32 live 8 KiB rank numerators across the four clusters, costing one local fold when a rank owns multiple splits and peer reads during the final merge.
- **Trigger condition** — M0-gate PASS. The native route is selected with batch and total index count, and execution within it is controlled by CSR intervals. The existing general dispatch covers the other input ranges.
- **Cost** — One isolated full-card native Forge candidate evaluation. The main trade is up to four cache gathers per page across head groups versus one in the baseline. Four-head fragments can incur MMA padding, and the split fold, distributed shared-memory reads and barriers can consume the launch savings. Verify cluster launch support and residency on the actual compiled B200 artifact. Register spills, shared-memory limits and occupancy are part of this experiment.
- **Depends on** — M0-gate PASS. D1.1 is the first concrete code change and measurement.

Mechanism-verification line [VERIFY: correctness] Verify that each split contributes exactly once to every head, that tail loads use the row end, and that empty ranks contribute zero numerator and denominator with an absent peak. Skip empty contributions before peak subtraction so no path evaluates the softmax of an all-empty row as infinity minus infinity. Merge nonempty states by rescaling each numerator and denominator to the common maximum with base-two exponentials. Verify single writers for every output element and LSE, and check that all ranks participate in both cluster barriers even for an empty row. Address arithmetic must cover the legal CSR and page address ranges without overflow.

### M1-gate

- [ ] Mechanism-verification line [VERIFY: correctness] Verify the isolated route, split coverage and shared-memory handoff on actual B200. Inspect singleton, empty-rank, partial-tile and repeated/out-of-order page cases. Confirm one device launch and absence of the two global scratch allocations on the affected route, and compare the compiled resource use and any spills with the proposed rank ownership.
- [ ] Require a frozen Forge verdict with 47 passed and 47 timed, including wl37 and wl46. Any correctness, launch or timing failure rejects the edit.
- [ ] Record the job and artifact, paired device timings for all 47, affected-route geomean, full-card geomean and local mean SOL. The falsifiable prediction is that removing the global handoff reduces the affected-route geomean and raises full-card mean SOL. KEEP only if the paired result supports both improvements beyond measurement noise. Repeat the changed candidate if the comparison is ambiguous against the completed controls. If the hypothesis fails, revert D1.1 and close this design. Apply the global promotion rule separately.

### D2.1 Reuse the cluster handoff for batch 16

- **Action** — Extend the retained mechanism to batches of 2–16 rows, using one eight-CTA cluster per row and all 16 heads in each rank to share the gathered CKV and KPE. Start on the source's existing multi-row short-route envelope of total index count below 9000. Keep its 64-page split and 32-page tiles. Assign whole splits within each row to ranks using device CSR bounds and keep a streaming FP32 rank summary. Round each completed split numerator through the same BF16 representation as the existing multi-row scratch before folding, keeping its stats FP32. Use column-striped final reduction and direct stores as in D1.1. If the same mechanism wins on that envelope, test a separately measured widening to total index counts of 9000 through 2048 times the batch size, using the existing 128-page split. That upper bound limits aggregate work. Each cluster still follows the actual row length. Keep the first extension and its widening independently revertible.
- **Purpose** — For batch 16 the eight ranks per row yield 128 CTAs and assign each cluster its own row immediately. This removes the per-slot search over CSR starts and the global producer-to-merge handoff while keeping cache-tile sharing across heads. Holding only a streaming rank summary gives fixed scratch size even when one row owns nearly all the work.
- **Trigger condition** — M1-gate KEEP. Select the dispatch class with batch and total index count. Each row derives its own length on device. Longer rows in the selected class stream additional splits and may have a longer critical path. Route larger batches and total work outside the validated envelope through the existing split and merge.
- **Cost** — One full-card Forge evaluation for the first extension and one more only if widening is warranted by a supported gain. Sixteen-head summaries require 32 KiB of shared numerator storage per rank, plus stats and any MMA staging. Underfilled clusters on sparse rows, skewed rows, rank-summary traffic and lower residency can outweigh the removed handoff.
- **Depends on** — M1-gate KEEP. Widening requires a KEEP on the first extension and follows the same M2-gate against its retained parent.

### M2-gate

- [ ] Mechanism-verification line [VERIFY: correctness] Verify one cluster per selected row, a bounded scratch footprint, complete split assignment under skew, the per-split BF16 numerator rounding, and uniquely owned output and LSE writes. Test all-empty input, interior empty rows, a single very long row among short rows, adjacent split boundaries and the existing general route.
- [ ] Require a frozen Forge verdict with 47 passed and timed, including wl37 and wl46, for each tested artifact. Measure one-launch behavior, affected batch-16 paired timings and geomean, full-card geomean and local mean SOL. KEEP an edit only with supported improvements in the affected geomean and full-card mean SOL versus its retained parent. Revert any failing edit and continue from the last accepted parent. Apply the global promotion rule separately.

### D3.1 Parallelize the short direct batch-1 route

- **Action** — Apply the same rank-local and peer-reduction path to the existing batch-1 direct tensor-core range above 16 through 128 indices, using four CTA ranks per four-head group. Each active rank computes at most one existing 32-page tile. Preserve the BF16 weight conversion, reduce the locally centered FP32 states, and store directly from the owning ranks. Keep the tiny SIMD route available through its existing dispatch.
- **Purpose** — Replace the one-CTA serial tile loop with up to 16 useful CTAs in a single launch. The measured case in this route has the card's lowest score. Its baseline already uses one launch, so the gain must come from shorter serial gather and dot work. The cluster and duplicate gathers are costs to measure.
- **Trigger condition** — D1.1 retained and M2 settled.
- **Cost** — One isolated full-card Forge evaluation. Per-tile centering can change which weights round at the BF16 boundary compared with the direct online loop. Short rows may offer too little work to amortize barriers, and a repeated page still contributes once for each occurrence.
- **Depends on** — M1-gate KEEP and the last retained result of M2.

### M3-gate

- [ ] Mechanism-verification line [VERIFY: correctness] Verify one launch, all tile positions and feature writes, neutral handling of idle ranks, and output and FP32 log2 LSE under tile-local peak changes. Include sharp and flat softmax cases and lengths on both sides of the tile and dispatch boundaries.
- [ ] Require a frozen Forge verdict with 47 passed and timed, including wl37 and wl46. KEEP only if the short-route timing and full-card mean SOL improve beyond noise against the retained parent. Record the paired timings, affected and full-card geomeans, local mean SOL and artifact. Revert the edit if it fails. Apply the global promotion rule separately.

## 4. Known dead ends

- The 256-page long split has no live full measurement. Its dispatch emphasizes the already stronger batch-64 group. Keep it out of this decision sequence.
- The prior PDL result is 14/14 offline compiles on Triton 3.5 and fbtriton 3.7. Runtime timing, official correctness and a standalone delivery remain unestablished for that opt-in draft.
- The prior live resource-topology-only audit was rolled back after budget with the baseline unchanged. Measure the D1.1 code change in the first native round.
- Earlier official attempts 107429 and 107813 failed in the wl37/wl46 regression pair. The exact current baseline passed both. Keep both in the frozen full-card verdict for every changed artifact.

## 5. Global correctness / performance gate

- [ ] Mechanism-verification line [VERIFY: correctness] Tie the distinct candidate artifact and native B200 SM100 job to the frozen correctness and timing verdict. Require all 47 workloads to pass and time, with BF16 output and FP32 log2 LSE judged on the supplied inputs using the frozen settings.
- [ ] Stage the exact measured candidate only at local mean SOL ≥ 0.971078. Track the public cutoff by its supplied score and official ID. Record the full-card CUPTI device geomean separately and evaluate the theoretical native stop at 0.0008546855 ms in the device window.
- [ ] Record every candidate against its parent and the supplied baseline. Include the provenance of the verdict, per-workload device timings and SOL, affected-regime and full-card geomeans, and the full-card mean SOL. Treat a pending or partial run as an open gate.

## 6. Rules

- Use workload IDs, shapes and trace contents solely for tests and regime summaries. Dispatch uses general metadata classes and ranges. Device scheduling uses live CSR intervals and page indices in the ordinary computation. No workload identity, exact workload shape, cache size signature or trace-derived specialization may select a path.
- Deliver one attributable change per comparison, with a direct rollback to its parent. Keep arithmetic changes limited to the proposed reduction grouping and preserve the frozen evaluator, hardware and clock. Label measured observations with job provenance and derived expectations as estimates.
- Use the current baseline for the first comparison and spend the first native round on D1.1. Keep the existing general routes callable for inputs outside each candidate dispatch envelope.

## Worked Example

| Test case | Baseline timing and SOL from `measured.json` | Predicted schedule from source and proposed decisions |
|---|---|---|
| wl2 | 12.8 µs, 0.8749 | D1.1. 208 indices give seven live 32-page splits and eight launched producer slots in the old route, followed by a merge. Four clusters give 32 CTA ranks in one launch, with seven live ranks per cluster on a row of length 208. |
| wl11 | 13.4 µs, 0.9479 | D1.1. 1008 indices give 32 live splits. Each of eight ranks per group folds four splits. The last split has 16 live positions. |
| wl27 | 16.3 µs, 0.9403 | D2.1. With 457 total indices and 16 rows the old 64-page route launches 23 producer slots and 256 merge CTAs, one per row and head. The proposed launch assigns one cluster to each row. Derive each live split count from its actual offsets, including zero splits for an empty row. |
| wl1 | 14.3 µs, 0.8297 | D3.1. The old direct CTA visits four tiles in series. Four ranks per head group each handle one tile, with 12 live positions in the last tile. |
| wl37 and wl46 | 51.0 and 64.5 µs, 0.9596 and 0.9798 | Both regression fixtures passed on the measured baseline. Require complete correctness and timing for both on every delivery. |

For a skewed synthetic CSR example, put zero-length rows around one nonempty row longer than eight splits. The nonempty row's ranks must fold every split, including its masked tail, and yield one final result per head. Empty clusters must complete the handoff with zero output and negative-infinite LSE. Use repeated and permuted page IDs as test inputs to verify occurrence semantics.

## Campaign target update

- [MEASURED, public B200 v1.1 leaderboard, 2026-12-06] The tenth ranked entry is submission 61345 at 0.971078 SOL. Compare every live candidate against the strongest measured seed using the frozen 47-workload protocol and locked B200 clocks. Treat a change within measured variation as an inconclusive difference and retain the seed. An advancing candidate must show a repeatable local improvement, pass and time all 47, and meet the live cutoff.
