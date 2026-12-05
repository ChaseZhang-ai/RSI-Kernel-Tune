# rsi-fb-018 milestone

## 0. Problem statement and target

```text
target_ms: 0.0008546855
target_window: device
```

- Establish the unchanged native SOL-ExecBench warm start for operator 018 (SOL 227) on the verified Nebius B200 SM100 with stack v1.1. Forge owns GPU delivery, the frozen evaluator, timing and baseline production.
- The fixed historical device stop above applies to the full-card geomean under the frozen single-call, cold-L2 CUPTI device window. The fresh matched baseline for the unchanged warm start is **pending** and will be recorded separately at M0-gate with its job ID, per-workload timings and geomean. No new operator result has returned.
- [MEASURED, historical official result in `evidence.md`] The warm-start bytes are submission 107617, with 47/47 passing, 0.942347 SOL and a 23.587 µs geomean. The current public first is 102901, with 47/47 passing, 0.978089 SOL and a 9.543 µs geomean. The older 0.997249 result from 108275 is disqualified. Public SOL is a separate aggregate from the absolute device stop. Archived GB300 timings are outside the live comparison.

## 1. Problem contract (Math Spec)

- Each query row gathers the page IDs in its half-open CSR interval. For each head and selected page occurrence, the logit is `sm_scale * (dot(q_nope, ckv) + dot(q_pe, kpe))`. The output is the softmax-weighted sum of the selected CKV vectors. LSE is the base-two logarithm of the sum of the exponentials of the scaled logits.
- The native destination-passing interface consumes BF16 query and cache tensors, INT32 CSR offsets and indices, and arbitrary `sm_scale`. It writes the supplied BF16 output and FP32 LSE buffers. Empty rows write zero output and negative-infinite LSE. Repeated and out-of-order page IDs retain their supplied semantics, and valid changes to any input must be reflected when they affect the result.

## 2. Decision DAG + phase order

| Phase | Goal | Decision | Closing gate |
|---|---|---|---|
| M0 | Have the student deliver the unchanged warm start and obtain a fresh full-card baseline from Forge | D0.1 | M0-gate |
| M1 | Evaluate one long-route split-size change against that baseline | D1.1 | M1-gate |

```text
D0.1 -> M0-gate (PASS) -> D1.1 -> M1-gate
```

## 3. Decision details

### D0.1 Establish the unchanged warm start

- **Action** — Bring the student in first to deliver the supplied `kernel.py` byte-for-byte as the native warm start. Record the source digest and ask Forge to evaluate that delivery across all 47 workloads on the verified Nebius B200 SM100.
- **Purpose** — Establish coverage and a fresh device-latency control for the exact artifact that will be compared in M1.
- **Trigger condition** — Start of the live run, before any candidate edit or candidate delivery.
- **Cost** — One full Forge baseline evaluation. A failed or incomplete run leaves the baseline pending while the student and Forge diagnose the unchanged delivery.
- **Depends on** — None.

Mechanism-verification line [VERIFY: correctness] Match the student delivery digest to the supplied bytes and tie it to Forge's baseline job. Full-card verdict Require the complete job verdict, per-workload device timings and their full-card geomean.

### M0-gate

- [ ] Mechanism-verification line [VERIFY: correctness] Forge confirms the unchanged artifact and native Nebius B200 SM100 run, and records the stack and evaluator configuration used for the comparison.
- [ ] [VERIFY: correctness] The frozen judge passes all 47 workloads on both destinations with the full correctness trial count. Include the historical failure cases in Worked Example in the coverage review.
- [ ] Device timing Forge returns a valid device timing for every workload and a fresh full-card geomean under the specified timing protocol. Record the baseline job and observed values as `[MEASURED]`. A missing result, runtime failure or partial timing leaves the gate open.

### D1.1 Increase the existing long-route split size

- **Action** — Change only the pages-per-split value in `_SPLIT_CONFIG["long"]` from 128 to 256. Keep the dispatch predicates, KV tile, warp and stage settings, scratch dtypes and merge configuration fixed. The existing chunk parameter must continue to govern both kernels and workspace allocation.
- **Purpose** — Reduce producer CTA count, repeated query loads, split scratch traffic and merge work on the existing long route. The hypothesis is that these savings outweigh reduced producer parallelism and longer per-CTA loops on B200.
- **Trigger condition** — M0-gate has passed and the fresh baseline is above the absolute stop. The candidate uses 256 pages only where the existing metadata dispatch selects the long route.
- **Cost** — One full Forge candidate evaluation. [ESTIMATE, source arithmetic] For total index count `T`, batch size `B` and chunk `C`, the grid and scratch capacity are `B + floor(T/C)`. For a row of length `L`, the merge reads `ceil(L/C)` live splits. Increasing `C` can reduce both counts, while a full producer split processes twice as many KV tiles. The net device effect is pending.
- **Depends on** — M0-gate PASS and its fresh measured baseline.

Mechanism-verification line [VERIFY: correctness] Review the one-field diff and verify the chunk, producer grid, scratch capacity and live merge split counts on the long-route cases in Worked Example. For a nonempty row starting at CSR offset `s`, the first slot is `floor(s/C) + row` and the last live slot is `first + ceil(L/C) - 1`. The last live slot is at most `floor((s+L-1)/C) + row`, which stays within capacity and strictly before the next row's slot base. Empty rows have zero live splits. Producer and merge must agree on this layout.

### M1-gate

- [ ] Mechanism-verification line [VERIFY: correctness] Confirm the single-field change and shared chunk arithmetic. In the regression cases, confirm the predicted producer grid and scratch capacity and check that each live merge read corresponds to its row's producer write inside the allocation.
- [ ] [VERIFY: correctness] Forge passes and times all 47 workloads with the frozen judge and protocol, including the historical runtime-error cases. Any correctness, launch or timing failure rejects the candidate.
- [ ] Device timing Pair candidate and M0 latencies workload by workload under the same device window. Record both job IDs, the paired ratios, the long-route and full-card geomeans and their changes. If the gain is ambiguous at the observed timing variability, have Forge repeat both arms under the same protocol before deciding. Retain the candidate only for a supported full-card device-geomean improvement with full coverage. Otherwise retain the M0 control and record the outcome. Check the fixed absolute stop separately.

## 4. Known dead ends

- No live candidate has been evaluated. The historical official trials 107813 and 107429 each ended with one `RUNTIME_ERROR` and incomplete coverage. Their causes are unresolved in the supplied evidence. Treat the cases below as test priorities.

## 5. Global correctness / performance gate

- Use Forge's frozen SOL-ExecBench evaluator, inputs, destination buffers and timing protocol throughout. The board checks each destination over 10 correctness trials per workload, requiring at least 99% of each output within `0.01 + 0.01 * abs(reference)`, with matching negative-infinite LSE accepted. Require full correctness and timed coverage for baseline and candidate.
- Stop on a qualifying full-card device geomean at or below 0.0008546855 ms, including if the unchanged baseline already meets it. Otherwise use the paired B200 result to settle M1. Keep the historical 107617 measurements, the fresh Forge baseline, the candidate measurement and the public SOL standings separately identified.

## 6. Rules

- Deliver one artifact per gate. Record the artifact identity, Forge job and verdict. Mark observations `[MEASURED]` with provenance and predictions `[ESTIMATE]` with their derivation. Leave pending checks open until evidence returns.
- Dispatch and scheduling must work for all valid inputs. Source paths, benchmark UUIDs and input blobs must never drive heuristics. Use workload labels only to locate test cases and pair recorded results. Preserve normal CSR and page-index reads for the operator computation.
- Keep the A/B isolated. Hold the evaluator, hardware, protocol and all other scheduling and arithmetic choices fixed.

## Worked Example

- [MEASURED, supplied evidence] The 47 workloads are distributed 15/16/16 across batch sizes 1/16/64 and span 8 to 75,145 total indices. The two archived runtime-error cases below are coverage priorities for both arms. [ESTIMATE, source and supplied shapes] Both take the existing multi-row long route, whose producer uses a 32-page tile, four warps and three stages. Capacity includes unused slots.

| Test case | Historical runtime error | Batch | Total indices | Producer slots at 128 pages | Producer slots at 256 pages |
|---|---|---:|---:|---:|---:|
| wl46 | 107813 | 64 | 68,745 | 601 | 332 |
| wl37 | 107429 | 64 | 48,045 | 439 | 251 |

- Use the actual CSR row intervals in Forge's diagnostic check to derive live split counts and verify the slot handoff. The totals in the table establish allocation and grid size. Row boundaries determine which slots are live.
