# M0 seed certificate

## D0.1 seed adoption

The checked-in `kernel.py` and `prior/submission.py` both have SHA-256
`2686d9d2a4cf13114fd6f47d63c36952398dbeed2ecde12d55e12f742fdfbd00`, matching
official B200 submission 106242. That submission timed all 14 workloads at
SOL 0.715703 with a 0.00765143 ms device-time geometric mean. This delivery
uses the checked-in seed byte for byte.

[MEASURED, job 1795804944, `notes/m0_seed_smoke.py`] The locked runner invoked
`run(hidden_states, weight, output)` with the card's real inputs and preallocated
outputs and completed all 14 workloads:

```
SMOKE synchronized 14/14 workloads wl0 wl1 wl2 wl3 wl4 wl5 wl6 wl7 wl8 wl9 wl10 wl11 wl12 wl13
PROBE PASS max_diff=n/a
```

Device activity confirmed `one_row` for `wl7` (batch 16) and `_rmsnorm` for
`wl8` (batch 10827). The smoke covered lowering and launch completion.
The D0.1 card evaluation subsequently passed correctness on all 14 workloads.

| Kernel | Threads per CTA | Registers per thread | Shared bytes per CTA | Spill or local storage metadata |
|---|---:|---:|---:|---|
| `one_row` | 256 | 40 | 32 | 0 local bytes per thread |
| `split_row` | 256 | 40 | 32 | 0 local bytes per thread |
| `_rmsnorm` | 128 | 52 | 16 | 0 spills |

[ESTIMATE, from the reported resources] The B200 register-file bounds are
6 resident CTAs for each native kernel and 9 for `_rmsnorm`, using
256-register allocation granularity per warp. Each route uses one fused
launch with FP32 arithmetic and BF16 output. The grid is batch-sized, with
eight CTAs for the single-row split, and uses no global scratch or TMEM.

## D0.2 reduction topology

[MEASURED, job 1795804944 and locked GB300 seed capture, 2026-11-27 18:51 UTC]
The synchronized `wl7`, `wl1`, and `wl8` launches cover `one_row`, `split_row`,
and `_rmsnorm` respectively. The same `_rmsnorm` binary served every Triton
workload on the card. The instruction order and live sets below come from
the launched seed binaries. B200 reference parity remains unverified.

| Route | CTA-owned exchange | Producer and consumer order |
|---|---|---|
| `one_row` | 32 B for eight FP32 warp partials | Warp shuffles feed a predicated scalar 32-bit `STS` from one lane per warp. One CTA barrier orders publication before two `LDS.128` reads per thread. All threads merge the eight partials before inverse RMS. Weight loads issue before the lane reduction, and unpacking overlaps the post-barrier merge. |
| `split_row` | 32 B for eight FP32 warp partials in each of eight CTAs | The same scalar stores and barrier publish the partials from each CTA's full-row reduction. After the barrier, only the output-owning warp takes the two `LDS.128` reads, merges the partials, and uses inverse RMS to write its 512-element partition. The owner issues its weight loads before the lane reduction. |
| `_rmsnorm` | 16 B for four FP32 warp partials, with slot zero reused for the row total | Warp shuffles feed predicated scalar 32-bit `STS` publication. The first CTA barrier orders those stores before predicated scalar `LDS` reads and the merge shuffle. Predicated scalar `STS` publishes the total in slot zero. The second barrier orders that store before the scalar `LDS` broadcast. The first weight load issues after the second barrier and before the total read and inverse RMS. Later weight loads interleave with output arithmetic. |

[MEASURED, `nvdisasm -lrm narrow` on the same GB300 seed binaries] Each native
output owner carries 16 widened FP32 activation words and eight packed BF16
weight words across the CTA barrier. The Triton route carries 32 widened
FP32 activation words across both barriers. Each cell below shows the peak
total and the cap after excluding identified FP32 reduction values, in
32-bit live GPR words per thread. The inverse RMS counts toward the cap.
Each route stores the packed BF16 result after the FP32 output fragment's
last use at packing.

| Segment | `one_row` peak / cap | `split_row` peak / cap | `_rmsnorm` peak / cap |
|---|---:|---:|---:|
| Input load and lane accumulation | 33 / ≤31 | 34 / ≤31 | 43 / ≤42 |
| Warp reduction and partial publication | 30 / ≤28 | 31 / ≤29 | 45 / ≤43 |
| CTA barrier through partial merge | 34 / ≤30 | 34 / ≤30 | 42 / ≤42 |
| Broadcast barrier through inverse RMS | — | — | 47 / ≤47 |
| Weighted output and BF16 pack | 30 / ≤30 | 30 / ≤30 | 49 / ≤49 |

[MEASURED, job 1795804944] Both native kernels had zero local bytes per thread,
and `_rmsnorm` reported zero spills. [ESTIMATE, using the measured register
allocation and B200 limits] The residency bounds above put 192 B of logical
exchange storage per SM on either native route and 144 B on the Triton route.

[MEASURED, D0.1 card evaluation, iteration 0] The adopted seed passed
correctness and had valid `cupti_kernel_span` timings for all 14 workloads.
The locked GB300 device-time geometric mean was 0.0069 ms, with 0.0029 ms
for `wl7` and 0.0311 ms for `wl8`. [ESTIMATE, from the rounded GB300 result]
Dividing the official B200 `T_b` geometric mean of 0.014883222483670928 ms
by the GB300 geometric mean gives 2.16×.
