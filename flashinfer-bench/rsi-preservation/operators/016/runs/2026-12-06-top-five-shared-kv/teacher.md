**Observed on B200.** Exact D0.1, job 1796484818, scored 0.9118 with 15/15 timed. The fifth-place cutoff is 0.948583. SOL averages 15 equally weighted scores normalized by each workload’s frozen baseline-to-SOL gap.

| D0.1 route | Workloads | µs | SOL |
|---|---|---:|---:|
| One-key | 1/7/11 | 2.7 | .9243–.9245 |
| Tiny | 0/6/10 | 3.0 | .9284–.9310 |
| Single-sequence HMMA | 2/8/9/12/13 | 4.4 | .8998–.9033 |
| Packed | 3/14 | 10.1/31.2 | .9588/.9807 |
| Large packed | 4/5 | 953.6/671.9 | .8308/.8357 |

**1. Share KV loads across query heads.** For single sequences with `total_q ≤ 64` and `8 < total_kv ≤ 64`, keep power-of-two KV buckets. Map each CTA to two query tokens × eight heads sharing one KV head. Predict less duplicated KV staging and fewer padded MMA rows. Verify HMMA and shared KV tiles offline. Reject unless all five targeted medians fall and full-card ΔSOL reaches +0.012.

**2. Port the large descriptor route to stock Gluon 3.5.** For the existing `total_q ≥ 4096` bucket, use `TensorMemoryLayout(block, unpacked)` with packed BF16 probabilities, `get_tmem_32x32b_reg_layout`, and the six-argument `warp_specialize`. Preserve descriptor eligibility guards and packed fallback. Predict TMA producer overlap lowers both large medians. Verify TMA and TMEM-fed PV offline. Reject unless both medians fall and full-card ΔSOL reaches +0.015.

**Both gates.** Test separate D0.1 derivatives. Honor existing holds and serialize behind the active staging trial. Compile first, then use one full-card job per viable candidate. Require unchanged reference/evaluator, full correctness including strided and empty/masked ragged cases, exact offsets, DPS, BF16 output and FP32 base-2 LSE. Record commit/hash, compiler, dispatch, job, all 15 CUPTI spans at verified 1500/3996, and measured ΔSOL. Confirm combined gains before claiming the +0.036783 gap closed locally.
