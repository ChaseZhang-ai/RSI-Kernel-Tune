**No-go.** The largest packed bucket compiled to one continuous two-stage K/V pipeline, but both large Triton 3.5.0 card signatures failed the no-additional-spills gate. I restored `kernel.py` to the exact seed and verified that it matches the preserved `baseline.py` byte for byte. The tested change is saved as a one-line patch. [Evidence](evidence.md) · [Patch](candidate.patch)

| Triton 3.5.0 card workload | ptxas spill stores/loads, bytes | SASS local loads/stores, static sites | Stack, bytes |
|---|---:|---:|---:|
| 4 · 16,294 tokens · batch 33 | 168/236 → 644/656 | 59/42 → 164/161 | 136 → 624 |
| 5 · 12,251 tokens · batch 27 | 168/232 → 644/656 | 58/42 → 164/161 | 136 → 624 |

Both aligned-K/V packed lowerings went from two fill/drain sequences to one. Static `LDGSTS` sites fell from **112 to 56** and `UTCHMMA` sites from **64 to 32**. Both dots retain TCGEN05, with K/V supplied from shared memory and BF16 probabilities supplied from TMEM after register softmax. Aligned packed resource use stayed at **255 registers/thread, 98,336 dynamic shared bytes and 256 TMEM columns**, with the same estimated two CTAs per SM. Triton 3.6.0’s aligned card cases stayed on byte-identical descriptor cubins. Its aligned-K/V packed fallbacks also added spills. The independent-stride fallback used ordinary loads through registers to shared memory in both compilers. [Triton 3.5.0 ledger](sm100-triton35.json) · [Triton 3.6.0 ledger](sm100-triton36.json)

CPU checks matched ordered visitation for **15,957** and **10,972** key blocks per KV group and passed the ragged bounds, stride, padding and nonfinite model checks. The compile ledgers came from one pass. The CPU checks ran separately because the initial wrapper reached its CPU command before the test script was saved. Device correctness, timer consistency and SOL remain unmeasured. [CPU evidence](discrete.json) · [Replay steps](README.md)
