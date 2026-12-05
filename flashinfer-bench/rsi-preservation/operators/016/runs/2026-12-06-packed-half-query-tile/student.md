**NO-GO. Retain the exact seed.** The 8-query candidate compiled on stock Triton 3.5.0 and 3.6.0, but added spill stores and loads in three legal independent-stride specializations. Triton 3.5 row 5 rose from **268/704 to 460/1,260 bytes** of spill stores/loads. Both Triton 3.6 rows rose from **244/680 to 572/1,364 bytes**. [Compiler evidence](evidence.md)

Both canonical Triton 3.5 builds eliminated spills and retained async K/V staging and TCGEN05 for both dots. Every affected packed pair kept a resource ceiling of **two CTAs per SM**, with **256 TMEM columns per CTA**.

CPU checks passed for ownership, causal masking, partial tiles, repeated offsets, and destination padding. The scalar model also found a potential nonfinite parity difference when a masked NaN or infinite V falls in a block the smaller tile skips. [CPU checks](discrete.json)

GPU evaluation was not run. The [one-line patch](candidate.patch) and [reproduction steps](README.md) are archived in the requested directory.
