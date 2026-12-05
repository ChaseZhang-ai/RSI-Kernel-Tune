First replay unchanged #107418 against `torch.mm` DPS on B200. Compare seed versus `2x1-grid148` for depth and slots jointly. At fixed grid, compare uncapped versus `maxnreg128` for the static cap. At fixed cap status, compare grid148 versus grid296 where worker counts differ.

Before profiling, run watchdog-bounded, synchronized correctness smoke, including M=24,32,72. Verify native binary resources and measure CTA residency on shapes with enough workers. Then collect matched CUPTI timings and counters. Require all 43 cases correct and timed before comparing SOL against #67783 (0.624955).

Stock Triton 3.6.0 SM100 compilation shows lower shared memory and TMEM for 2x1. The cap raises the resource ceiling from one to two CTAs per SM with zero reported stack or local bytes. Actual residency and speedup require verification on the official runtime.
