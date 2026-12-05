# Focused B200 control

Forge job 1796479897 ran the archived PyTorch DPS control on the Nebius B200 and passed the frozen correctness checks across all four selected workloads. The locked clocks were 1500/3996 MHz and the timing basis was `cupti_kernel_span` with cold L2. The exact seed under stock Triton 3.5 instead failed compilation at M=80 before reaching smaller workloads.

| M | CUPTI latency (µs) |
| ---: | ---: |
| 80 | 13.1 |
| 72 | 13.0 |
| 32 | 13.5 |
| 24 | 12.5 |

This development reading covers the selected workloads. The full-card verdict and the separate native student portability decision are pending. The supervisor put the campaign on hold while those existing jobs drain. The native process is checkpointed while awaiting its D0.1 seed replay job `1796480285`.
