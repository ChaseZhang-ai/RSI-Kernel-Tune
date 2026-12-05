# B200 warmstart evidence for the next optimization decision

Use this coordinator analysis alongside the native teacher's milestone. It uses the full development B200 result of job `1796489496`, the public per-workload scoring coefficients, and the repository's 8 TB/s B200 HBM profile. The public v1.1 leader's reported aggregate latency remains 3.516 µs. [NVIDIA public leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/224/B200)

## Where the local latency costs the most

For each workload, insert the local CUPTI latency into the board score formula and calculate `1 − S`, using the public `T_b` and `T_SOL` for the same workload. This is a prioritization calculation on local data. The six rows below account for about 37% of that estimated penalty.

| Workload | B200 µs | Query tokens | KV page indices | Output payload (MB) | Modeled penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| `wl16` | 24.3 | 16,384 | 3 | 136.3 | 0.0841 |
| `wl25` | 17.0 | 10,447 | 1 | 86.9 | 0.0644 |
| `wl2` | 21.1 | 13,515 | 28 | 112.4 | 0.0336 |
| `wl31` | 17.2 | 10,393 | 17 | 86.5 | 0.0316 |
| `wl28` | 7.1 | 2,473 | 2 | 20.6 | 0.0303 |
| `wl7` | 15.6 | 8,981 | 16 | 74.7 | 0.0262 |

Output payload is `total_q × 32 × (128 × 2 + 4)` bytes for BF16 output and FP32 LSE. `wl16` and `wl25` achieved about 5.6 and 5.1 TB/s of output payload per observed kernel time, respectively. This ratio does not measure actual HBM traffic or prove that writeback completes inside the timing window. Use NCU DRAM store counters for that distinction. Both shapes have very small active suffixes. The already-shipped TMA path and the archive's negative result for a blanket wider zero tile make them candidates for a measured empty-row geometry and store-width comparison selected by input properties.

`wl1` completed on the development B200 at 5.7 µs and passed both outputs in all ten correctness rounds. Its closest official warmstart evaluation `106734` reported a runtime error on this workload. The `107942` direct-query variant exercised a different isolated-query path but missed three workloads that did not use that path. Once the exact warmstart is recorded as the development reference, a scoped isolated-row path comparison can check launch count and latency alongside the large-prefix work. Keep `wl37` as a separate split-KV experiment, since its 25.7 µs local time produces a smaller modeled penalty than the listed rows.

The full result and the exact warmstart source are archived with this run. Require separate decisions and a full 38-workload pass for each proposed source. [Development evaluation](warmstart-b200.json)
