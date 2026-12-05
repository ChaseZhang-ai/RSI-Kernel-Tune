## Operator 019 B200 evidence for both RSI roles

Use the Nebius B200 (SM100) for native RSI checks. The official SOL-ExecBench B200 v1.1 evaluation ranks candidates. The local warmstart is byte-identical to official submission 107558 (SHA-256 `c18c0fe162bb24f1da478c2b351a623b9fe3983f6514824e119b34804eeed0c0`, archived RSI commit `667560c4ce311035b8c4fe424d5be36fc0546b83`). It passed all 38, scoring 0.970082 SOL with board latency 48.527 µs. The public leader checked on 2026-12-05 is submission 103897, `mlp_enjoyer`, at 0.992937 SOL and 15.986 µs. The gap is 0.022855 SOL. Use B200 timings and the frozen card's per-workload SOL weights to choose what to optimize. The public result API returned aggregate timings for both submissions.

The highest reported score among the preserved incomplete evaluations belongs to 106592 (0.891403 SOL, 36/38 timed). The evaluator recorded missing timing activity twice. Its retry, 106603, also timed 36/38 (0.886778 reported SOL). Require valid CUPTI samples as well as correct outputs for any replacement. The later trial 107436 timed 34/38 (0.868409 reported SOL). Its four runtime failures provide explicit coverage checks for a new implementation. They span three short cases and one medium case, each with one request. The coverage of 107558 makes it the warmstart.

| Card index | Workload UUID | Query tokens | KV indices |
| --- | --- | ---: | ---: |
| wl0 | `55b51e96-eecc-4dc9-814a-0f1301b2951e` | 33 | 34 |
| wl17 | `cb60b649-f5da-49a7-b21e-0b9022bf9ff1` | 15 | 18 |
| wl21 | `4eeb9b51-ce9b-40a3-9f8f-2604fed79629` | 199 | 203 |
| wl23 | `9722a8a5-542e-4b96-b962-7ae93eb259ac` | 96 | 98 |

The seed's offline fbtriton replay compiled all 26 SM100 specializations. Its two-stage 64×64 prefill requests 221,736 bytes of shared memory per CTA, limiting that path to one shared-memory-resident CTA per SM. Long-paged gathers, split-KV grid order and short one-tile dispatch are mechanisms to consider. Based on the board's normalization, a 5 µs increment at the SOL bound costs about 0.000300 aggregate SOL on `wl1` and about 0.000001 on `wl25`. These are sensitivity calculations. Rank proposed changes with paired B200 timings and preserve each call's live request metadata.

The teacher should cite the result and coverage that motivate each decision. The student should preserve the DPS signature, use general input properties and device indptr/page values, and gate each distinct implementation on all 38 workloads. The coordinator will handle official evaluation and promotion. [Official B200 v1.1 board](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/228/B200)
