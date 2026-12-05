# Operator 012 B200 evidence

NVIDIA kernel ID 221, B200 evaluation stack v1.1. The public leaderboard on 2026-12-05 listed first-place submission 100735 at 0.959886 SOL, all 48 workloads timed, and 9.390 µs aggregate latency. The archived campaign feedback used an older leader value of 0.995578. [NVIDIA public leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/api/leaderboard/kernel/221/B200?evaluation_stack_version=v1.1)

| Archived trial | Reported SOL | Timed | Relevant failure pattern |
| --- | ---: | ---: | --- |
| 107771, highest archived individual ID | 0.747190 | 40/48 | Runtime errors across all three batch sizes, including the two-token row `wl7` |
| 107741, latest archived status check | 0.716735 | 38/48 | Runtime errors across all three batch sizes after changing the split producer |
| 107535, second-best partial result | 0.839836 | 45/48 | Runtime errors at `wl3`, `wl31`, and `wl42` |
| 106717, seed and best partial result | 0.841698 | 45/48 | Runtime errors at `wl10`, `wl13`, and `wl19` |

Seed 106717 is the preserved `current/kernel.py` with SHA-256 `ee0dda1218fa6a81dac5e82fad0ef4339efc207ba389540edb9290b175662aa7`. The collection manifests for 107101, 107677, and 107909 all carried this exact partial seed for operator 012. The archive contains no verified full B200 score for the campaign.

| Seed failure | Workload UUID | Batch | Row length range | Seed launch configuration |
| --- | --- | ---: | ---: | --- |
| `wl10` | `092f2c35-bc7c-4500-8d8b-bbab6db5faa4` | 1 | 72 | 128-token grouped direct |
| `wl13` | `cd278c2b-6d8f-4d0b-8be4-fdd9f6616a64` | 1 | 87 | 128-token grouped direct |
| `wl19` | `eaae4f8a-f881-4562-9f3b-07c4535ac6b1` | 64 | 104–3,250 | 128-token split producer with overflow enabled, followed by merge |

`wl9` and `wl16` are same-configuration controls from 106717. Replaying the exact seed on the shared B200 should distinguish first-call compilation, execution, output checking, and CUPTI failures before a repair is judged. The incomplete trials have different failing UUIDs, and the recorded errors for 106717 do not identify the failing stage. Earlier reports documented missing CUPTI timings and separate Gluon compilation failures on different source bytes. Those observations do not resolve the seed failures.
