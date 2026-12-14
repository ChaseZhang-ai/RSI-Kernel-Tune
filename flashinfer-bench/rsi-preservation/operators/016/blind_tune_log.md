# 016_gqa_ragged_prefill_causal_h32_kv4_d128 Blind Tune Log (NVIDIA B200, v1.1)

Target: Rank #1 (`submission_id=102969`, `sol_score=0.950865`, `latency_ms=0.005264`, `15/15` fast_1).
Prior B200 seed best: `107416` (`sol_score=0.857106`, `14/15`), `106085` (`sol_score=0.790852`, `13/15`).

## Gen 2 Results (WAF-safe <= 15,300 B)

| Variant | Sub ID | Bytes | Status | Correct | Fast_1 | SOL Score | Geomean (ms) | Notes |
|---|---:|---:|---|---|---:|---:|---:|---|
| `gen2_v1` | 123378 | 12,805 | COMPLETED | false | 11/15 | 0.679499 | 0.010819 | Split-mask zero-spill Gluon (`BN=128`) cut `wl4/wl5` by -16.9%/-16.3%, but 4 tiny/short workloads hit CUPTI `not in []` on `_k1`/`_ks`. |
| **`gen2_v3`** | **123388** | **13,880** | **COMPLETED** | **true** | **15/15** | **0.902859** | **0.009825** | **NEW BEST (+0.045753 SOL over seed 107416, first 15/15 B200 pass!)** Persistent 148-SM Gluon `BN=64, STAGES=4` + GQA-packed `_one_key_gqa`/`_short_gqa`. |

### Per-Workload B200 Latency Comparison (ms)

| Regime | Workloads | Prior `106085` | `gen2_v1` (123378) | `gen2_v3` (123388) | `gen2_v3` SOL | Target for `S=0.95` |
|---|---|---:|---:|---:|---:|---:|
| `q=1` (x3) | `wl1,7,11` | 0.00291–0.00298 | 0.002752–0.002783 (1 err) | **0.002688–0.002768** | 0.9224–0.9245 | <= 0.00173 |
| `q=6` (x3) | `wl0,6,10` | 0.00315–0.00318 | **0.003008–0.003040** | 0.003088–0.003121 | 0.9266–0.9296 | <= 0.00207 |
| `q=34` (x5) | `wl2,8,9,12,13` | 0.00443–0.00446 | **0.004384–0.004449** (3 err) | 0.007088–0.007136 | 0.8468–0.8510 | <= 0.00213 |
| `q=172` (x1) | `wl3` | ~0.0100 | **0.009437** | 0.010128 | 0.9588 | <= 0.01231 |
| `q=969` (x1) | `wl14` | 0.02438 | **0.023940** | 0.025520 | 0.9844 | <= 0.07943 |
| `q=12251` (x1) | `wl5` | 0.50948 | **0.426638** | 0.442927 | 0.8982 | <= 0.27600 |
| `q=16294` (x1) | `wl4` | 0.71501 | **0.594275** | 0.610134 | 0.8993 | <= 0.38810 |

### Key Hardware & Engineering Learnings (B200)
1. **WAF Upload Gate**: Keeping `submission.py <= 15,300` bytes and avoiding `#include <`, `os.environ`, `--use_fast_math` completely eliminates HTTP 403 upload failures.
2. **Split-Mask + Zero-Spill Gluon**: Directly reduces `wl4` (`0.715 -> 0.594 ms`, -16.9%) and `wl5` (`0.509 -> 0.427 ms`, -16.3%).
3. **`BN=128` beats `BN=64` on B200 Long**: Non-persistent `BN=128, STAGES=2` (`0.594 / 0.427 ms`) outperforms persistent `BN=64, STAGES=4` (`0.610 / 0.443 ms`) by ~3%, because `BN=128` halves the number of softmax/mbarrier/rescale iterations (critical on B200's 5.0 TeraExp/s SFU).
4. **Short `q=34` Bottleneck**: `_short_gqa` (`MT=2, BN=32`) regressed to `0.0071 ms` vs `0.0044 ms` (`_ks`) and `0.0021 ms` target; fixing `q=34` alone is worth +0.025 to +0.040 SOL.
5. **Tiny/Short Triton Floor**: Triton hits ~2.7 us floor on `q=1` and ~3.1 us on `q=6`; Inline CUDA C++ (`load_inline`) is the primary lever to break below 1.7 us / 2.0 us / 2.1 us.
