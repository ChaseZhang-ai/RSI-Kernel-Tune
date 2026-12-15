# Blind-Tune Log — `018_mla_paged_decode_h16_ckv512_kpe64_ps1` (`kernel_id=227`, B200)

## Rank #1 Target
- **Submission**: `#102901` (`mlp_enjoyer`)
- **SOL Score**: `0.978089` | **Geomean Latency**: `9.543 µs` | **fast_1**: `47/47` | **avg_speedup**: `41.5763x`

---

## Gen 4 (`gen4_v1`, Submission `#123540`) — New Best Verified Full Score: `0.951404` (+0.009057 over `0.942347`)

- **Status**: `COMPLETED`, `is_correct=true`, `is_disqualified=false`, `fast_1=47/47`, `avg_speedup=20.277x`
- **Overall**: `sol_score = 0.951404`, `latency_ms = 0.019566` (`19.566 µs`)
- **Architecture**:
  - Unified Split-KV `BN=32` `mma.sync` (`2 CTAs/SM`, `ch >= 32`, zero `CL=8` cluster starvation)
  - Dedicated zero-SMEM `k_b1_direct` path for tiny `B=1` workloads
  - PDL `k_merge256` reduction (11,817 B, 0 register spills, WAF-clean)
- **Per-Batch Breakdown (47/47 workloads)**:
  - `B=1` (15 workloads): avg `12.75 µs` (min `9.34 µs`, max `19.15 µs`), avg SOL `0.9312`
  - `B=16` (16 workloads): avg `17.92 µs` (min `10.10 µs`, max `28.30 µs`), avg SOL `0.9484`
  - `B=64` (16 workloads): avg `34.62 µs` (min `23.89 µs`, max `47.44 µs`), avg SOL `0.9734`
- **Key Takeaway**:
  - Beats prior best full submission (`#107617`, `0.942347` Triton baseline) cleanly across all 47/47 workloads with 0 CUPTI flakes.
  - Remaining gap to Rank #1 (`9.543 µs` / `0.978089`) is ~2.05× latency:
    1. Per-thread 16 B `cp.async.cg` + pointer-chase stalls limit HBM3e throughput vs 1D `cp.async.bulk` (`UBLKCP.S.G`, 4.89 TB/s saturated at `S=4..6`).
    2. 2-kernel PDL `k_merge256` launch still pays ~5.5 µs inter-kernel overhead on `B=1` and `B=16`.
  - Next generation (`gen5_v1`, `gen5_v2`) transitions to single-kernel 1D `cp.async.bulk` (`PITCH=1168 B`) + persistent work-stealing + Last-CTA coherent L2 reduction.
