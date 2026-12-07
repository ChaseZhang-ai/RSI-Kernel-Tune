# FlashInfer 算子 017 研究 checkpoint

2026-12-08 归档 · `017_gqa_ragged_prefill_causal_h32_kv8_d128` · SOL kernel 226 · B200 / SM100 · 目标为 B200 v1.1 前十。当前交接点为原生 Forge 运行 `rsi-fb-017_261205-220513-9655` 的迭代 4。此轮只归档，评测数据来自此前的实验。详见[运行记录](runs/rsi-fb-017_261205-220513-9655/README.md)。

## 实测与决策

| 来源 | 结果 | 决策 |
| --- | --- | --- |
| 原始 seed，本地锁频冷缓存 CUPTI 任务 `1796499188` | 21/21 正确并计时，几何均值 **9.6 µs**，本地 SOL **0.8972**。同源历史官方记录 #107655 为 **0.852834**，20/21 计时。 | 保留 seed。见[确切源码](current/kernel.py)、[本地逐项结果](runs/rsi-fb-017_261205-220513-9655/repaired-judge-seed-1796499188.json)和[官方归档](submissions/f973ea978cc8228785aff56aab95a97b29151d66462a854ecec7907b623d688d/result.json)。 |
| D0.5 描述符生产者，任务 `1796497840` | 21/21 正确并计时，**9.7 µs / 0.8970 本地 SOL**，与同卡 seed 对照持平。 | 保留为结构性步骤，性能基线仍为 seed。见[源码与实测](runs/rsi-fb-017_261205-220513-9655/trials/682edb26d1bebc7b3cf6d995315c286be7136cfc74b96c6681effa8de93f02fc/)。 |
| D0.6，任务 `1796498721` | 前四项通过，首个长 workload `wl4` 在 fallback 输出写入处编译失败。 | 已回退。见[源码、决策与报告](runs/rsi-fb-017_261205-220513-9655/trials/04e20ae49fb8b3bf9b60c01679d5891dda0bae4e9ffcdfd3c9a0552d857d3e5b/)。 |
| D0.6+D0.7，任务 `1796499577` | 前四项通过，`wl4` 主输出仅 **13.1091%** 落在误差容限内，门槛为 **99%**。无全组计时。 | 已回退。见[源码、决策与报告](runs/rsi-fb-017_261205-220513-9655/trials/aa4ffc5b64e4a3ad65f132e3b2dd78251b2c539defccc71584da64f210420fb4/)。 |

[描述符探针](runs/rsi-fb-017_261205-220513-9655/descriptor-supply-probe/)和[矩阵交接探针](runs/rsi-fb-017_261205-220513-9655/matrix-handoff-probe/)各自在合成输入上测得零差异。[完整长路 smoke](runs/rsi-fb-017_261205-220513-9655/long-route-smoke/)验证了 Triton 3.5.0 兼容后的编译、启动和同步，数值 verdict 见上述全组评测。12 月 6 日查得公开榜第十名为 **0.934099**，下次送评前需刷新。本轮无新官方送评。[NVIDIA B200 榜单](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/226/B200)

## 待验证与接续

1. **先定位长路误差。** [未执行的学生 TMEM 中继探针](runs/rsi-fb-017_261205-220513-9655/pending-probes/long_tmem_relay.py)保留了迭代 4 中断时的原始源码。恢复后将它放到隔离探针树的 `notes/`，并把 [D0.6+D0.7 的确切失败源码](runs/rsi-fb-017_261205-220513-9655/trials/aa4ffc5b64e4a3ad65f132e3b2dd78251b2c539defccc71584da64f210420fb4/submission.py)放在同一树根目录并命名为 `kernel.py`。探针比较 1–3 个 beat 的中间 QK 和最终 PV 累加，目标是区分矩阵布局或跨 warp 交接误差与在线 softmax、因果掩码或 LSE 路径误差。目前根因仍待确认。
2. **再验证完整 attention。** 取得可用 GPU 租约后，通过 Forge 原生队列续跑独立教师／学生流程。先用带逐项 oracle 的长路探针覆盖多 beat、尾块、最大值变化和全遮罩行。之后先跑 `wl4`，再跑全部 21 项并与同卡 seed 比较。按[教师补丁](runs/rsi-fb-017_261205-220513-9655/teacher-meta-1.patch)在 `wl4`、`wl5` 和 `wl19` 核对最终的 TMA 写入和矩阵读取。
3. **并行方向是短路降延迟，收益待测。** 把三个长 workload 假设性替换成各自已公布的 SOL-bound 时延，其余 18 项固定，预测均分约 **0.92275**。短路可单独验证减少空 query 行的 softmax 归约，并按 key 宽度测量。只有可复现的改善才替换 seed。候选在全部 workload 正确计时并达到实时前十门槛后，再用相同的独立文件完成官方镜像回放并交给统一 dispatcher。
