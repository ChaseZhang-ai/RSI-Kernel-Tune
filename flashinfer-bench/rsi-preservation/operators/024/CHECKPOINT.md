# 024_rmsnorm_h2048 接手记录

归档于 2026-12-08。最近一次 B200 实测为 2026-12-06，运行 `rsi-fb-024_261206-030437-761a`。目标为 SOL-ExecBench B200 v1.1 前十。上次核对的第十名为 **0.786506 SOL**。恢复后需复核榜单。[NVIDIA 排行榜](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/233/B200)

## 实测与结论

以下均为同一块 B200 上的修复版 Forge 卡结果。SM/显存时钟回读为 1500/3996 MHz，使用冷 L2 CUPTI 计时。每项均通过正确性检查并完成 7/7 个 workload 计时。延迟为逐 workload 设备中位数的几何均值，SOL 为各 workload 得分的算术均值。

| 源码 | 本地 SOL | 设备延迟 | 证据 |
| --- | ---: | ---: | --- |
| [保留的 #106629 基线](current/kernel.py) | 0.6875 | 5.2 µs | [1796497492](runs/rsi-fb-024_261206-030437-761a/b200-gpu2-seed-job-1796497492.json) |
| [连续与跨步寻址分流](runs/rsi-fb-024_261206-030437-761a/round-00-dense-stride-split/submission.py) | 0.6887 | 5.2 µs | [1796498451](runs/rsi-fb-024_261206-030437-761a/round-00-dense-stride-split/b200-gpu2-job-1796498451.json) |
| [合并流式对齐判断](runs/rsi-fb-024_261206-030437-761a/round-01-packed-stream-alignment/submission.py) | 0.6870 | 5.2 µs | [1796499258](runs/rsi-fb-024_261206-030437-761a/round-01-packed-stream-alignment/b200-gpu2-job-1796499258.json) |
| [小批量每 CTA 一 warp](runs/rsi-fb-024_261206-030437-761a/round-02-one-warp-short-tiers/submission.py) | 0.6760 | 5.4 µs | [1796499393](runs/rsi-fb-024_261206-030437-761a/round-02-one-warp-short-tiers/b200-gpu2-job-1796499393.json) |
| [小批量每 CTA 两 warp](runs/rsi-fb-024_261206-030437-761a/round-03-two-warp-short-tiers/submission.py) | 0.6829 | 5.3 µs | [1796499533](runs/rsi-fb-024_261206-030437-761a/round-03-two-warp-short-tiers/b200-gpu2-job-1796499533.json) |

本轮最好的候选与基线的全组延迟在记录精度内相同，未证实可重复收益。既往卡的流式激活和写出缓存调整也接近噪声范围。单独把权重载入改为默认一致性缓存，使两个大 workload 从 25.3/20.4 µs 退化到 28.6/23.5 µs。保留原始基线和权重缓存策略。#106629 的历史官方成绩为 **0.677491 SOL**。本轮候选均未进入官方评测队列。[旧卡对照](runs/rsi-fb-024_261205-220613-0b1a/README.md) · [历史官方反馈](current/official-feedback.json)

## 失败与恢复点

生成的评测卡漏打包 `eval/ncu_probe.py`。提交 `a388e37` 修复了打包，B200 smoke 和环境检查随后通过。可选 PM 采样缺少 `PmSampling_WarpStates`，回退路径能读取压缩报告并为 batch 16254 提取有效采样。短 workload 的采样量不足。迭代 4 后 Forge 因无收益回滚，工作区落在 `781840c4dc82446e84cb8e7bad2c8d5df4c4241e`。随后 SSH 握手超时，分析作业在进入 GPU 前失效，重试已停止。停机时无在途 GPU 作业。[运行记录](runs/rsi-fb-024_261206-030437-761a/README.md) · [脱敏恢复状态](runs/rsi-fb-024_261206-030437-761a/resume-state.json)

## 未验证的假设与下一步

1. **流式路径假设。** batch 16254 的 1,061 个已解析 NCU 样本显示 long scoreboard 占 40.7%，barrier 占 16.3%。可单独试验调整激活与权重加载的发射顺序，并缩短跨归约的寄存器存活期。保持 32 字节向量访存、权重缓存策略及奇数末行谓词，观察寄存器、溢出和两个大 workload 的 CUPTI 延迟。[NCU 证据](runs/rsi-fb-024_261206-030437-761a/round-00-dense-stride-split/b200-gpu2-wl4-profile-job-1796498673.json)
2. **小批量路径假设。** 一、两 warp 单独缩窄均退化。下一轮可保持已测较优的 warp 宽度，单独试验编译期固定的向量载入与局部 FP32 归约，比较每 CTA 指令数及五个小 workload 的延迟。保持数值门槛、通用形状和跨步回退，验证输出边界哨兵。
3. **续接。** 先确认调度许可和 GPU 可用，再通过原生 Forge 分别运行 teacher 和 student。工作区头采用上面的恢复状态，正式比较以同卡重测的 #106629 源码为准。使用相同锁、时钟、全 7 workload 数值门槛和 CUPTI 窗口交错复测。只有本地成绩达到当时前十门槛且同一独立文件通过全量官方兼容回放，才将该文件交中央 dispatcher 排队。[教师指导](runs/rsi-fb-024_261206-030437-761a/teacher-milestone-v2.md) · [跨步探针](runs/rsi-fb-024_261206-030437-761a/m0-row-contract-probe.py)
