# FlashInfer 026 RMSNorm H=7168 checkpoint

2026-12-08 (UTC+8) · SOL-ExecBench kernel `235` · branch `sol/operator-026`

## 实测结论

| 版本 | 本地 B200 SOL | 结论与证据 |
| --- | ---: | --- |
| 原始种子 `#106239` | **0.7974** | `1796482161`，通过并计时 8/8，继续用作对照。[源码与结果](runs/2026-12-06-b200-seed/README.md) |
| 大批次权重 `evict_last` | **0.8038** | `1796491938`，通过并计时 8/8。两个大批次的单次延迟各低 1.7 µs，尚无交替复测支持晋升。[源码与结果](runs/2026-12-05-bootstrap/README.md) |
| 小批次八分片 | **0.7970** | `1796492628`，通过并计时 8/8。批次 18 从 2.9 到 3.0 µs（存档精度），本次未见收益。[源码与结果](runs/2026-12-05-replication/README.md) |

这三次均采用相同的全 workload 判定、1500/3996 MHz 锁频和冷 L2 CUPTI kernel span。官方历史分独立记录，原始种子 `#106239` 为 **0.778375**，历史集合子评测 `#106095` 为 **0.788612**。本轮候选未进入中央评分队列。12 月 6 日记录的官方 B200 v1.1 第十名为 **0.857881**，接手时以实时榜单为准。[官方历史证据](current/prior/baseline-b200.json) · [B200 v1.1 榜单](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/235/B200)

## 失败与待验证思路

- **已拒绝寄存器上限 64。** 离线 SM100a 编译从每线程 70 降到 64 个寄存器，同时从零溢出变为各 16 字节的 spill load/store，触发预设淘汰条件，未上 B200。[源码、编译复现与结果](runs/2026-12-06-register-cap/README.md)
- **固定扫描尚未上 B200。** 小批次 CTA 固定读取完整一行做归约，输出阶段单独重读本分片。离线 SM100a 编译无溢出，5 个小批次的合成 CPU 输入均通过。降低寄存器占用能否抵消额外读流量仍是待测假设。[源码、teacher/student 决策与复现](runs/2026-12-06-fixed-scan/README.md)
- **早期环境故障已定位。** Triton JIT 曾因缺少 `Python.h` 失败，生成卡也曾缺少 Nsight 探针；后续种子已实际通过完整 B200 判定。[启动与恢复记录](runs/2026-12-05-b200-startup/README.md)

## 接手时

归档时 supervisor 对 026 显示等待专用 GPU 分配，活跃 RSI GPU job 为 0。恢复后按 supervisor 和共享 GPU 锁规则，在同一 B200、同一 8 个 workload、锁频和 CUPTI 协议下交替复测种子与权重缓存候选，再验证固定扫描。先确认可重复收益，再考虑组合两项改动；事件时间诊断与 CUPTI 成绩分开记录。达到实时第十名后才交中央 dispatcher，官方验收后交接。[任务配置](current/task.toml) · [评测和交接规则](current/prior/CAMPAIGN.md) · [评测器源码](../../../../src/rsi_kernel_tune/card_template/eval/leaderboard.py)
