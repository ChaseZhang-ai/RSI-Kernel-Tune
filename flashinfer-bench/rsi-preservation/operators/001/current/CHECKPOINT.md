# 算子 001 研究交接 · 2026-12-08

`001_fused_add_rmsnorm_h2048` 对应 SOL kernel 210，目标为 B200 v1.1 前十。12 月 6 日归档的第十名为 **0.672498 SOL**，接手时需复核榜单。已存档的最佳官方成绩为 **0.615563 SOL**（106232，7/7）。当前保留原 packed NVRTC 源码，SHA-256 以 `e8cdfd8f` 开头。没有候选进入官方提交队列。 [榜单](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/210/B200) · [门槛快照](../runs/rsi-fb-001_261205-221152-0b83/top-ten-cutoff.json) · [官方评测](https://research.nvidia.com/benchmarks/sol-execbench/submission/106232) · [保留源码](kernel.py)

## 实测与失败记录

| 源码和范围 | B200 结果 | 结论 |
| --- | --- | --- |
| Packed NVRTC 种子，三次原始全量测量 | 每次均通过并计时 7/7。CUPTI 设备延迟几何均值 5.3 µs，本地 SOL 估计 0.5766–0.5772。 | 保留为优化起点。 |
| 同一 packed 种子，两次额外 BenchX 全量测量 | 1796479041 为 5.3 µs、0.5780。1796496579 为 5.2 µs、0.5795。 | 源码字节一致。两次使用的评测器快照不同，结果用于复测记录。 |
| RSI 决策 D0.1，单行 Triton 候选 | 首次因开发端缺少 Python 3.12 的 `Python.h`，在启动前失败。补齐头文件后，1796491889 通过并计时 7/7，为 6.1 µs、0.5311。 | 七个 workload 均比首个 packed 种子测量慢，保留原种子。 |

[种子三次测量](../runs/rsi-fb-001_261205-221152-0b83/packed-seed-baseline.json) · [BenchX 脱敏证据](../runs/rsi-fb-001_261205-221152-0b83/benchx-b200-evidence.json) · [D0.1 教师里程碑](../runs/rsi-fb-001_261205-214332-f152/milestone.md) · [D0.1 候选源码](../commits/130cb62d3e6339a6fba14739fea436b8af7d94b4/kernel.py) · [D0.1 决策及失败记录](../runs/rsi-fb-001_261205-214332-f152/round.json) · [D0.1 全量复测](../runs/rsi-fb-001_261205-214332-f152/triton-retry-b200.json)

其余六条 BenchX 记录只覆盖 batch 6，用于排查辅助计时检查。1796497020 在打印正确性通过后段错误退出，没有最终评测 JSON。1796497198 的辅助检查返回 `ok`，其评测器快照早于最终提交，差异是最终版本额外输出 `compared_events_ms` 字段。SSH 等锁超时和运行超时的修复已在 `5949c19`，辅助计时器校准已在 `603bcc3`。终版评测器仍待一次完整的七 workload 验证。 [BenchX 记录](../runs/rsi-fb-001_261205-221152-0b83/benchx-b200-evidence.json) · [SSH 运行器](../../../../../src/rsi_kernel_tune/submit/direct.py) · [辅助计时器源码](../../../../../src/rsi_kernel_tune/card_template/eval/leaderboard.py)

## 接手顺序

1. 等待协调者分配可用的专用 GPU，并确认 supervisor gate 开放。以当前提交重建原生 SOL 卡，使用同一七个 workload、1500/3996 MHz 锁频及 CUPTI 协议复测种子。可用 `forge bench <task-dir> --candidate <seed.py> --workloads all --repeat 3 --mode target`。 [任务参数](task.toml) · [完整 workload 与契约](PREFLIGHT.md) · [BenchX 用法](../../../../../docs/benchx.md)
2. 恢复独立 RSI teacher/student。上一轮 NCU 探针已通过，源码模式在 agent 启动前被动态引用词检查拦下。若教师 oracle 仍与学生获准读取的 warm start 字节一致，使用框架为该情形提供的 `kb_lint_oracle_tokens = false`，保留静态检查及角色隔离。 [原生运行 checkpoint](../runs/rsi-fb-001_261205-221152-0b83/README.md)
3. 优先让教师评估小 batch 路径的两个**未实测假设**：每 warp 从四个统计量改为两个，以及单独调整 CTA 复制数或 preferred cluster width。大 batch 的备选是延迟 BF16 权重扩展。这些改动需独立测量，保留可重复的全量改善。达到复核后的本地门槛时，由共享 dispatcher 处理官方提交。 [SM100 指令证据与实验假设](REFERENCE-NOTES.md)
