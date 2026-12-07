# 算子 009 研究 checkpoint

归档于 2026-12-08（北京时间）。算子为 `009_gemm_n5120_k2048`，SOL-ExecBench kernel 218。目标为 B200 v1.1 前十。截至本次归档，保留现有种子，中央队列中未发现本算子的新提交。

## 已实测

| 版本 | 全量 B200 正确性与计时 | 实测摘要 |
| --- | --- | --- |
| [种子源码](../../../flashinfer-bench/009_gemm_n5120_k2048/submission.py) | 25/25 | 开发机 job **1796479989** 的设备几何均值为 **24.824 µs**，本地 SOL **0.3952**。同源的官方提交 **#106595** 为 **0.395232 SOL**。 |
| [D0.1 显式 FP16 写回](../../../flashinfer-bench/rsi-preservation/operators/009/runs/rsi-fb-009_261205-221007-903c/candidates/d01.py) | 25/25 | **25.2 µs**，本地 SOL **0.3868**。 |
| [D0.2 指针分派与尾行掩码整理](../../../flashinfer-bench/rsi-preservation/operators/009/runs/rsi-fb-009_261205-221007-903c/candidates/d02.py) | 初测及三次复测均为 25/25 | 初测 **0.3986**，复测 **0.3878、0.3890、0.3963**，复测设备几何均值的中位数为 **25.1 µs**。正确性监控 job **1796492282** 通过 9 个适用场景，整数边界场景不适用。 |

D0.2 的大尺寸 persistent GEMM 实现与上一候选相同，初测波动集中在该路径，复测未支持性能提升。12 月 6 日记录的第十名为 **#30976、0.525140 SOL**，上述候选均未达到该门槛。接手时需重新核对排名。 [首轮源码、指导与复现步骤](../../../flashinfer-bench/rsi-preservation/operators/009/runs/rsi-fb-009_261205-221007-903c/README.md) · [首轮收尾证据](../../../flashinfer-bench/rsi-preservation/operators/009/runs/rsi-fb-009_261205-221007-903c/b200-round-1-closeout.json) · [B200 排行榜](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/218/B200)

## 失败与限制

- 历史官方运行在 M=6、63、14915 报过运行错误，记录缺少错误细节。相同种子在开发 B200 上通过了这三个形状，具体原因仍未确定。 [历史参考复盘](reference-review.md)
- 首轮 NCU PM 工具缺少 `PmSampling_WarpStates`，未生成 stall ledger。确认阶段缺少重测参照的命令，只保留候选绝对耗时。已有框架提交 `ab213ad` 调整 SSH 排队超时与分析工具兼容性，`3f7c8d2` 校准辅助计时诊断。没有找到使用这两个版本获得的新候选成绩。
- 后续 run `rsi-fb-009_261206-014424-de5a` 的 NCU 能力预检 **1796493285** 已成功。现存记录停在预检阶段，本地未发现仍运行的控制器、新学生决策或候选评测。 [预检与诊断摘要](../../../flashinfer-bench/rsi-preservation/operators/009/runs/rsi-fb-009_261205-221007-903c/b200-round-1-closeout.json)

## 未验证的方向与接手步骤

1. **假设**：大 M 的 persistent GEMM 可从输出 tile 排序或 TMEM 分段回写受益。先固定其余参数，优先比较 M≥8828 的单项改动。M=16–172 的候选方向是减少栅格 tile 的行填充并增加有效 CTA 并行度。上述 SM100 改动尚无当前候选的 B200 全量证据。 [机制与来源](reference-review.md)
2. 恢复前查看 supervisor gate 和旧 run 的真实进程及作业状态。使用共享 GPU 锁，在原样种子基础上由独立教师选定一个机制，再由学生实现。核对新卡的 CUDA/CUPTI 计时和官方工作负载，保留完整的 25 项正确性判定。
3. 对同源候选和种子交替复测，使用相同工作负载、1500/3996 MHz 锁频和 CUPTI kernel-span 窗口。只有收益超过实测波动且可重复时才替换种子。全量均通过并计时、且本地 SOL 达到实时门槛的精确源码由中央 dispatcher 提交。

本次只整理已有结果并同步，未启动 GPU 实验。
