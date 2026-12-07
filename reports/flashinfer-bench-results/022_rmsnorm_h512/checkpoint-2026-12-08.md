# 022_rmsnorm_h512 接续 checkpoint

截至 2026-12-08，算子对应 SOL-ExecBench kernel 231，目标为 B200 v1.1 排名前十。最近已归档的第十名门槛是 2026-12-06 快照的 **0.738022 SOL**（#67218）。恢复时重新读取排行榜，再用当时的门槛判断能否入队。 [排行榜](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/231/B200) · [门槛快照及测量数据](../../../flashinfer-bench/rsi-preservation/operators/022/runs/sol-022_261205-214432-6d4b/measured-m0/evaluation.json)

## 已实测证据

| 项目 | 结果 |
| --- | --- |
| 官方全覆盖基线 | #106855，**0.495198 SOL**，8/8 workload 有效。源码 SHA-256 为 `8433d9cfa9a887aaa0b5afee2946a2a06e0bd042f3e1cfad763942c529c5ac61`。 [源码与提交凭证](../../../flashinfer-bench/rsi-preservation/operators/022/submissions/8433d9cfa9a887aaa0b5afee2946a2a06e0bd042f3e1cfad763942c529c5ac61) |
| 本地 B200 复测 | RSI D0.1 的源码与 #106855 字节相同。首次及三次确认作业均通过并计时 8/8，CUPTI 设备时间几何均值为 3.7 µs，三次确认的本地 SOL 为 0.6424–0.6433，中位数 **0.6427**。九项适用的正确性监控均通过。 [源码、教师里程碑与运行证据](../../../flashinfer-bench/rsi-preservation/operators/022/runs/sol-022_261205-214432-6d4b/measured-m0/README.md) |
| 已归档的部分通过变体 | #107480 和 #107618 均计时 7/8，分别在 batch 32 和 batch 18 报 `RUNTIME_ERROR`。两者的小批次单 warp 路径在离线 SM100 编译中生成相同的可执行 PTX。后续的权重复用改动只改变八行 bulk 路径的 PTX。评测没有给出异常细节，运行失败的根因仍未查明。 [变体源码、编译对照和失败分析](rsi-reference-review-2026-12-05.md) |
| Gluon 备选 | 布局修复后的源码在 GB300 通过 8/8。已有 B200 尝试仅计时 6/8，因此仍为备选。 [源码](../../../flashinfer-bench/022_rmsnorm_h512/submission.py) · [评测与布局问题](README.md) |

## 当前停点

- 原生运行 `sol-022_261205-214432-6d4b` 的最后实测决策是 D0.1（RSI commit `9196b8dec8c5d801c84369830efd56474feaff1a`）。教师已经补充 D0.2，要求验证各 dispatch 的标量寄存器活跃集，再关闭 M0。上一轮在 D0.2 取得实测前耗尽预算。 [教师里程碑](../../../flashinfer-bench/rsi-preservation/operators/022/runs/sol-022_261205-214432-6d4b/measured-m0/milestone.md)
- 随后启动检查 1796491919（NCU）和 1796492453（Triton 环境）均成功，并确认 1500/3996 MHz 时钟。它们是启动诊断。归档时 Forge 的运行记录仍显示 `running`，本地无对应控制进程，监督器显示暂停且该算子有零个活跃 GPU 作业。运行目录里的调度记录原样保留，其可公开的进展归纳在此。 [运行历史](../../../flashinfer-bench/rsi-preservation/operators/022/runs/sol-022_261205-214432-6d4b/README.md)
- 没有新通过 D0.2 的候选或待提交条目。分支已包含提交 `9d01453` 的远程 watchdog 和 profiler 兼容性修复，以及 `97a7b8b` 的 advisory timer 校准。B200 正式对照仍使用完整 workload 的 CUPTI 数据。

## 待验证与接手步骤

1. 确认监督器放行，再用共享 GPU 锁恢复一个 RSI 运行，保留独立的教师和学生会话。先完成 D0.2 和 M0，保留上述全量 B200 控制及三次复测的离散范围。
2. **假设**。优先在 batch 18 和 32 对照基线，同锁重放两个部分通过的精确源码并捕获第一个同步异常。定位或排除失败后，分别测量一、二、四 warp 的小批次路径。单独测 batch 539 的行分组。大批次的权重复用和 128/256-bit 访问宽度作为后续独立变量，保留未对齐回退。固定基线其余 workload，公式推算小批次共同降至约 1.628 µs 才能触及该快照的第十名门槛。这个数字未经 GPU 验证。 [比较方案与推导](../../../flashinfer-bench/rsi-preservation/operators/022/runs/sol-022_261205-214432-6d4b/measured-m0/README.md)
3. 新候选在相同 B200、时钟、八项 workload 和 CUPTI 协议下与基线对照。只采纳可重复的改善，保留回退记录。不同源码在 8/8 通过并计时、且本地 SOL 达到复查后的门槛时，先推送精确源码及脱敏证据，再通过中央 dispatcher 入队。正式评测接受后 checkpoint 并释放 GPU 名额，官方评分低于门槛时再进入轮转。
