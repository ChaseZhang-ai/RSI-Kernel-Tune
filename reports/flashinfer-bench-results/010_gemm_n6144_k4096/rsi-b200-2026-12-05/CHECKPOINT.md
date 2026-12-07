# 算子 010 接手记录（2026-12-08）

`010_gemm_n6144_k4096` 对应 SOL-ExecBench 219，计算 FP16 `C = A @ B.T`，以 `run(A, B, C)` 写入预分配的输出。完整卡含 43 个 workload。当前目标为 B200 v1.1 前十，2026-12-06 记录的第十名门槛为 **0.568999 SOL**，提交前应重新查询。 [官方榜单](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/219/B200)

## 已有实测

| 对象 | 条件与结果 |
| --- | --- |
| 可移植 Triton 候选 `54d750aa` | 本地 B200 任务 `1796491952`，**43/43 通过并计时**，CUPTI 几何平均 **62.7 µs**，平均 **0.187737 本地 SOL**。这是一次完整测量和当前候选对照。 [源码](../../../../flashinfer-bench/rsi-preservation/operators/010/commits/54d750aa5fc8a71f36722c4f4d76270cb8dce936/kernel.py) · [逐 workload 结果](54d750a-b200-1796491952.json) |
| 定义自带的 PyTorch eager 参考 | 暂停后，已排队的本地 B200 任务 `1796492835` 完成了 **43/43 参考计时**，CUPTI 几何平均 **20.7 µs**。这是独立 `ref` 模式的一次读数，可供教师蒸馏参考；候选评分仍使用官方逐 workload 基准。 [逐 workload 参考结果](eager-ref-b200-1796492835.json) |
| 历史官方 B200 最佳不完整试验 `107431` | **42/43 计时**，报告 SOL **0.396165**。M=8192 返回 `RUNTIME_ERROR`；较新的 `107852` 缺 M=112、200。两个结果均属于历史候选。 [官方结果归档](../../../../flashinfer-bench/rsi-preservation/operators/010/current/official-feedback.json) |

本地两次完整计时读回相同的 1500/3996 MHz 锁频。当前完整候选低于上述前十门槛，算子队列暂无待提交候选。本次归档未运行 GPU 实验。 [复现方式与实验历史](README.md)

## 失败原因与待验证思路

- **已定位。** 原 Gluon seed 在本地 Triton 3.5.0 因 `TensorMemoryLayout(..., col_stride=1)` 接口不兼容，在首个 workload 编译失败。另有早期 launcher 缺少 `Python.h` 的环境故障，补齐头文件后 `54d750aa` 已完成全卡。旧重试 `1796482357` 在锁队列中耗尽 runner 时限，未产生评测 verdict。队列超时和诊断计时的框架改动已有提交 `8050dba`、`7bf83b0`。 [种子失败记录](seed-b200.json) · [框架改动](../../../../src/rsi_kernel_tune/submit/direct.py) · [诊断计时代码](../../../../src/rsi_kernel_tune/card_template/eval/leaderboard.py)
- **待验证。** RSI 学生保留了地址计算外提、按连续布局或尾行选择掩码、转置累加器等变体。本轮补齐第一轮全部决策对应的精确源码。`c512542` 仅完成 SM100 离线交叉编译；这些变体仍待完整 GPU 评测。 [教师指导与学生决策](../../../../flashinfer-bench/rsi-preservation/operators/010/runs/sol-010-rsi_261205-214528-6560/) · [候选源码](../../../../flashinfer-bench/rsi-preservation/operators/010/commits/) · [c512542 编译记录](c512542-triton-3.5-sm100.jsonl)
- **优化假设。** 优先探索低 M 的 GEMV 或交换操作数的 Tensor Core 路径，同时验证旧 Gluon 主路径在两套 Triton API 上的兼容性。39/43 个 workload 的 M≤256，即使其余四个的分数都升至 1.0，当前候选的平均 SOL 也只会到 **约 0.274456**。覆盖率回归优先检查 M=112、200、8192。 [计算依据](54d750a-b200-1796491952.json)

## 恢复点

原 controller 已在 `sol-010-rsi_261206-013237-cc17` 的参考基线阶段暂停。已完成的单次参考结果已归档，尚无完整的 native 重复基线。收到健康专用 GPU 的分配且 supervisor 放行后，先通过原框架恢复基线阶段，再用独立教师和学生会话推进。将新候选与 `54d750aa` 在同一 B200、相同 workload、锁频和 CUPTI 协议下复测，保留可重复提升；完整通过并计时 43/43 且达到实时门槛后，才交中央 dispatcher。
