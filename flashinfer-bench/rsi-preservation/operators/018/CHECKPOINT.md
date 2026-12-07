# 算子 018 研究交接

2026-12-08 · `018_mla_paged_decode_h16_ckv512_kpe64_ps1` · SOL kernel 227 · B200 v1.1

## 已实测

- **保留基线**为官方提交 `107617` 的精确源码，官方 **0.942347 SOL**，47 个工作负载全部通过并计时。同源 B200 本地首测 **0.9421 SOL、23.8 µs CUPTI 几何平均延迟**，三次完整复测为 0.9419、0.9420、0.9420。九项适用的压力测试通过。逐负载结果显示，batch 1 和 batch 16 合计贡献约 78% 的本地 SOL 缺口。[基线源码](current/kernel.py) · [逐负载实测、复测与压力测试](runs/rsi-fb-018_261205-220547-4a34/b200-evidence.json)
- **评测器复放**使用上游 `a9fa0804`，同源基线在锁定 1500/3996 MHz 的 B200 上通过 47/47。该记录提供正确性覆盖，未记录新的 SOL。分支另有 SSH 看门狗、分析器兼容性和 CUDA event 开销诊断修复。[复放证据](../../../../reports/flashinfer-bench-results/018_mla_paged_decode_h16_ckv512_kpe64_ps1/b200-evaluator-parity-2026-12-06.json)
- **失败记录**。旧 Gluon 提交 `106238` 有 46/47 项运行错误，复放重现 `expected broadcast left input to be a distributed_type` 编译错误。提交 `107429` 和 `107813` 各有一个不同的 batch-64 用例报错，公开记录缺少根因。早期本地 M0 在 SSH 截止前只得到 5 项正确性和 4 项 CUPTI 读数，后续完整基线已通过。资源拓扑审计补丁因预算结束且基线读数未变而回退。[复放错误](../../../../reports/flashinfer-bench-results/018_mla_paged_decode_h16_ckv512_kpe64_ps1/b200-evaluator-parity-2026-12-06.json) · [历史官方反馈](current/official-feedback.json) · [M0 部分结果](runs/rsi-fb-018_261205-214533-fc0f/partial-M0.json) · [回退的教师补丁](runs/rsi-fb-018_261205-220547-4a34/reverted-teacher-edits.txt)

## 已归档、待实测

| 思路 | 当前证据 |
| --- | --- |
| D01 将长路由的 split 从 128 页改为 256 页 | **离线编译通过**，14 个 SM100 launch specialization。首次 B200 评测在加载 trace 时缺少 `packaging`，没有候选正确性或计时结论。按基线成绩推算，即使这 21 个受影响用例均达 1.0，整体也仅约 **0.96145 SOL**。该数字是范围上界。[源码与测试](runs/operator-018-b200-preflight/README.md) · [首次评测故障](runs/rsi-fb-018_261205-214533-fc0f/initial-environment.json) |
| D02 在 split producer 与 merge 间使用 PDL | **离线编译通过**。Triton 3.5.0 和 fbtriton 两条路径均验证了 SM100 指令生成。开发草案默认走串行路径，PDL 需显式启用。B200 上的依赖顺序、正确性和收益待实测。[源码、验证脚本和编译证据](runs/operator-018-b200-pdl-preflight/README.md) |
| 缩短 batch-1 路由的单 launch CTA cluster | **教师假设**。以 cluster 内共享存储合并中等长度行的 split，尝试去掉全局 scratch 和第二次 launch。两项 B200 预检成功，工作区仍为基线，学生轨迹为零。本地持久化的运行状态未形成候选或评测结论。[里程碑](runs/rsi-fb-018_261206-013740-b0bf/milestone.md) · [预检 checkpoint](runs/rsi-fb-018_261206-013740-b0bf/launch-checkpoint.json) |

## 接手顺序

1. 核对 supervisor 和原生运行状态，再决定接续或重新生成 card，保持同一共享 GPU 锁和独立的教师、学生会话。先验证 CTA cluster 的编译、空行和 barrier 参与，再对照上述基线测量；得到可重复的收益后再试 batch 16 和更短的单行路由。
2. 对每个候选使用相同的 47 个工作负载、锁定时钟和 cold-L2 CUPTI 协议。全量通过并计时后做配对复测；落在实测波动范围内或退化时保留基线。保留准确源码、任务 ID、逐负载结果和失败原因。
3. 官方资格以重新读取的 B200 v1.1 第十名为准。**2026-12-06 存档值**为 `61345` 的 **0.971078 SOL**。全量通过、稳定改善且达到届时门槛的独立候选，再交中央 dispatcher；接受后 checkpoint 并释放本算子的 GPU 轮次。[门槛证据](runs/rsi-fb-018_261206-013740-b0bf/top-ten-cutoff.json)
