# 算子 002 研究 checkpoint · 2026-12-08

`002_fused_add_rmsnorm_h4096`，SOL-ExecBench kernel 211。状态为等待专属可用 GPU。收到分配且监督器放行后续接。暂停前已排队的 NCU 预检已完成。

## 已验证

- **候选源码与官方实测。** 当前工作区的 kernel 与[提交源码](../../../002_fused_add_rmsnorm_h4096/submission.py)及[历史提交 #106240](earlier-evaluations/initial-batch/result.json)逐字节一致，SHA-256 为 `c6ed164c7847f4451b420d5ea346b31ca954dc5f3231b833f1d020126d45d837`。#106240 在官方 B200 评测中正确并计时 **14/14**，SOL **0.840895**。本轮未发现独立的新候选或新的官方提交。
- **本地 B200 实测。** Forge 作业 [1796482266](runs/sol-operator-002_261205-214323-cc66/seed-smoke-b200.json) 在 1500/3996 MHz 锁频下验证了 14 个稠密 batch、1 个非连续布局及空输入的启动行为。作业 [1796492854](runs/sol-operator-002_261205-214323-cc66/ncu-preflight-b200.json) 的 NCU 预检成功结束。batch 7 的 8 次 `quartile_rows` 采样均为每线程 40 个寄存器，采集到的 local load/store sectors 均为零。两项检查均未提供本次全卡正确性、计时或本地 SOL。
- **排名基准。** [12 月 6 日快照](runs/sol-operator-002_261205-214323-cc66/top-ten-2026-12-06.json)记录 B200 v1.1 第 10 名为 **0.892465**，续跑前应重查实时分数。[NVIDIA 榜单](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/211/B200)

## 失败原因与待验证方向

- **已定位的运行环境问题。** 非连续路径最初缺少 CPython 3.12 开发头文件，补齐后启动验证通过。旧 SSH runner 将 GPU 锁等待计入 1,980 秒执行限额，导致作业超时。提交 `118ee5b` 已拆分等待和执行期限，`74910ab` 校准了辅助计时诊断。冻结卡还缺少通用 `eval/ncu_probe.py`，通用预检因此失败，独立 NCU 入口已通过。[过程记录](runs/sol-operator-002_261205-214323-cc66/README.md)
- **尚未定位的官方失败。** [#107844](submissions/7513e8bf7b8ec5d5e42bd9da5c1214b60faac1523297a96ac6d8710d9cfa0e07/result.json) 的 batch 170 和 [#107464](submissions/d6336e412af374b2b1eb371622673f3f852432bfae92ffd05677d828b8cb79bc/result.json) 的 batch 7 均有 `RUNTIME_ERROR`。对应稠密特化已离线编译到 SM100，官方日志没有足够信息定位运行时失败阶段。
- **假设。** 若大 batch 流式路径存在寄存器压力，可将权重加载移近输出乘法，缩短权重存活期。代价可能是损失加载与归约的重叠。batch 7 的 NCU 采样无法判断这项假设，应以大 batch 实测为准。[独立教师里程碑](runs/2026-12-05-b200-bootstrap/milestone.md)

## 接手第一步

在[原生 run 检查点](runs/sol-operator-002_261205-214323-cc66/assignment-checkpoint.json)续接独立 teacher/student 流程。用已确认的种子建立当前 B200 的 14 个 workload 全量基线，再用相同锁频和冷 L2 CUPTI 协议配对复测独立变体。优势须超过重复测量波动。新候选通过且计时全部 14 项并达到实时前十门槛后，交中央调度器评分。

本地 launcher 的未提交改动仅用于在该算子的新代理轮次前检查监督器，遇到暂停或心跳过期时等待。行为记录在此，原改动和运行配置保留在本地。
