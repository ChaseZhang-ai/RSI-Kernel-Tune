# 005_gemm_n256_k7168 研究交接

截至 2026-12-08。SOL-ExecBench kernel 214，目标为 B200 v1.1 前十。已归档的第十名门槛为 **0.716581**，取自 12 月 6 日（北京时间）的[排行榜快照](runs/sol-campaign-005_261205-215901-de1d/top-ten-cutoff.json)。提交前需重查门槛。

## 已实测

| 源码 | 结果 | 处理 |
| --- | --- | --- |
| [当前种子](current/kernel.py) · SHA-256 `7670abf8fd6c7ef726b8d2782c0b11c4e13f4862d1ca576a7f0396a65dcb5f51` | [官方 #106581](earlier-evaluations/optimization/result.json) 17/17，SOL **0.669531**。修复后[本地 B200 评测](runs/sol-005-parity_261206-030217-8c0b/seed-b200.json) 17/17 通过并计时，CUPTI 几何平均 **7.4 µs**，本地 SOL **0.6766**。 | 继续作为全组基准。 |
| [M=901 五级 TMA 候选](runs/sol-campaign-005_261205-215901-de1d/candidates/5f035bba2e6805ee6e2b71aa322d1ff08b050366e5238d3b7146185770a42ac3/submission.py) | [五组配对实验](runs/sol-campaign-005_261205-215901-de1d/d1-stage-sweep.json) 相对四级中位快 **2.320 µs**，噪声阈值 **0.255 µs**。二级和三级均变慢。[全组结果和重复测量](runs/sol-campaign-005_261205-215901-de1d/candidates/5f035bba2e6805ee6e2b71aa322d1ff08b050366e5238d3b7146185770a42ac3/measurement.json) 17/17 通过并计时，首测 **7.3 µs**、本地 SOL **0.6782**。 | 与同卡种子 **7.3–7.4 µs** 的全组区间重叠，RSI 回滚。保留 M=901 的局部收益和精确候选源码。该候选未送官方评分。 |

最近一次 RSI 使用独立的教师、学生会话，完成了 M0。学生验证 17 个官方工作负载和一个非对齐跨步样例均每次只启动一个设备内核，并记录了 9 个运行范围的指令、等待和寄存器证据。旧账本因复用已完成的决策 ID 停在 `HOLD_PATCH`。新账本进入 D1.1 后，作业 `1796498931` 因 workload 2 的 NCU 短符号 `gemm_cluster` 对应多个模板特化而失败，此时尚未修改内核。最近检查点记录了设备重新分配后的暂停。 [旧账本故障](runs/sol-campaign-005_261205-215901-de1d/cluster-decision-checkpoint.json) · [教师指导与学生证据](runs/sol-005-parity_261206-030217-8c0b/README.md) · [D1.1 失败记录](runs/sol-005-parity_261206-030217-8c0b/gpu-lease-checkpoint.json)

## 待验证与接手顺序

1. 有可用的 B200 且调度器放行后，从 D1.1 交接点继续。先让学生修复[等待探针](runs/sol-005-parity_261206-030217-8c0b/d11-wait-profile.py)的符号归属。可用 [D0.3 的二进制哈希和完整符号](runs/sol-005-parity_261206-030217-8c0b/seed-profile-scopes.json)对照 workload 2，确认每次测量只对应一个特化。
2. **假设**：将不依赖结果的工作移到已定位的 cluster wait 前，可能降低暴露的等待时间。先核对等待对象、同步语义、寄存器和溢出，再在同卡同锁频下做配对计时。[教师的 clustered 路径实验设计](runs/sol-campaign-005_261205-215901-de1d/milestone-m1-cluster.md)
3. **假设**：按形状调整长 M 的 persistent TMA 分块或调度，可能与已测得的 M=901 五级流水收益叠加。`wl8` 和 `wl9` 的种子本地 SOL 分别为 0.3310 和 0.3272，可用[种子分 workload 数据](runs/sol-005-parity_261206-030217-8c0b/seed-b200.json)和[指令账本](runs/sol-005-parity_261206-030217-8c0b/d03-seed-ledger.md)选首个实验范围。
4. 对有可重复收益的独立候选，以锁频 B200 在原评测协议下验证并计时全部 17 个负载。达到届时门槛后，同卡复跑同一 SHA-256 的独立提交文件，全部通过再交中央调度器评分。 [修复后的评测流程](runs/sol-005-parity_261206-030217-8c0b/README.md)

本轮只归档和同步已有研究记录。
