# FlashInfer 算子 016 研究交接

更新于 2026-12-08（北京时间）。算子为 `016_gqa_ragged_prefill_causal_h32_kv4_d128`，SOL-ExecBench kernel 225，目标为 B200 v1.1 前十。

## 实测基线

保留 causal-width seed。修复评测器后，任务 `1796497514`、`1796497680` 和回退复测 `1796499578` 均通过并计时全部 15 个工作负载。本地 SOL 为 **0.9204–0.9206**，设备延迟几何均值为 **8.4 µs**，时钟回读为 1500/3996 MHz，主计时采用冷 L2 的单次 CUPTI kernel span，辅助计时一致性检查均为 `ok`。源码 SHA-256 为 `95c7a7a14bd1c4f931cac037d1e8443544bb48459df20d0b9ed590b9dfde4c55`。 [基线源码](runs/2026-12-06-short-causal-keywidth/submission.py) · [修复后评测记录](runs/2026-12-06-repaired-evaluator/README.md) · [回退复测](runs/2026-12-06-b200-unavailable-checkpoint/control-1796499578.json)

2026-12-08 核对的官方第十名为提交 `112180`，SOL 为 **0.943486**。本轮同步时，该算子的待提交队列为空。 [B200 v1.1 榜单](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/225/B200)

## 已验证的取舍

| 方案 | 证据与结论 |
| --- | --- |
| 六 token 单可见 key 快捷分支 | **B200 实测**，0.9175 本地 SOL，三个目标用例约从 3.0 µs 退化到 3.6 µs。 [结果及源码](runs/rsi-fb-016_261205-220932-5a6a/decisions/D2.1/README.md) |
| 单 warp 短序列 HMMA | **B200 实测**，Gluon 和 inline HMMA 两版均通过并计时 15/15，分别为 0.9007 和 0.8869 本地 SOL。五个 34-token 用例从 4.3 µs 分别退化到 7.3–7.4 µs 和 9.8 µs。 [Gluon 版](runs/2026-12-06-guarded-short-warp/README.md) · [inline HMMA 版](runs/2026-12-06-repaired-evaluator/native-d1.1/README.md) |
| 将大尺寸 packed 路径合成单个 K/V 循环 | **离线编译**，双循环变为单循环，Triton 3.5 两个标准布局的 spill 写入/读取从 168/232–236 字节增至 644/656 字节，因此止于离线筛选。 [源码及编译记录](runs/2026-12-06-packed-single-pipeline/README.md) |
| 无布局保护的八 query tile | **离线编译与 CPU 模型**，两个标准布局消除了编译器报告的 spill，动态共享内存从 98,336 降至 82,944 字节。三种独立 stride 特化的 spill 增加，CPU 模型还发现跳过被遮罩的 V 块可能改变 NaN/Inf 行为，因此止于离线筛选。 [源码及离线记录](runs/2026-12-06-packed-half-query-tile/README.md) |

## 待验证与接手步骤

1. 当前暂停，作业数为 0。最近一次 profiler 作业 `1796499675` 缺少 NCU 的 `PmSampling_WarpStates`，退回无 PM 采集时连接中断，退出码为 255。恢复时先通过 supervisor 确认分配和状态，再继续原 RSI 记录。 [暂停记录](runs/2026-12-06-b200-unavailable-checkpoint/checkpoint.json)
2. **待验证假设**。优先推进带布局保护的八 query tile，两个子 tile 沿用原 16-query 父 tile 的有序 K/V 块访问上界。目标是保留标准布局上降低 spill 的潜力，同时维持被遮罩非有限值的行为。保留 descriptor 优先和原 16-query fallback。先补齐 Triton 3.5/3.6 SM100 编译及匹配的 spill 对照，再比对每行块访问、独立 Q/KV 偏移、空序列、尾块、stride、输出 padding 和 NaN/Inf。当前父上界草案还未完成离线验证，也没有设备实测。 [布局保护草案及离线 dispatch 证据](runs/2026-12-06-b200-unavailable-checkpoint/guard/) · [父上界草案](runs/2026-12-06-b200-unavailable-checkpoint/parent/kernel.py) · [教师判据](runs/2026-12-06-b200-unavailable-checkpoint/parent/teacher.md)
3. 通过离线检查后，用修复后的评测器按原条件测完整 15 个工作负载，并复测同一源码。替换基线需超过已观测波动，且目标用例的收益可复现。达到届时官方前十门槛后，用同一独立提交文件完成官方栈回放，再交由中央调度评分。 [评测协议与基线](runs/2026-12-06-repaired-evaluator/README.md)
