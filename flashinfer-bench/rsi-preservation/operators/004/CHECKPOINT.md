# FlashInfer 算子 004 研究交接

更新于 2026 年 12 月 8 日。算子 `004_gemm_n128_k2048`，SOL kernel 213，目标为 B200 v1.1 前十。公开接口为 `run(A, B, C)`，写入调用方提供的 FP16 输出。N=128、K=2048，共 25 个 M 工作负载。本轮仅归档。

## 实测结论

同一 B200、1500/3996 MHz 锁频、冷 L2 和 CUPTI kernel span。下表各行均通过并计时 25/25。SOL 为本地开发卡分数。

| 方案 | 设备延迟几何均值 | 本地 SOL | 证据 |
| --- | ---: | ---: | --- |
| 原始 warmstart，修复后复测 | **5.5 µs** | **0.6548** | [源码](current/kernel.py) · [逐负载记录](rounds/2026-12-06-b200-repaired-runner/warmstart-1796497754.json) |
| 同一 warmstart，修复前对照 | 5.5 µs | 0.6551 | [逐负载记录](rounds/2026-12-06-b200-rsi/assigned-warmstart-1796493587.json) |
| Triton 替换小、中 M 的原生路径 | 5.9 µs | 0.6392 | [源码](rounds/2026-12-06-b200-repaired-runner/triton-short-middle-control.py) · [逐负载记录](rounds/2026-12-06-b200-repaired-runner/triton-short-middle-1796498463.json) |
| 128 行 tile 的缓冲 6→3 级 | 5.8 µs | 0.6387 | [源码](rounds/2026-12-06-b200-rsi/large-128-three-stage.py) · [逐负载记录](rounds/2026-12-06-b200-rsi/large-128-three-stage-1796494866.json) |
| 64 行 tile 的缓冲 4→2 级 | 5.6 µs | 0.6519 | [源码](rounds/2026-12-06-b200-rsi/large-64-two-stage.py) · [逐负载记录](rounds/2026-12-06-b200-rsi/large-64-two-stage-1796495101.json) |

保留原始 warmstart，源码 SHA-256 为 `2da948b553f63006009e383e4338e6092f64640ca9486845f37a94a5dfe36a54`。Triton 替换的主要损失出现在 M=172–952。128 行 tile 缩短缓冲后，受影响的五个大 M 延迟从 17.2–20.4 µs 增至 22.8–26.0 µs。64 行 tile 的 M=8828 从 14.2 增至 18.2 µs。两次试验均保持原 tile 和网格，结果支持保留当前缓冲深度。[首轮完整记录](rounds/2026-12-06-b200-rsi/README.md) · [修复后完整记录](rounds/2026-12-06-b200-repaired-runner/README.md)

D0.7 的首次探针把带冒号的 PTX 指令识别成标签。修正后，两种大 M 配置均通过，探针数值差为零，观察到 3 和 5 个 beat 的预取领先，编译器报告零 spill。此结果来自调度探针。Nsight Compute 缺少可选的 `PmSampling_WarpStates` 节，回退路径已输出 stall 采样，时间轴仍缺失。[失败证据](rounds/2026-12-06-b200-repaired-runner/d07-staged-schedule-1796499309.txt) · [修正探针](rounds/2026-12-06-b200-repaired-runner/d07_staged_schedule.py) · [通过证据](rounds/2026-12-06-b200-repaired-runner/d07-staged-schedule-1796499665.txt) · [Profiler 摘要](rounds/2026-12-06-b200-repaired-runner/profiler-fallback-jobs.json)

最后一次开发运行因 GPU 访问超时停在 D0.7 后，停止时无在途作业。该运行未产生新的官方评测。2026 年 12 月 6 日记录的榜单第十名为提交 `42406`，**0.712437 SOL**。接手后以届时榜单为准。[B200 v1.1 榜单](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/213/B200)

## 待验证与接手顺序

1. GPU 分配和 supervisor gate 恢复后，从修复后的 Forge run `rsi-fb-004_261206-030205-b2e3` 接手，继续独立的 teacher 和 student 流程。[轮次记录](rounds/2026-12-06-b200-repaired-runner/README.md)
2. **首要假设**。统一从 K sector 0 开始可能提高并发 CTA 的权重扇区复用。也可能因请求集中变慢。基于原始 warmstart 做单变量 A/B，固定原生小、中 M 路径以及大 M 的 tile、网格、缓冲深度和输出 drain。先验证两个输入的 sector 顺序配对、完整 K 覆盖和尾块，再以 25/25 正确性与锁频 CUPTI 计时做可重复比较。[Teacher 指导](rounds/2026-12-06-b200-repaired-runner/teacher-m1.md) · [未上卡的探针草稿](rounds/2026-12-06-b200-rsi/staged-k-order-probe-paused.py)
3. **后续假设**。若 K 顺序无收益，再由 teacher 分别提出 tile、网格或输出 drain 实验。相邻缓冲深度仅在资源与预取探针支持时试验。现有缩深度结论适用于原几何。达到届时前十门槛的独立源码需用同一份文件做完整 evaluator replay，通过全部负载后交中央 dispatcher。
4. [学生注释补丁](rounds/2026-12-06-b200-repaired-runner/stage-audit-comments.patch) 保存暂停时的未提交改动。它以 [Triton 对照源码](rounds/2026-12-06-b200-repaired-runner/triton-short-middle-control.py) 为基底，只有 D0.7 注释，可用于恢复工作区。该草稿没有独立 GPU 结果。
