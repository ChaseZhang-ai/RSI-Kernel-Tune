# FlashInfer 012 研究 checkpoint · 2026-12-08

`012_gqa_paged_decode_h32_kv4_d128_ps1`，SOL-ExecBench kernel ID `221`，目标 B200 v1.1 前十。当前应保留精确的 106717 种子。最近一轮已取得完整本地基线，尚无经过重复对比的替代实现。

## 已实测与待区分的结果

| 证据 | 结果 | 范围 |
| --- | --- | --- |
| [本地 B200 完整基线](runs/rsi-fb-012_261206-013151-0062/seed-full-b200.json)，任务 `1796492439` | 正确性通过并计时 **48/48**。设备几何平均延迟 **20.5 µs**，本地 SOL **0.8944**。 | 单次冷 L2 CUPTI 运行，SM 和显存时钟分别为 1500 和 3996 MHz。按 batch 1、16、64 分组的延迟分别为 7.587、20.560、55.460 µs。 |
| [本地 B200 定向回放](runs/rsi-fb-012_261206-013151-0062/seed-scoped-b200.json)，任务 `1796482398` | **6/6**，本地 SOL **0.8955**。 | 覆盖 `wl10`、`wl13`、`wl19` 三个历史失败及匹配对照。评测器输出完整结果后，外层 SSH watchdog 仍将该任务标为失败。 |
| [历史官方 B200 评测](runs/2026-12-05-bootstrap/official-b200.md) | `106717` 报告 **0.841698 SOL**，计时 **45/48**。`107535` 计时 **45/48**，失败 workload 集合发生变化。 | 官方归档未给出足够的异常细节来归因。当前本地完整通过不能替代新的官方评测。 |

[精确种子源码](current/kernel.py)的 SHA-256 为 `ee0dda1218fa6a81dac5e82fad0ef4339efc207ba389540edb9290b175662aa7`，与完整基线任务的提交树一致。[历史候选源码及对应证据](submissions/)和[历史 hybrid 源码](../../../012_gqa_paged_decode_h32_kv4_d128_ps1/submission.py)均已在仓库中。近期运行目录中的算子源码均与种子相同，因此本次用链接保留精确源码。最近一次已记录的榜单门槛是 2026-12-06 的第十名 `61796`，**0.953248 SOL**。恢复工作时需复查榜单。 [门槛记录](runs/rsi-fb-012_261206-013151-0062/top-ten.md) · [NVIDIA B200 榜单](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/221/B200)

## 停点与已知失败

- 活跃阶段留下的最近本地运行标识是 `rsi-fb-012_261206-013151-0062`。NCU 预检任务 `1796491911` 和第一份完整种子测量均已完成。实验记录停在基线阶段，未生成新的 teacher milestone、student 决策或确认结果。尚未记录进程停止原因，也未发现该算子的官方队列提交。
- 最早的任务缺少 `packaging`，导致 `safetensors.torch` 导入失败。共享依赖修复后导入通过。初始卡缺少随仓库提供的 `eval/ncu_probe.py`，后续预检已成功。两次单独测量 eager 参考的任务在输出结果前达到外层 watchdog 上限。后续改用 `all` 测量精确种子作为本地性能比较基线，仍由原始 eager 定义判正确性，并使用原有 `T_b`、`T_SOL` 计算得分。 [失败与恢复记录](runs/rsi-fb-012_261205-215751-4228/README.md)
- 分支已包含 `813b961` 的 SSH 排队与执行超时修复，以及 `bd33d18` 的 advisory timer 开销校准。归档的完整种子测量使用旧实验快照，时间来自 CUPTI。本轮没有在 B200 上验证上述工具改动。

## 接手顺序

1. 先检查协调器 gate 和已有任务，按 Forge 的机制恢复原任务或重建冻结的 48-workload 卡。保留独立的 GPT-6.2 Sol medium teacher 与 student，以及共用 GPU 锁。读取已完成任务 `1796492439` 的结果作为实测起点。若恢复流程需要重新采样，通过 `forge bench <冻结任务目录> --candidate flashinfer-bench/rsi-preservation/operators/012/current/kernel.py --workloads all --repeat 3 --json <结果文件>` 复核基线和噪声。单次记录无法估计噪声。
2. **待验证假设**。先将大 batch 的 64 与 128 token split producer 在相同 merge 设置下配对量测，再单独调 merge tile。batch 1 的 128-token grouped direct 在离线 SM100 编译中用了 53,256 字节共享内存，可比较更小的局部 tile 并核实实际占用率。合并页索引读取、异步 K/V gather 和 cluster merge 分开测试。历史 GB300 结果用于排序这些尝试，尚无可归因的 B200 增益。 [设计依据与出处](runs/2026-12-05-bootstrap/reference-review.md) · [SM100 编译证据](runs/2026-12-05-bootstrap/seed-sm100.json)
3. 用相同 B200、时钟、计时协议和全部 48 个输入对比每个候选。只有可重复且超过噪声的改进才替换种子。候选达到实时前十门槛后，以推送的源码哈希和完整正确性、计时证据交给中央 dispatcher。
