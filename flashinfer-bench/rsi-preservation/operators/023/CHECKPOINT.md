# 023_rmsnorm_h1536 研究 checkpoint

归档日期 2026-12-08（北京时间）。SOL-ExecBench kernel 232，B200 / SM100，目标为官方 v1.1 前十。

## 源码与实测

- **当前保留的 seed** 是[混合 CUDA/Triton 源码](../../../023_rmsnorm_h1536/submission.py)，SHA-256 为 `4d294ae5cded66441711e9a517b2e9e897819d61af2933a264f691b725c55639`。任务快照和当前工作区的内核均与它一致。[官方提交 106230 记录](earlier-evaluations/initial-batch/result.json)为 **0.829062 SOL，8/8**。
- **最近完整的本地 B200 实测**是作业 **1796491894**。同一 seed 在 SM 1500 MHz、显存 3996 MHz 下通过并计时全部八个 workload，CUPTI 几何平均 **4.2 µs**，本地 **0.8356 SOL**。2026-12-06 查到的官方第十名是 63515，**0.880019 SOL**，比该本地读数高 0.044419。接手时刷新门槛。[本地逐 workload 证据](preflight/b200-seed-1796491894.json) · [官方榜单](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/232/B200)
- **历史候选**中，纯 Triton 106708 为 **0.813159 SOL，8/8**，混合 RSI 变体 107848 为 **0.822578 SOL，8/8**。107412 在 batch 1 报运行错误，107827 在 batch 32 和 14521 报运行错误。源码、提交 ID 和证据索引均保留。[候选源码与结果索引](preflight/references.md) · [历史官方评测清单](current/prior/B200_CAMPAIGN.json)

## 最近运行与失败原因

- 原生运行 `rsi-fb-023_261205-214553-e263` 曾进入学生迭代 0 的启动阶段。归档时查无活动进程、完成的师生决策、新候选或待评分条目，监督器暂停该算子并等待专用 GPU 分配。
- 早期 seed 重跑遇到 Triton 启动器编译缺少 `Python.h`，共享环境修复后由作业 1796491894 全量通过确认。另有 SSH 中断及共享锁排队耗尽 Forge 的整体时限。[故障与恢复记录](preflight/live-b200.md)
- NCU 启动探针 **1796492422** 因旧快照缺少 `eval/ncu_probe.py` 返回错误。后续原生 NCU 作业 **1796493454** 成功采集 batch 7 的 `rmsnorm_split`，寄存器用量为每线程 30 个。该读数用于分析启动路径。[脱敏 NCU 指标](preflight/b200-ncu-1796493454.json)。分支已同步通用 watchdog 和 profiler 修正（`80fe732`）以及 advisory timer 校准（`fe53ad3`）。两项框架修正应用后的算子全量复测仍待执行。

## 待验证假设与接手顺序

1. **假设**，小 batch 的收益来自减少启动和归约开销。优先比较 batch 1 的普通双 CTA Triton 与原生路径，在相同条件下分别测量 PDL、cluster 和共享内存设置。batch 32 复查历史启动失败，batch 539 单独比较逐行与双行布局。
2. **假设**，大 batch 的双行 `3×512` 布局仍有降低寄存器压力的空间。stock Triton 的离线编译对历史纯 Triton 双行变体读到每线程 72 个寄存器。比较 warp 和行布局并实测访存、尾行和吞吐。[SM100 离线编译证据](preflight/106708-sm100.json)
3. 监督器放行后，先核对快照是否包含当前 probe 与交付修正，再通过共享 GPU 锁用同一卡复测 seed。恢复原生 RSI 的独立教师和学生会话，经许可的指导材料完成交接。保持原判定器与 CUPTI 协议，对新候选做同条件全量对照并重复确认。仅在独立候选达到最新门槛时，将固定 SHA 的源码交给中心 dispatcher。
