# 算子 011 研究 checkpoint

`011_gemm_n28672_k4096` · SOL-ExecBench kernel 220 · B200 v1.1 · 2026-12-08

## 已验证

- **当前基线是官方提交 107615，0.405368 SOL，43/43。** 这是归档中得分最高的完整提交，继续保留其精确源码。107868 仅把 `64 < M <= 128` 的 N tile 从 256 缩至 128，仍通过 43/43，官方得分降至 0.391982。[基线源码](kernel.py) · [官方结果](../submissions/de19cd42c6a4fc66805bf17441f133f9887ebbb7d5481f53e3d7e95631ce8eb5/result.json) · [对照和既有失败](preflight/B200_CAMPAIGN.json)
- **D0.1 是待验证候选。** 老师给出 M0 里程碑，学生实现单次启动、CTA 内完整 K 归约与 FP32 累加。其源码针对全部 43 个派发生成了 SM100 cubin。修复头文件后，B200 作业 1796482210 在 M=1、35、256、8192 完成启动与同步。[候选源码](../runs/sol-operator-011_261205-214708-0570/kernel.py) · [里程碑](../runs/sol-operator-011_261205-214708-0570/milestone.md) · [决策及验证记录](../runs/sol-operator-011_261205-214708-0570/round.json)
- **最新 B200 实测仅覆盖 M=256 的 NCU 剖析。** 作业 1796492337 的源码哈希与 D0.1 一致，SM 和显存时钟锁定在 1500/3996 MHz。8 次采样的内核活跃时间中位数为 141.360 µs，范围为 140.608–141.824 µs。每线程 82 个寄存器，每 CTA 动态共享内存 49,168 B，活跃 warp 指标中位数约 17.75%。这些是单形状剖析数据，D0.1 的完整正确性、冷 L2 CUPTI 计时和 SOL 仍待测。[脱敏 NCU 证据](../runs/sol-operator-011_261205-214708-0570/b200-ncu-1796492337.json)
- **已知运行故障。** 旧评测在首项 M=256 构建 Triton launcher 时缺少 Python 3.12 的 `Python.h`；修复后的 B200 启动测试和 NCU 剖析均成功。另一次经 SSH 等待 GPU 锁的任务在进入评测前超时。旧冻结卡缺少 `eval/ncu_probe.py`。生成器已补齐探针，后续提交将排队和执行超时分开，并单独校准用于诊断的 CUDA event 开销。[启动记录](../runs/sol-operator-011_261205-214708-0570/README.md) · [补齐 NCU 探针](https://github.com/ChaseZhang-ai/RSI-Kernel-Tune/commit/36ddccb) · [SSH watchdog](https://github.com/ChaseZhang-ai/RSI-Kernel-Tune/commit/b70fe7a) · [辅助计时校准](https://github.com/ChaseZhang-ai/RSI-Kernel-Tune/commit/96a5b3f)

## 假设与接手顺序

1. 先通过 supervisor 门控，检查旧运行是否还有可接管作业。随后用包含修复的冻结卡和共享 GPU 锁重测 107615 与 D0.1。对齐全部 43 个工作负载、输入、时钟和冷 L2 CUPTI 计时。重复测量后再判断收益，持平或回退则保留 107615。[配对规则与参考实现](preflight/references.md)
2. **待测假设**是 `128 < M <= 256` 下，相邻 M tile 复用权重块或用 SM100 CTA pair 共享权重流量，可能缓解访存等待。单点 NCU 的 scoreboard、共享内存冲突和活跃 warp 指标可以定位测试方向。先验证目标编译和实际启动，再检验完整正确性及性能。避免重复 107868 已验证回退的单独 N tile 缩窄。
3. 从 B200 v1.1 榜单重读第十名，排除 SOL Bound。最近存档门槛为 12 月 6 日的 **0.651060**（82341）。候选通过并计时全部 43 项，且本地 SOL 达到当时门槛，方可将精确源码和已推送 SHA 交由中央 dispatcher。当前无合格候选或新官方评测 ID。[NVIDIA 榜单](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/220/B200)
