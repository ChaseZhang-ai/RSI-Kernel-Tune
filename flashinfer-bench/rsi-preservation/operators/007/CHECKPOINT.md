# FlashInfer 007 研究续接记录

截至 2026-12-08，`007_gemm_n4096_k4096`（SOL kernel 216）处于暂停状态，等待分配健康的独占 GPU。当前原生 RSI 轨迹尚无完整评测记录，中央提交队列也没有此算子的候选。活动实验仍是 D0.1 兼容性验证。现有公开提交入口、历史结果和分支上的评测工具改动均已保留。

## 已实测或复现

- **官方历史评测。** `#107418` 在 B200 上取得 42/43 个有效计时，M=32 报 `RUNTIME_ERROR`。`#107948` 取得 40/43，M=24、32、72 报错。旧版官方 fbtriton 下 M=32 报错的具体原因仍未知。当前目标仍是 B200 v1.1 前十。12 月 6 日记录的第十名是 `#46710`，SOL 为 **0.577718**，接手时应重新查询。 [历史来源](current/prior/B200_CAMPAIGN.json) · [当日阈值记录](runs/sol-rsi-fb-007_261205-220830-51d1/top-ten.md) · [NVIDIA 排行榜](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/216/B200)
- **锁频 B200 诊断。** 在 1500/3996 MHz 下，PyTorch DPS 对照通过 4/4 个选定负载，冷 L2 CUPTI 为 12.5–13.5 µs。配对诊断 `1796480285` 中，原始种子在 stock Triton 3.5 的 `TensorMemoryLayout(..., col_stride=1)` 处 10/10 次编译失败，对照的 10/10 次诊断通过。随后已结束的 NCU 作业 `1796493287` 复现同一编译错误。外层作业状态为 `Succeeded`，但 NCU 应用退出码为 1，因此没有 profile、算子正确性结论或计时。另一次对照复测触发包含锁等待的 runner 截止时间，缺少完整判定。 [对照记录](runs/sol-rsi-fb-007_261205-220830-51d1/control-subset.md) · [配对数据](runs/sol-rsi-fb-007_261205-220830-51d1/d01-seed-replay.csv) · [诊断源码](runs/sol-rsi-fb-007_261205-220830-51d1/notes/d01_seed_replay.py)
- **候选与离线编译。** 兼容性候选 `8b233ddfdb7eec658dd7434b91e60e86cebf1a2d58b5c49f6257da49b6a78d71` 在 stock Triton 3.5、3.6 和 fbtriton 3.7.1 上分别生成了 17 个 SM100 特化，覆盖 43 个负载的分派和一个 strided fallback。失败初稿可由候选应用归档补丁精确重建，SHA-256 为 `e5b2d65928acb2e753e3fd3388d0a962112919fbbffe85c785906ac104b9faec`。初稿的 `unpacked=False` 使 stock 3.5 拒绝 FP32 TMEM 分配。特化编译和二进制资源检查属于离线证据，兼容性候选尚待全负载 GPU 校验。 [兼容性候选](runs/sol-rsi-fb-007_261205-220830-51d1/stock35_compat_probe.py) · [失败初稿补丁](runs/sol-rsi-fb-007_261205-220830-51d1/stock35-failed-draft.patch) · [编译复现说明](runs/sol-rsi-fb-007_261205-220830-51d1/compatibility.md) · [PyTorch 对照源码](runs/sol-rsi-fb-007_261205-214436-fb63/control.py)

## 待验证假设与接手顺序

1. 等协调方分配可用的独占 GPU，且 supervisor 放行后，再通过原生 RSI 恢复 `sol-rsi-fb-007_261205-220830-51d1` 的 D0.1。先对兼容候选的 M=24、32、72、80 做同步启动与正确性冒烟检查，再验证完整 43/43 正确性和锁频冷 L2 CUPTI。核对 runner 和计时器版本，确保比较双方采用同一设备、时钟、负载和计时协议。当前分支已有 `b004154` 的 watchdog 修复和 `0ba75fe` 的 advisory 计时校准，advisory 样本不能作为提交证据。 [RSI 里程碑](runs/sol-rsi-fb-007_261205-220830-51d1/milestone.md)
2. 建立完整基线后，检验大 M 的两级流水、一个累加器槽和 128 寄存器上限是否能让第二个 CTA 实际驻留并改善时延。两种编译器均确认静态资源上限为 2 CTA/SM，且 stack/local bytes 为零，但实际驻留和性能未测。M=8192 的两 warp 配置在两种编译器上均被拒绝。中小 M 的输出 tile 宽度和 K 分区数仍是待测假设。 [大 M 编译矩阵与复现](runs/sol-rsi-fb-007_261205-220830-51d1/large-compatibility.md) · [教师指导](runs/sol-rsi-fb-007_261205-220830-51d1/top-five-teacher.md)
3. 用同协议复测与当前最佳完整基线的差异，保留超过重复测量噪声的改进。只有独立提交源码达到 43/43 正确、43/43 CUPTI 计时且本地完整 SOL 达到实时第十名门槛，才把已推送的精确源码交给中央提交器。官方评分和本地计时分别记录。
