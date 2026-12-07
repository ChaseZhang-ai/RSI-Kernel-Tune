# FlashInfer 003 B200 研究 checkpoint

归档于 2026-12-08。算子 `003_fused_add_rmsnorm_h7168`，SOL kernel 212。RSI 已完成轮次 0–4，停在第 5 轮 packed FP32 探针之后。第 5 轮只留下探针源码和结果。归档时的最近一次运行记录显示队列已排空，待分配专用 GPU。尚无已暂存的官方候选。 [原生 RSI 轮次记录](runs/sol-rsi-fb-003_261205-215245-9ff8/README.md) · [第 5 轮交接状态](runs/sol-rsi-fb-003_261205-215245-9ff8/student/paired-fp32-probe.json)

## 实测

| 版本 | B200 SOL | 覆盖 | 结论与可复现材料 |
| --- | ---: | ---: | --- |
| 当前保留版本 #106583 | 官方 **0.678822**；本地三次 **0.6807–0.6812** | 8/8 | 三次同卡 CUPTI 设备时延几何均值均为 7.6 µs。 [源码](current/kernel.py) · [官方归档](current/official-feedback.json) · [同卡对照](runs/sol-rsi-fb-003_261205-215245-9ff8/seed-baseline-gpu7.json) |
| 单次 launch Triton，`fc26d7d` | 本地 0.6510 | 8/8 | 原开发卡对照上八项均退步，设备时延几何均值 8.3 µs。 [源码](commits/fc26d7db2a087a9d79527ca3190beb9b0410ac52/kernel.py) · [评测](runs/sol-rsi-fb-003_261205-215245-9ff8/student/b200-result-000.json) |
| 256-bit 访存，`27a1aea` | 本地 0.6453 | 8/8 | 三个整行工作负载均慢于上一候选。对 `triton.knobs.nvidia.ptxas` 的赋值触发导出完整性拦截。 [源码](commits/27a1aea4b16e7d956423bc06e201f8c4e5a2f252/kernel.py) · [评测与导出检查](runs/sol-rsi-fb-003_261205-215245-9ff8/student/wide-candidate-002.json) |
| 整行 L1 `evict_last`，`aabcdef` | 本地 0.6416 | 8/8 | 探针确认了指令生成，完整候选八项均低于同卡保留版本，且继承导出拦截。与保留版本的对照衡量的是完整候选。 [源码](commits/aabcdefe14cea25d4208bd336089fbe5dd1da590/kernel.py) · [评测与探针](runs/sol-rsi-fb-003_261205-215245-9ff8/student/cache-candidate-003.json) |

- 历史官方 #106685 只跑通 7/8，batch 32 为运行时错误。#107665 在 batch 32 和 18 遇到运行时错误。当前最强版本仍为 #106583。归档中的前十门槛为 **0.734967**，取自 2026-12-06 的 B200 v1.1 榜单快照。 [官方反馈](current/official-feedback.json)
- M0 的三形状对照中，把条带权重加载延后到归约之后，合并吞吐下降 4.88%；提前加载整行下半部分权重的边际效果为 0.00%。M0 stall 归档遇到压缩 NCU 报告格式不兼容，旧全量作业的辅助计时检查报参数错误。历史主 CUPTI 计时已完成，后续框架提交修订了报告兼容和辅助计时，算子证据以原作业为准。 [M0 对照](runs/sol-rsi-fb-003_261205-215245-9ff8/student/m0-lever-pricing.json) · [诊断记录](runs/sol-rsi-fb-003_261205-215245-9ff8/README.md)
- 第 5 轮探针 `e4b13d5` 在 B200 上零误差，生成 `FADD2`、`FFMA2`、`FMUL2`，每线程 24 个寄存器，零溢出。实测范围是指令生成和探针正确性。 [探针源码](runs/sol-rsi-fb-003_261205-215245-9ff8/workspace/notes/paired_fp32.py) · [作业 1796494230](runs/sol-rsi-fb-003_261205-215245-9ff8/student/paired-fp32-probe.json)

## 待验证与接手顺序

1. 获得健康专用 B200 并确认调度许可后，按任务卡恢复独立 teacher/student 会话。用当前保留源码在同一设备重放，固定八个 workload UUID、1500/3996 MHz、冷 L2 和 CUPTI 计时。 [任务](current/task.toml) · [准备与对照协议](current/bootstrap.md)
2. **假设** 按 D2.1 在可导出的整行路径上单独比较标量 FP32 与打包运算，固定布局、访存宽度和缓存策略。保留版本已有打包指令，预期增益必须来自不同的指令调度或活跃区间。先看 batch 539、11949、14521 的实测变化，再按 D2.2 检查寄存器和归约到写回的活跃区间。 [教师里程碑](runs/sol-rsi-fb-003_261205-215245-9ff8/teacher-milestone-m0-audit.md)
3. 对有潜力的独立候选复测全八项正确性与设备时延，并检查 SM100 和导出完整性。候选重复胜过保留版本且达到刷新后的前十门槛后，交由中央评测提交。 [B200 榜单](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/212/B200)
