<div align="center">

# RSI-Kernel-Tune

[English](README.md) | **中文**

[![ForgeKernel paper](https://img.shields.io/badge/arXiv-2611.04998-b31b1b)](https://arxiv.org/abs/2611.04998)
[![Quick Start](https://img.shields.io/badge/Docs-快速开始-blue.svg)](#快速开始)
[![Design](https://img.shields.io/badge/Docs-设计文档-blue.svg)](docs/design/v1-launch.md)

[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)

<img src="docs/assets/figure1-self-evolution.png" width="90%" alt="自进化的两个机制：每个被接受的 kernel 成为下一轮的参照，测得的结论沉淀进知识库">

</div>

RSI-Kernel-Tune 基于 ForgeKernel 的自进化 GPU 算子优化框架，面向 NVIDIA B200 上的 FlashInfer-Bench。

## FlashInfer-Bench 成绩

Chengzhu Zhang 在 NVIDIA SOL-ExecBench v1.1 的 B200 FlashInfer-Bench 公开单算子榜上名次最靠前的五项成绩，
于 2026-12-07 核验。平均加速比以榜单计分基线为参照。

| 公开名次 | 算子 | B200 SOL | 平均加速比 | 通过的工作负载 | 提交记录 |
|---:|---|---:|---:|---:|---|
| **#34** | [013 · GQA 分页解码（8 个 KV 头）](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/222/B200) | 0.834200 | 4.78× | 48/48 | [#87744](https://research.nvidia.com/benchmarks/sol-execbench/submission/87744) |
| **#34** | [017 · GQA 变长因果预填充（8 个 KV 头）](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/226/B200) | 0.793865 | 4.37× | 21/21 | [#88917](https://research.nvidia.com/benchmarks/sol-execbench/submission/88917) |
| **#38** | [024 · RMSNorm（隐藏维度 2048）](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/233/B200) | 0.674641 | 1.68× | 7/7 | [#88977](https://research.nvidia.com/benchmarks/sol-execbench/submission/88977) |
| **#39** | [015 · GQA 分页因果预填充（8 个 KV 头）](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/224/B200) | 0.939674 | 19.39× | 38/38 | [#88914](https://research.nvidia.com/benchmarks/sol-execbench/submission/88914) |
| **#39** | [022 · RMSNorm（隐藏维度 512）](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/231/B200) | 0.627207 | 1.54× | 8/8 | [#87680](https://research.nvidia.com/benchmarks/sol-execbench/submission/87680) |

RSI-Kernel-Tune 项目的 B200 单算子评测中，**26 个算子已有 16 个**通过全部工作负载。
[评测记录](flashinfer-bench/b200-scores/README.md)和[优化归档](flashinfer-bench/rsi-preservation/README.md)收录了评测结果与算子源码。

## TODO

**RSI-Kernel-Tune v1.5** 计划：

- [ ] **Shape 聚类**：把任务的 shape 聚成若干类、按类优化，让一次运行覆盖更大范围的 shape。
- [ ] **大幅简化 harness**：精简 loop 的组成部分，缩小配置面。
- [ ] **与 [ForgeTrain](https://github.com/OpenBMB/ForgeTrain) 和 ForgeMegaKernel（进行中）合并为一个仓库**。

## 亮点

- 🔁 **自进化：永远领先参照一步。** 每个被接受的 kernel 都会成为下一轮的参照，所以每一代
  都必须超过上一代。提升低于测量噪声时停止迭代（`scripts/self_evolve.py`）。
- 🗺️ **架构优先的课程：最容易出错的决策最先定。** 最容易做错、事后改动代价最大的决策——架构
  （kernel 拆分、tile 形状、warp 分工、寄存器与共享内存预算）和编排（什么常驻、发射次序、哪段
  计算藏在哪段之下）——全部在第一个 milestone **M0** 里定下，过了 M0 的 gate 就冻结。之后的
  `M1 → Mk` 只在这个结构内调优，每个 milestone 以一组正确性、性能与机制验证线收口。当测量表明
  某个上限只有换结构才能突破时，arch agent 回头修订 M0，而不是让后面的 milestone 绕过去。
- 📚 **知识库比一次运行活得久。** 经 GPU 探针认证的硬件机制按 GPU 架构存放（`hw_kb/`），后续
  算子按需取用。

## 🤖 让 coding agent 帮你装

先 clone 本仓库，在 clone 目录里启动 Claude Code（或任何能执行命令的 coding agent），粘贴下面这段：

```text
阅读当前目录下的 README_zh.md，
在这台机器上装好 RSI-Kernel-Tune：装进虚拟环境，按我的 GPU（本机，
或我指定的 ssh 主机）写好 local.env，然后运行 `forge new tasks/rmsnorm --dry-run`，
把它打印的计划给我看。
```

## 快速开始

**环境要求。** 运行 `forge` 的机器：Linux 或 macOS、Python ≥ 3.11、git，以及
[Claude Code](https://docs.claude.com/en/docs/claude-code/overview) CLI（已登录，或设置
`ANTHROPIC_API_KEY`）；任务没有参照时还需要 tmux。GPU 机器（同一台或一台 ssh 主机）：NVIDIA
Hopper（`sm90`）或 Blackwell（`sm100`）GPU，`python3` 带 CUDA 版 PyTorch，CuTe DSL 任务还需要
`nvidia-cutlass-dsl`；建议装 Nsight Compute（`ncu`），没有它时运行只按计时推进。

**克隆即跑（最短路径）。**

```bash
git clone https://github.com/ChaseZhang-ai/RSI-Kernel-Tune.git && cd RSI-Kernel-Tune
python3 -m venv .venv && source .venv/bin/activate
pip install -e .                 # 会一并装上 torch + safetensors
cp local.env.example local.env   # 告诉它 GPU 在哪（本机或 ssh 主机）
forge --help                     # 内置命令 + 11 个扩展命令
```

[`docs/quickstart.md`](docs/quickstart.md) 是同一路径的详细版：完全不需要 GPU 的自检命令、
SOL-ExecBench 战役链路，以及目前哪些验过、哪些还没验过。

**1. 安装**

```bash
cd RSI-Kernel-Tune                   # 本仓库的 clone
python3 -m venv .venv && source .venv/bin/activate
pip install -e .                 # 同时装 torch + safetensors
pip install nvidia-cutlass-dsl   # 建议安装，见下
forge --version                  # rsi_kernel_tune 0.1.0
```

coding agent 离线工作；把 `nvidia-cutlass-dsl` 装在 RSI-Kernel-Tune 旁边，它才能读到要用的 CuTe
DSL API。

**2. 告诉它 GPU 在哪**

```bash
cp local.env.example local.env
# FK_DELIVERY=local -> 本机的 GPU（FK_GPU 指定哪一张）
# FK_DELIVERY=ssh   -> REMOTE_HOST（免密登录的 ssh 别名）和
#                      REMOTE_WORKDIR（主机上的一个目录）
```

**3. 跑示例任务**：把 PyTorch 版 RMSNorm（每次调用 9 次 kernel launch）融合成一个 Blackwell 上
的 CuTe DSL kernel（Hopper 上把 `task.toml` 里的 `arch` 改成 `"sm90"`）。

```bash
forge new tasks/rmsnorm --dry-run                       # 检查任务、打印计划
forge new tasks/rmsnorm                                 # -> .artifacts/rmsnorm_<id>
tmux new -s forge 'forge run .artifacts/rmsnorm_<id>'   # 一次运行要几个小时
forge status .artifacts/rmsnorm_<id>                    # 查看进度
forge run .artifacts/rmsnorm_<id>                       # 中断后续跑
```

运行达到目标时 `forge run` 返回 0（循环因达到目标而停，或最好 kernel 的最终确认达到目标），否则返回 2。

**预期输出。** 运行依次写判据、拿参照校准判据、测参照、蒸馏 milestone，然后迭代，直到 kernel
达到参照的 1.2 倍或预算用完。结束时生成 `.artifacts/rmsnorm_<id>/report.md`，最好的 kernel 在
`.artifacts/rmsnorm_<id>/best/kernel.py`。我们在 B200 上跑这个示例，约 1.5 小时后停在 PyTorch 参照的
**5.2 倍**：

```text
- task: rmsnorm (source mode)
- best: 77856a9d9561 -- device median 0.0307 ms, 5.2363x the reference
- kernel: best/kernel.py
```

> 启动面完整说明 → [docs/design/v1-launch.md](docs/design/v1-launch.md)

## 榜单命令：SOL-ExecBench 战役链路

扩展命令把回路变成一场榜单战役。每个命令是下面链路的一步；`forge <命令> --help`
是参考手册，这张表是地图。“需要”一列说明这一步离不开什么。

| # | 步骤 | 命令 | 做什么 | 需要 |
|---|---|---|---|---|
| 1 | 认识目标 | `forge target probe [--remote]`、`forge target check`、`forge target show`、`forge target compile-check <submission.py>` | 测开发机（GPU、锁频、软件栈、三个冒烟），与 `target/B200.json` 对照，渲染 agent 读的目标画像，并把一份候选编译到目标 GPU | `probe` 要 GPU，`compile-check` 要 `nvcc` |
| 2 | 找起点 | `forge lib build`、`find <题>`、`show <id>`、`score <题> --card …`、`baselines <题>`、`cover`、`adapt <题> --seed …`、`fetch` | 构建并查询参考库（`kernel_library/`，134 条，来源许可证均允许），用 `forge bench` 给条目打分，生成 torch 基线，把参考改写成该题的 `submission.py` | `score`/`adapt` 要 `forge bench` |
| 3 | 从现成 kernel 起步 | `forge init <op> --leaderboard … --init-kernel <文件> --prior <路径>`、`forge prior build <op>` | 用一份能工作的实现逐字节写入卡片 kernel 文件，把参考复制进卡片 `prior/`，写出运行经 `{PRIOR_PATH}` 读的 `prior.md` 清单 | — |
| 4 | 量一份候选 | `forge bench <task> --candidate <kernel.py\|solution.json>`（`compare`、`best-of` 合并读数） | 让候选走回路自己的 GPU 作业：卡片自己的秒表、自己的判据、逐 workload 的 S、冷启动；`--mode target` 只做编译检查 | `--mode dev` 要 GPU |
| 5 | 知道硬件的极限 | `forge calibrate`、`forge roofline tasks/<题> [--calibration …] [--cost-model … \| --estimate]` | 六个自检-再计时的探针实测本机峰值（走作业投递），然后把每个 workload 的 floor、瓶颈类别、标志与余量写进 `{ROOFLINE_PATH}` 上下文文件（目标机官方峰值 vs 开发机实测值） | `calibrate` 要 GPU；`--estimate` 要模型 |
| 6 | 优化 | `forge run`、`forge evolve <task> --lineages N --generations G` | 两层回路；`evolve` 同时养 N 个种群，把最好的迁移给停滞者、留一个避难所，并归档每个通过正确性的版本；`[budget]` 三个键限制 teacher 吃掉多少 run | 模型、GPU |
| 7 | 按形状特化 | `forge shapes plan <题>`、`run`、`compose`（`--also` 可并入别的导出） | 按尺寸给一张卡片的 workload 聚类，逐簇跑，跨候选逐 workload 交叉评测，合成一个按 workload 分发到最快版本的 `submission.py` | `run` 要模型/GPU |
| 8 | 攒经验 | `forge lessons harvest <run>`、`query`、`render <题> --out lessons.md`、`lint`、`stats` | 把跑完的 run 机械地提炼成 `op_kb/` 记录（保留/失败迭代、侦察判词、用量），再渲染成一份给同族下一题 teacher 读的 `{LESSONS_PATH}` | — |
| 9 | 调度整场战役 | `forge campaign targets`、`plan --pilot …`、`run`、`status`、`report`、`export <题>`、`pack --track <赛道>`、`sync`、`tools` | 从榜单快照算差距榜，逐题可续跑地驱动 `forge run`/`forge evolve`/`forge shapes`，本地/榜单比值台账，单赛道上传压缩包 | `run` 要模型/GPU，`plan --dataset` 要数据集 |
| 10 | 提交与回读 | `forge board whoami`、`submit <题> <submission.py>`、`status`、`result <id>`、`publish <id>`、`submit-collection <赛道> <zip>`、`import <campaign>` | 榜单客户端：单题提交（每天前五次即时出分）、赛道压缩包（每天 2 次、约 6 小时）、回读结果并导入 campaign 台账 | 令牌只在环境变量 `SOL_EXECBENCH_TOKEN` 里 |

每一次导出都过**完整性闸门**：`forge export` 与 campaign 的导出会拒绝带 block 级静态发现的文件
（写环境变量、隐藏状态、绝对路径、写死架构；见 `docs/integrity.md`），要求许可证/署名 banner 在场，
用新输入多种子复验（`rsi_kernel_tune.integrity.multiseed`），并拒绝超过
`rsi_kernel_tune.benchx.api.COLD_START_BUDGET_S` 的冷启动。

命令依赖的运行期机制：四个运行上下文文件（`{TARGET_PROFILE_PATH}`、`{ROOFLINE_PATH}`、`{LESSONS_PATH}`、
`{PRIOR_PATH}`）把测得的数据带进每一条提示词；吞吐治理器（`task.toml` 的 `[budget]`、账本
`governor_ledger.jsonl`、`forge status` / `report.md`）不让 teacher 把 student 挤没；agent 后端是插件
（默认 teacher = Codex、student = Codex），每个回合的 token 与花费落在 `agent_usage.jsonl`
（`report.md` 的 `## Agent usage`）。

语言：`task.toml` 接受 `cutedsl`、`cuda-sol`、`triton`；Triton 卡片用 `forge init … --language triton`
生成，`python -m rsi_kernel_tune.triton_check <kernel.py>` 是 Triton kernel 的独立目标编译检查。

## 工作原理

<div align="center">
<img src="docs/assets/figure2-architecture.png" width="90%" alt="RSI-Kernel-Tune 架构：arch agent 分析参照、写 milestone；coding agent 一次实现一行决策；gate 决定重试、重新分析或交付">
</div>

一次运行有两层循环。**内层**里 coding agent 每次实现 milestone 的一行决策，一个 GPU 作业完成
判对错、和参照同作业计时、剖析；正确性不过就回退。**外层**里，连续几轮没有新最好、决策图用尽
或卡在 gate 上时，arch agent 重新介入：给杠杆定价、跑判决探针、修订课程。交付的 kernel 可以成为
下一轮的参照，探针认证的结论进入知识库。

三个产物承载这些工作，它们之间的边界保证参照的代码不会进入 kernel：每个算子的 **milestone**
（决策、参数与契约，从不含实现体）、**硬件知识库**（与算子无关的机制，唯一含代码的产物），以及
**meta-milestone**（[`meta_milestone.md`](meta_milestone.md)，蒸馏策略）。论文术语与代码的对应：

| 论文 | 本仓库 |
|---|---|
| arch agent | *teacher*（`task.toml` 的 `[agent.teacher]`） |
| coding agent | *student*（`[agent.student]`） |
| campaign | 一次运行，`.artifacts/<op>_<id>/` |
| 知识库 | `hw_kb/cutedsl/`（CuTe DSL）、`hw_kb/cuda/`（CUDA C++） |

> 设计说明 → [docs/design/milestone-distillation.md](docs/design/milestone-distillation.md)，
> milestone 格式 → [docs/milestones-template.md](docs/milestones-template.md)

## 编写任务

`forge init <op>` 把 `tasks/_template/` 复制成 `tasks/<op>/`，里面三个文件要填：

- `description.md`：完整描述算子（签名、语义、合法输入）。teacher 只凭这个文件写正确性判据。
- `shapes.json`：要优化的 shape；每个 shape 的每个输入组都会判对错和计时。
- `task.toml`：语言（`cutedsl` 或 `cuda`）、GPU 架构、参照、目标、模型、预算。

参照决定模式：

| `[reference]` | 模式 | teacher 能看到什么 |
|---|---|---|
| `run` + `source` | `source` | 参照的源码与硬件行为 |
| 只写 `run`，或 `blackbox = true` | `blackbox` | 只有硬件行为 |
| （不写） | 生成 | 先由 `/goal` 会话写出参照 |
| 改写 `[leaderboard]` | 榜单 | 榜单的题目、判据与计时 |

和 ForgeTrain 一样，任务只写与 `global_config/` 不同的部分，`global_config/` 是所有任务合并的底层：
`models.toml` 定 `[agent]`（`backend`、`provider`、`model`、`effort`、`timeout_s`；`[agent.teacher]` /
`[agent.student]` 只改一个 agent），`loop.toml` 定 `[target]` 与 `[budget]`，`backends.toml` 列出
`provider` 不是 `native` 时可以指定的 API 端点，key 从 `local.env` 读。默认目标是 device 时间达到参照的
**唯一目标：把这个 kernel 冲到 SOL 榜第一**——没有墙钟、教师轮次这种预算（`[budget]` 默认写
0 即无上限，停的唯一条件就是达到目标）；**所有参考都开着**（参考源码、prior、KB、网络随便读、随便
复用，没有「黑盒」那一说也没有「反作弊」这一套）；**想测就提交**——`forge board submit` 没有确认框、
没有分数门限，性能不错或想在榜单上实测一下，都直接提交。**B300/B200 的差异是具象的编号**：开发机
FP4 约 1.5 倍（15 vs 10 PFLOPS）、SFU 约 2.1 倍（10.7 vs 5.0 TeraExp/s）、SM 数 148 vs 可达 160，两边
cubin 不能互跑——提交源码不能念死架构名。**默认 teacher、student 都用 Codex**（`sol6.2`，思考深度 `high`）
（`claude-opus-5-5`），任务可以再覆盖。

## 自进化

```bash
python scripts/self_evolve.py tasks/<op> [--step 1.05] [--max-gen N]
```

每一代都是一次普通的运行（`forge new`，然后 `forge run`）。一代结束时，若确认过的最好 kernel 比它的
参照快出噪声地板以上，脚本就把下一代写成新任务 `tasks/<op>-g<k>/`：同样的 `task.toml`、
`description.md` 和 `shapes.json`（以及 `inputs/`），最好的 kernel 拷进它的 `reference/`，目标设为新参照
速度的 `--step` 倍（默认 1.05）。每一代的任务自成一体，可以提交进 git、在别处重跑。只有硬件再也给不出
收益时链条才停止：某一代的提升落在噪声地板之内（噪声地板取这一代同作业确认比值的离散度，至少 1.5%），
或某一代结束时没有确认过的最好 kernel。不设 `--max-gen` 就不限代数。被提升的
kernel 带着源码，所以第一代之后的每一代都以 `source` 模式运行：teacher 读上一代的最好版本，student 读
不到。（目前只支持 CuTe DSL 任务。）

## 榜单任务

```bash
forge init rms --leaderboard flashinfer-bench --dataset <flashinfer-trace> \
    --definition <definition> --workload <workload>
forge new tasks/rms                                  # -> .artifacts/rms_<id>
forge run .artifacts/rms_<id>
forge export .artifacts/rms_<id> --out solution.json
```

任务冻结了榜单上的题目：输入、容差与计时都按榜单自己的评测代码来。
→ [docs/leaderboards.md](docs/leaderboards.md)

## 算子代码

[`kernels/`](kernels/) 收录了上游 ForgeKernel 论文的 kernel（24 个，CuTe DSL，H100 与 B200），
以及论文之后生成的一个（DeepSeek-V4.1 融合稀疏 attention prefill，CUDA C++，B200 上是 FlashMLA 的 1.10×）。
先按算子类型分类，再按算子和 GPU 分目录：

| 目录 | 算子 |
|---|---|
| [`attention/`](kernels/attention/) | attention 前向（含自进化各代）与反向、GQA 与 MLA paged decode、MLA paged prefill |
| [`sparse_attention/`](kernels/sparse_attention/) | DeepSeek 稀疏 attention（DSA）反向、score 重算与 indexer 反向；DeepSeek-V4.1 融合 prefill |
| [`linear_attention/`](kernels/linear_attention/) | Gated DeltaNet prefill 前向与反向、变长 prefill；循环式 Kimi Delta Attention prefill |
| [`gemm/`](kernels/gemm/) | 16 位稠密 GEMM、FP8 GEMM、FP8 × FP4 grouped GEMM（MoE） |
| [`conv/`](kernels/conv/) | Conv2d 权重梯度与数据梯度、Conv3d 前向 |

每个 kernel 的加速、对比对象与运行环境见 [kernels/README_zh.md](kernels/README_zh.md)。

## 实验环境

论文实验使用的 GPU 与软件如下。大部分实验用的是每种 GPU 的主镜像：

| | Hopper | Blackwell |
|---|---|---|
| GPU | NVIDIA H100 80 GB HBM3 SXM，132 个 SM（`sm_90a`） | NVIDIA B200，180 GB HBM3e，148 个 SM（`sm_100a`），1000 W，SM 最高频率 1965 MHz |
| 驱动 | 550.90.07 | 580.105.08 |
| CUDA toolkit | 12.8 | 13.1（`nvcc` 13.1.115） |
| PyTorch | 2.6.0a0（NGC 25.01） | 2.10.0+cu130 |
| CuTe DSL（`nvidia-cutlass-dsl`） | 4.4.2 | 4.4.2 |
| Nsight Compute（`ncu`） | 2025.1 | 2025.4.1 |
| cuDNN | 9.7 | 9.19.1 |

另有一部分实验用的是第二个镜像：H100 上是 CUDA 13.1、PyTorch 2.10（NGC 25.12）、CuTe DSL 4.6.1；
B200 上是 CUDA 13.0、PyTorch 2.13、CuTe DSL 4.6.2，Nsight Compute 2025.3.1。所有报告的提升都是
参照与候选在同一个 GPU 作业里计时得到的，因此比较结果不受实验所用镜像的影响。

## 仓库结构

目录结构与 ForgeTrain 一致：

```text
src/rsi_kernel_tune/     harness：CLI、任务与运行、两层循环、GPU 作业
global_config/       配置的底层：models.toml、loop.toml、backends.toml
tasks/               <op>/：task.toml、description.md、shapes.json、reference/；
                     _template/（`forge init` 复制的模板）、rmsnorm/（可直接运行）
.artifacts/          运行目录，不进 git：<op>_<id>/{run.json, ws/, report.md, best/, ...}
skills/              agent 用的工具，每个一份 SKILL.md 加脚本，每轮开始前镜像到
                     agent 工作目录的 .claude/skills/
meta/                teacher 与 student 的 prompt（meta/cuda/：CUDA C++）
hw_kb/               硬件知识库（cutedsl/、cuda/），按 GPU 架构组织
docs/                设计说明、milestone 模板、榜单、知识库收割
scripts/             agent 启动脚本、/goal 驱动、自进化
tests/               pytest 测试（只需 CPU）
kernels/             上游 kernel 示例，按算子类型分类
integrations/        claude-code/forge-start/：Claude Code 启动 skill（给用户用，不给 agent）
```

## 参与贡献

欢迎各种形式的贡献：bug 报告、功能建议、pull request、文档与翻译。提交改动前请跑测试
（`pip install pytest torch safetensors`，然后 `pytest`；不需要 GPU）。知识库条目需要一个 GPU
探针来认证，见 [docs/kb-harvest.md](docs/kb-harvest.md)。

## 局限

- **有参照时效果最好。** 只给 PyTorch 实现和一个 device 时间数字时，论文消融里测的三个算子全部
  停滞；RSI-Kernel-Tune 更擅长超过已有的实现，而不是写出第一版实现。
- **平台是估计，不是证明。** 自进化停在同作业噪声地板：说明这个循环找不到更多，不代表没有更多。
- **覆盖范围。** 四类算子、两代 NVIDIA GPU；与这些差异较大的稀疏模式和存储层次尚未测试。
- **成本。** 一次运行要数小时的 GPU 时间和前沿模型用量；agent 在 driver 写好的策略内以跳过权限
  确认的方式运行，请在专门的机器上使用。

## 引用

使用上游优化框架时，请引用 ForgeKernel 论文。

<details>
<summary>BibTeX</summary>

```bibtex
@misc{chen2026forgekernel,
  title  = {ForgeKernel: Self-Evolving Kernels Catching and Surpassing Experts and Agents},
  author = {Chen, Yaojian and Peng, Dazhi and Zheng, Yiyun and Zhu, Zhui and Xiang, Shengye
            and Li, Leshan and Li, Zhen and Deng, Xianglong and Sun, Haojun and He, Qingfeng
            and Li, Shangzhan and Shen, Yifei and Gan, Lin and Li, Yuxuan and Han, Xu
            and Liu, Zhiyuan},
  year   = {2026},
  eprint = {2611.04998},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2611.04998}
}
```

</details>

## 许可证

Apache License 2.0，见 [LICENSE](LICENSE)。榜单评测器改编了 FlashInfer-Bench 与 SOL-ExecBench
（均为 Apache-2.0）的代码，见 [NOTICE](NOTICE)。

## 致谢

RSI-Kernel-Tune 建立在 [CUTLASS 与 CuTe DSL](https://github.com/NVIDIA/cutlass)、
[Nsight Compute](https://developer.nvidia.com/nsight-compute)、
[Claude Code](https://docs.claude.com/en/docs/claude-code/overview)、
[FlashInfer-Bench](https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace) 与
[SOL-ExecBench](https://huggingface.co/datasets/nvidia/SOL-ExecBench) 之上，并以 FlashAttention、
DeepGEMM、FlashMLA、FlashInfer、cuDNN 与 cuBLAS 的专家 kernel 为对照。
