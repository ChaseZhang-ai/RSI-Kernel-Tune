# Operator 016 first native Nebius B200 run

The native task snapshot is `rsi-fb-016_261205-214820-493b`, from `aeccbbaf069f290c1906d6b77933ece570bd1dd5`. SSH verified an NVIDIA B200 with compute capability 10.0. Forge submitted its initial `ncu` preflight as job `1796479076` under the shared GPU 0 lock. The job recorded PyTorch 2.9.0+cu130, an importable CUPTI binding, and a verified 1500 MHz SM / 3996 MHz memory clock lock.

The initial NCU probe exited 2 because the generated leaderboard card lacked `eval/ncu_probe.py`. The same repository-provided capability probe is now bundled in the source task for subsequent snapshots. The first run proceeded through the native no-NCU path. Reference inputs, correctness, and timing use the original leaderboard implementation.

The frozen seed was also compiled offline against stock Triton 3.5.0 for SM100 using the [existing specialization probe](../2026-12-05-b200-bootstrap/compile_specializations.py). Fifteen of 18 shape-and-layout cases emitted cubins. Contiguous workloads 4, 5, and 14 all failed the long Gluon path with `TensorMemoryLayout.__init__() got an unexpected keyword argument 'col_stride'`. The strided long layouts used the packed Triton route and compiled. This offline result motivates checking toolkit compatibility on the assigned run before ranking any performance change. [Compiler output](seed-sm100-triton35.json)
