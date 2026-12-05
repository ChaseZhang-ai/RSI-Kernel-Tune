# Student smoke retry 3a23111

The latest retained smoke commit kept the exact candidate kernel from fda2f9f and revised its diagnostic. The first two retry jobs timed out while waiting for the shared lock. In job 1796484406, the B200 launched and synchronized all 43 shapes at the requested clocks. The split-cancellation diagnostic recovered 2048.5 and -2047.75 in the partial planes and wrote 0.75 to the destination.

The three-shape Kineto CUPTI probe recorded both kernels at M=70 and the single-row kernel at M=1. It recorded an empty activity list at M=2053 even though the launch smoke completed for that shape. The frozen SOL evaluator is the authority for full-workload correctness and timing. [Sanitized job results](results.json) · [Exact diagnostic](notes/m0_smoke.py)

The campaign switched to a top-five endpoint. The live fifth score at the December 6 check was 0.692971 SOL, from Arcane Phoenix. [NVIDIA leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/217/B200)
