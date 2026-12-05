# Operator 014 assigned B200 baseline

Native Forge job 1796497338 ran the preserved seed, SHA-256 `be12ddde25ccabb249f8d2a118c24d0458d4201d071f16ba0e2029a97ec576f2`, on the assigned B200 GPU 7. The repaired runner measured the clock-locked evaluator after acquiring the campaign GPU lock. All 30 workloads passed and timed, including wl22 at 0.0173 ms. The local CUPTI geometric mean was 0.0117 ms and the local SOL estimate was 0.9685. [Per-workload evidence](b200-baseline-1796497338.json)

The baseline uses the preserved current kernel and the repaired Forge leaderboard card, with locked 1500/3996 MHz clocks and cold-L2 CUPTI timing. Reproduce with `python -m rsi_kernel_tune.submit sol-operator-014 submit --mode all --base-dir RUN_DIRECTORY` after checking the campaign gate, activating the assigned GPU and installing the frozen card. Compare future candidates under the same protocol and repeat matched measurements before attributing a gain.
