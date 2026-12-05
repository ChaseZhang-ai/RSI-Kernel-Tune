# Nebius native RSI startup

The restored leaderboard card reached the shared B200 under Forge's GPU 0
lock. The job read verified board clocks (1500 MHz SM, 3996 MHz memory),
CUDA PyTorch 2.9.0+cu130 and CUPTI availability. With the exact 107615
seed, Forge's NCU job reached Triton's driver bootstrap, where GCC failed
to build `cuda_utils.c` with `fatal error: Python.h: No such file or directory`.
The B200 environment needs the Python 3.12 headers used by its interpreter.
The SSH route, CUDA tensor smoke, and the locked clocks each succeeded.

The first native run, `sol-operator-011_261205-214708-0570`, invoked the
student through the Codex backend. The student reported that the milestone
was missing and ended its turn without edits. The native driver had no
configured distillation source, so it had skipped the initial teacher
distillation. The driver then called the teacher to diagnose the exhausted
inner loop. The startup attempt produced no new official evaluation.

The follow-up run, `sol-operator-011_261205-220355-2051`, selects a
source-mode teacher in its generated task. To reproduce this from the
numbered clone, append the following keys to the existing `[loop]` table
in the generated card's `loop.toml.example` before `forge new`:

```toml
oracle_mode = "source"
oracle = [
  "/home/zcz/solBench/11/flashinfer-bench/011_gemm_n28672_k4096/submission.py",
  "/home/zcz/solBench/11/flashinfer-bench/rsi-preservation/operators/011/current/preflight/references.md",
]
recon_op = ""
```

The teacher studies the earlier track source as architectural context.
The untouched board baseline numbers remain the timing gate. Forge registers
the oracle paths as student-denied sources. The independently produced
milestone is the channel for implementation guidance. Both roles use
`gpt-6.2-sol` at medium effort. The seed, workload definitions,
correctness criteria, CUPTI timing, and clock gate come from the same card.
