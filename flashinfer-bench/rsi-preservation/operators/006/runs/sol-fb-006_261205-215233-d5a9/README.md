# Operator 006 first development B200 run

Forge run `sol-fb-006_261205-215233-d5a9` started on the shared B200 (compute capability 10.0), with the common remote work directory and GPU 0 lock. Job 1796479090 completed the framework's GPU environment preflight. The driver retained the frozen 29-workload harness, with the board's correctness, CUPTI timing, and integrity checks. Hardware counter profiling is disabled for this run based on Forge's NCU probe.

The first independent student turn used the native Codex backend with requested model `gpt-6.2-sol` and medium effort. It issued a memcheck diagnostic for archived result #106684's failing workload, M=11006, through Forge job 1796479318. The [student-authored memcheck probe](diagnostics/seed_m11006_memcheck.py) ran under the shared lock with GPU clocks verified at 1500 MHz SM and 3996 MHz memory. It returned `PROBE NO VERDICT`. Triton 3.5.0's `CudaUtils` failed to build `cuda_utils.c` with GCC before the warm-start kernel launched. A read-only compiler check confirmed `fatal error: Python.h: No such file or directory` for the runtime's `/usr/include/python3.12` include path. Both driver libraries, `libcuda.so` and `libcuda.so.1`, were present. The memcheck zero-error count covers a process that did not launch this kernel. GPU correctness, timing, and official evaluation remain pending.

The second independent student turn submitted job 1796479723 from probe commit `1dee0876e1b437a42b9ae33fab72ad3343884f9d`. Its [probe-only retry](diagnostics/seed_m11006_memcheck_retry.py) supplied CPython 3.12 headers inside a temporary directory and passed the GCC driver-helper build. The real B200 job reproduced the `col_stride` TypeError during kernel compilation and returned `PROBE NO VERDICT`. Both attempts stopped before the target kernel launched.

The campaign owner installed matching Python 3.12 development headers. A read-only GCC preprocessor check then succeeded, and sourcing the configured shared environment resolved `packaging`, `safetensors`, and Triton 3.5.0 from the shared virtual environment. Forge kept the active run and its queued third probe (job 1796480097, probe commit `b50b2a7ddce148ac199665a99c1fa57469e0b792`) on the same GPU lock.

The [third student probe](diagnostics/seed_m11006_memcheck_legacy.py) compiled a probe-only translation using Triton 3.5.0's tensor memory layout and warp specialization signatures. Under the shared lock, the B200 synchronized the M=11006 launch and Compute Sanitizer reported zero errors. Forge recorded `PROBE PASS max_diff=n/a`. This establishes memory-safety evidence for that translated launch only. [Job evidence](diagnostics/b200-memcheck.json)

## Compiler compatibility diagnostic

The unmodified seed fails offline SM100 lowering with the development image's Triton 3.5.0 at `TensorMemoryLayout([TM, TN], col_stride=1)` with `TypeError: TensorMemoryLayout.__init__() got an unexpected keyword argument 'col_stride'`. Substituting the old constructor exposes a second mismatch. Gluon 3.5 requires the six-argument warp specialization call and explicit tensor-memory load layouts. A scratch adapter using extra nested device functions also failed at LLVM lowering with an unexpected `ttg.num-warps` attribute.

A coordinator-only compiler probe uses the legacy API with a common runtime argument tuple, FP32 unpacked TMEM, explicit register layouts, and flattened legacy role bodies. The API pattern is also used in the repository's open operator 011 submission. The probe compiled all nine SM100 configurations with Triton 3.5.0, Triton 3.6.0, and fbtriton 3.7.1. It is separate from the student workspace and has no GPU correctness or timing evidence. The public submission and the shared software environment were untouched.

To reproduce offline, materialize the [diagnostic patch](diagnostics/legacy-compiler-probe.patch) against `current/kernel.py` into a temporary file and invoke the [metadata-only compile probe](../sol-fb-006_261205-214309-05cd/compile_launches.py) on that file and the official workload JSONL. The [compiler results](diagnostics/compatibility-compile.json) include the launch configurations, shared allocation, and TMEM columns.

## D0.1 full-workload gate

Forge recorded a REVERT for exact RSI commit `c6bc9ab1f9295e47206477d74016192aef32c9cc` because job 1796482177 exceeded its 1,980-second SSH deadline before the card printed `gpu_entry.sh`. The runner reported an absent evaluator JSON block. Numerical correctness and timing were unmeasured. The parent native run exhausted its wall budget before a teacher turn. The exact same branch and bytes were queued for a fresh locked all-workload test as job 1796491933.

On 2026-12-06 the ranked B200 v1.1 score at fifth place was 0.619785. The candidate gate requires all 29 workloads to pass and time and the local SOL estimate to meet the live cutoff. [NVIDIA B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/215/B200)

## Measured seed and top-ten cutoff

Exact retry job 1796491933 passed and timed all 29 workloads on the shared development B200 using cold-L2 CUPTI with verified 1500 MHz SM and 3996 MHz memory clocks. The geomean latency was 26.2 µs and the mean local SOL estimate was 0.4809. The candidate now serves as the measured seed for controlled comparisons. [Sanitized per-workload result](round-000/b200-gate-1796491933.json)

The current top-ten cutoff is 0.602027 SOL, leaving a 0.121127 score gap. The candidate has no official evaluation ID. Keep this exact measured seed when paired changes regress or remain within measurement noise. [NVIDIA B200 v1.1 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/215/B200)
