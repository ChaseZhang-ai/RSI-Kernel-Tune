# B200 control after launcher recovery

Job `1796480023` completed the native SOL-ExecBench card on the shared B200 with the clocks read back at 1500/3996 MHz. It judged all seven workloads correctly, timed all seven with CUPTI kernel spans, and reported a 5.1 µs device geometric mean. The launcher used the shared Python environment and the run's system CUDA assembler override. The earlier run of this card, job `1796479810`, reached a missing Python.h at batch 6 before timing. The successful replay verifies the launch dependency is resolved for the control.

The source at native commit `f7e2460b2d579c065f2de0ec46813b555ec564b5` is byte-identical to the archived #106629 B200 seed. Its local readings establish a comparator for optimization. Official #106629 remains the recorded service evaluation at 0.677491 SOL. The supervisor allowed the primary run to resume after this detached baseline job drained. [Per-workload B200 readings](b200-seed-job-1796480023.json)
