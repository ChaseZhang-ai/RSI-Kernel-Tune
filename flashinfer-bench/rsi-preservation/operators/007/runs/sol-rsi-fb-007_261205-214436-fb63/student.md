**decision_id** `D0.1`

**change** Replaced the seed in `kernel.py` with a standalone diagnostic control. It keeps the positional `run(A, B, C)` entry point and calls `torch.mm(A, B.T, out=C)` for all 43 FP16-input workloads. PyTorch handles valid strides and writes directly to the caller’s destination.

**files_touched** `kernel.py`

This tests teacher hypothesis **007-R1**, that some errors originate in the official runner or timing path. Archived trial 107418 failed only at M=32. Trial 107948 failed at M=24, 32, and 72 after replacing the small-M persistent path with a single-launch Triton implementation. The same M=32 UUID recurred across both implementations, and the archive leaves the failure stage unknown.

**Validation plan**

When B200 is available, replay the unchanged seed and the control twice each in fresh processes using the frozen evaluator. Start with the three failed UUIDs and one adjacent passing workload. Prefill `C` and record the first failing stage across setup or compilation, launch and synchronization, correctness, and cold-L2 CUPTI timing. A shared timing-stage failure after successful synchronized execution and correctness would support investigating the runner. A reproducible seed-only failure before profiling would point to the seed for that workload. Then extend the control to all 43 workloads.

This turn was limited to static verification of the entry point and destination write call.
