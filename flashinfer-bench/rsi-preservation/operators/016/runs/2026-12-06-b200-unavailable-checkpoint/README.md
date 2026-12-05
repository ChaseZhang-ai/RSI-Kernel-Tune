# Operator 016 GPU availability checkpoint

The supervisor closed the gate because assigned B200 GPU 0 was unavailable. The last profiler job reported a missing NCU PM section, retried without PM sections, and its SSH connection closed with exit 255. There were zero live GPU jobs at checkpoint. The native driver and active model sessions were stopped. [Checkpoint record](checkpoint.json)

Job 1796499578 restored the exact causal-width seed after the native inline-HMMA regression. All 15 workloads passed and timed again at 0.9204 local SOL. The repaired control range stays **0.9204–0.9206** versus the public **0.943486** top-ten cutoff. The dispatcher has zero staged candidates for this operator. [Restored-seed result](control-1796499578.json) · [Native inline-HMMA regression](../2026-12-06-repaired-evaluator/native-d1.1/README.md) · [Leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/225/B200)

The work in `guard/` and `parent/` is a development checkpoint. The guarded eight-query route has offline dispatch checks and a masked nonfinite concern. The parent-bound draft retains the original 16-query tile's key-block visits in both eight-query halves. Its reproducible offline checks and B200 admission remain pending. [Layout-guard guidance](guard/teacher.md) · [Parent-bound guidance](parent/teacher.md)
