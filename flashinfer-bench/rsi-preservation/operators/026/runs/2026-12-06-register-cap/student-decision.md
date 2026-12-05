Added `maxnreg=64` to the existing four-warp `_large` launch for all batches ≥ 1024. The launch grid, seven 1024-column segments, cache policies, FP32 statistic, `1e-6` epsilon, BF16 inputs and output, epilogue, and other dispatch paths are unchanged. [candidate.py](candidate.py)

`py_compile` and `git diff --check` passed. The one-line patch is ready for the harness to commit separately. The current local commit is seed `abc679a270af0737a611f93f0fca67601e8eca35`. The candidate file’s Git blob is `8dce99f70c1d1bed425e274095974d735849f98d`.

The cap tests whether lower register allocation lets at least one additional CTA reside on each B200 SM. Before timing, compare the compiled B200 seed and candidate for register allocation, spills, and CTA residency after accounting for other launch resources. Reject if the candidate spills or the residency bound fails to increase. The 72-register measurement came from GB300.

For promotion, require repeatable reductions of at least 5% in paired B200 CUPTI medians on **both** large workloads, approximately 54.0 µs at batch 11,949 and 64.0 µs at batch 14,521. Alternate seed and candidate at locked clocks across all eight workloads. Reject on either timing miss, any correctness failure, or a reproducible regression on an untouched workload. B200 compilation, correctness, and timing remain pending.
