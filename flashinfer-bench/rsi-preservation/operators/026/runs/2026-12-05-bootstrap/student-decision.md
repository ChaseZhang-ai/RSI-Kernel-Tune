Committed **decision 1** as an optional, unvalidated experiment in `bf34e7148eb199a36b71a863d51d97917043cc0b`. The seed remains its direct parent at `abc679a270af0737a611f93f0fca67601e8eca35`.

The only change adds `eviction_policy="evict_last"` to the weight load in the existing large-batch epilogue. It applies to batches 11949 and 14521 in the card while preserving load placement, the seven 1024-column segments, the four-warp CTA, activation and store cache policies, arithmetic, and the public `run` entry.

**Checks passed:** `python3 -m py_compile kernel.py` and `git diff --check`. The commit contains only `kernel.py`. No GPU run was attempted.

Once M0 passes with repeated, stable seed runs across all eight B200 workloads, compare seed and candidate SM100 PTX. Trace the weight pointer to the emitted loads for all seven segments and verify that those loads carry the evict-last qualifier. Then use separate profiles to check for greater weight reuse, no increase in activation traffic or spills, and no drop in residency. Promotion still requires full 8/8 correctness and timing, both target batches improving beyond measured seed variability, and no repeatable regression elsewhere.
