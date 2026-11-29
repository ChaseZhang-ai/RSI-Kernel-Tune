# D0.2 seed topology certificate

[MEASURED, job 1795797988] `PROBE PASS max_diff=n/a` for seed SHA-256 `e8cdfd8fd54725feb46ea6ad91cf93308ad89851a3657ba5dd1fee3ca252e44d`. The job disassembled the SM103 modules loaded by `run` and independently cross-compiled and disassembled the SM100 binaries. The smoke checked compilation, module loading, launch submission and synchronized stream completion.

## Dispatch and launch evidence

[MEASURED, job 1795797988] Each SM103 call completed one kernel on the selected stream. Each block had 128 threads and a required cluster width of one. Grid, block and cluster Y and Z dimensions were one.

| Launch order | Batch | Kernel | Grid X | Preferred cluster width | Compilation and module load |
| --- | ---: | --- | ---: | ---: | --- |
| `wl6` | 64 | `small` | 128 | — | Succeeded |
| `wl0` | 6 | `small` | 12 | 4 | Reused native module |
| `wl1` | 1 | `small` | 16 | 4 | Reused native module |
| `wl2` | 34 | `small` | 68 | 4 | Reused native module |
| `wl3` | 79 | `small` | 158 | — | Reused native module |
| `wl4` | 16,254 | `row_pair` | 8,127 | — | Reused native module |
| `wl5` | 12,383 | `row_pair` | 6,192 | — | Reused native module |
| `wl6` with unaligned pointers | 64 | `_unaligned_row` | 64 | — | Succeeded |

## Compiled order and fragment lifetimes

[MEASURED, job 1795797988] Both target binaries have the following instruction order. Each row describes the fragments carried into the next segment and how the epilogue consumes them.

| Kernel | Before first shuffle | First shuffle to first barrier | First barrier to first BF16 pack | First BF16 pack through stores |
| --- | --- | --- | --- | --- |
| `small` | Two 256-bit residual and hidden loads precede the predicated 256-bit weight load. FP32 row fragments, local square sums and output owners' weights reach the reduction. | Butterfly shuffles reduce the statistic and participating lanes write partials to shared memory. Output owners carry their FP32 row fragments and weights across the barrier. | Four vector shared reads recover the partials. The combine and reciprocal square root form the scale while row fragments and weights stay live. | FP32 normalization and weighting feed eight BF16 packs and a 256-bit store. Each consumed FP32 result retires at its pack. |
| `row_pair` | Four 256-bit input loads cover the first row and its partner, followed by one common 256-bit weight load. Both FP32 row fragments, their local square sums and the weights reach the reduction. | The two butterfly shuffle chains interleave before their shared partial writes. Both row fragments and the common weights cross the barrier. | Each row has a vector shared read, combine and reciprocal square root. Both row fragments and the common weights coexist with the partials and scales. | The valid partner packs and stores first. The first row's fragments, scale and common weights survive the partner epilogue as needed. Each row uses eight BF16 packs and a 256-bit store. |
| `_unaligned_row` | Scalar 16-bit input loads feed FP32 row fragments and local square sums. | Scalar weight loads interleave with butterfly shuffles before the shared write. The row fragment, weights and statistic partials reach the first barrier. | The first shared read feeds a warp combine, second shared write, second barrier and final shared read. The reciprocal square root follows. The row fragment and weights survive both exchanges. | FP32 normalization and weighting feed BF16 packs interleaved with scalar 16-bit stores. Each consumed FP32 result retires at its pack. |

[MEASURED, job 1795797988] Every shared statistic handoff is within the same CTA and launch. Disassembly found zero staged asynchronous copy operations, MMA pipelines or local spill instructions on either target. `cuobjdump` reported zero stack and local bytes for all binaries. The launched Triton kernel also reported zero spills.

## Register and shared-memory budgets

[MEASURED, job 1795797988] `nvdisasm` reports peak liveness in 32-bit general-purpose register words per thread. The first shuffle, first CTA barrier and first BF16 pack each start their corresponding segment. Allocated registers come from compiled resource metadata.

| Target and evidence | Kernel | Input | Warp reduction | CTA exchange and scale | Pack and store | Allocated registers per thread | Cubin shared bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SM100 compile-only | `small` | 43 | 43 | 46 | 31 | 48 | 1,088 |
| SM100 compile-only | `row_pair` | 56 | 52 | 58 | 55 | 63 | 1,056 |
| SM100 compile-only | `_unaligned_row` | 46 | 43 | 43 | 33 | 48 | 1,024 |
| SM103 launched binary | `small` | 43 | 43 | 46 | 31 | 48 | 1,088 |
| SM103 launched binary | `row_pair` | 57 | 53 | 58 | 55 | 62 | 1,056 |
| SM103 launched binary | `_unaligned_row` | 46 | 43 | 43 | 33 | 48 | 1,024 |

[MEASURED, job 1795797988] All segment peaks meet the milestone caps. SM103 launch metadata reported 64 and 32 static shared bytes for `small` and `row_pair`, respectively, and zero dynamic shared bytes for both. Triton reported 16 dynamic shared bytes on each target. There is no tensor-memory allocation or cross-kernel workspace.

[ESTIMATE] Rounding each warp's allocated registers up to a 256-register unit gives 6,144 registers per CTA for `small` and `_unaligned_row` and 8,192 for `row_pair` on both targets. The B200 register budget therefore permits up to 10, 10 and 8 resident CTAs per SM, respectively, before scheduling constraints. These bounds fit within the thread, warp, CTA and shared-memory limits even when using the larger cubin shared-memory figures plus the Triton dynamic bytes.

## Full-group correctness

[MEASURED, job 1795797749] The unchanged card evaluated all seven official workloads and reported 7/7 correctness passes. The SM100 cross-compile in job 1795797988 certifies compilation. Official B200 submission 106232 supplies the runtime evidence for the matching source hash with 7/7 timed workloads and 0.615563 SOL.
