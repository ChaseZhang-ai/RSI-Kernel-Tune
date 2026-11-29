# D0.1 B200 compile-only replay

Verified the control and archived source SHA-256 values against `prior/B200_CAMPAIGN.json`. Verified each archived package declares one Triton source at `kernel.py`, with the `run` entry, destination passing, and embedded source bytes matching `submission.py`.

Built in three fresh CPU processes with Python 3.12.3, PyTorch 2.10.0+cu130, Triton 3.6.0, Triton Blackwell ptxas 12.9, and native NVRTC 12.9. The control was built with its actual `sm_100` NVRTC flag. Triton was built for CC 10.0 with four BF16 pointers, 16-byte Triton pointer specialization when aligned, and the dispatch constants in the table.

| Official trial | Compile-only specialization | Warps | Stages | Registers per thread | Static + dynamic shared bytes per CTA | Zero stack and local bytes | Register-limited resident CTAs |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| 106240 | Native `quartile_rows`, width 4096, four slices | 8 | native | 40 | 1056 + 0 | yes | 6 |
| 106240 | Native `half_rows`, width 4096, two slices | 8 | native | 40 | 1056 + 0 | yes | 6 |
| 106240 | Native `streaming_rows`, width 4096, one slice | 4 | native | 62 | 1040 + 0 | yes | 8 |
| 106240 | Triton `_strided_row`, stride 2 for columns and weight, row stride 8192 | 4 | 3 | 80 | 1024 + 16 | yes | 6 |
| 106240 | Triton `_strided_row`, unit column and weight strides, row stride 4096, unaligned | 4 | 3 | 80 | 1024 + 16 | yes | 6 |
| 107844 | Triton `_dense_rows`, width 4096, one row per CTA, runtime batch i32 | 4 | 1 | 62 | 1040 + 0 | yes | 8 |
| 107464 | Triton `quartile_rows`, block 4096, four slices | 8 | 1 | 31 | 1056 + 0 | yes | 8 |

Registers, stack, local and static shared memory are from CUDA binary resource metadata. Dynamic shared memory is from Triton compile metadata. Residency estimates use 65,536 registers per SM with per-warp register allocations rounded to 256 registers. All specializations assembled for B200 within the resource ceilings. The GPU launch and official runtime failure stages are pending.
