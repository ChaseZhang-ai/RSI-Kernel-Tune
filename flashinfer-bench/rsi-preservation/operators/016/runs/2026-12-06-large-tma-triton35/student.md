Restored the large TMA/Gluon descriptor route in [submission.py](submission.py), starting from the byte-identical D0.1 source that scored **0.9118** on B200.

Triton 3.5 uses the descriptor route for eligible batches with `total_q >= 4096`. It uses unpacked FP32 scores and accumulators, packed BF16 probabilities, `get_tmem_32x32b_reg_layout`, and the six-argument `warp_specialize` API. Triton 3.6 retains its existing descriptor routes. The packed fallback, short kernels, DPS signature, independent strides and offsets, FP32 softmax, and base-2 LSE are preserved.

**GPU-free verification.** `py_compile` passed. Both wheels compiled all 18 SM100 shape and layout cases. Generated code showed TMA loads and TMEM-fed PV on every descriptor specialization. All three strided-Q cases selected the packed fallback on both wheels.

| Compiler | Contiguous descriptor workloads | Compile log |
|---|---|---|
| Triton 3.5.0 | 4, 5 | [JSON](compile-triton35.json) |
| Triton 3.6.0 | 4, 5, 14 | [JSON](compile-triton36.json) |

Candidate SHA-256 `148bbb63478f9aaae129450f50efcdc0c8465331f79bebb4c3bb320b3bf488d9`

**Remaining gate.** B200 runtime correctness and timing are pending, including strided and empty or fully masked ragged cases. Performance gains are hypothetical. After the active Forge hold clears, the full-card gate requires 15 correct, timed workloads with CUPTI at verified 1500/3996 MHz, lower medians for workloads 4 and 5, and at least **+0.015 full-card ΔSOL** over D0.1.
