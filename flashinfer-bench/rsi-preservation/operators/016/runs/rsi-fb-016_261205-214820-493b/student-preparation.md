**Student decision:** Keep the eligibility repair as the portability candidate and defer the two-stage `_packed` variant.

I changed only `kernel.py`. It probes `TensorMemoryLayout` once on the host using `col_stride=1`, the keyword the descriptor kernel requires. If the probe fails, the existing dispatch sends large inputs to `_packed` and preserves the short routes. The exact `run` signature and all kernel, launch, and numerical code are unchanged.

`py_compile` passed. This checks Python syntax and bytecode generation only. The teacher’s prior descriptor-bypass experiment emitted 18/18 cubins. This edit has no fresh Triton compile results, and B200 runtime correctness, latency, and board score remain unverified.
