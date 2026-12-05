# Stock Triton 3.5 descriptor route

The controlled 0.9118 SOL seed uses the packed route on stock Triton 3.5.0. Its two longest workloads took 953.6 and 671.9 µs. The teacher proposed restoring the existing TMA producer and TMEM operand pipeline on this compiler while preserving the packed fallback and the previously working path in Triton 3.6. [Measured baseline](../rsi-fb-016_261205-220932-5a6a/README.md) · [Teacher guidance](teacher.md)

The independent student adapted the TMEM layout and warp-specialization interfaces. Stock 3.5 emitted 18/18 SM100 binaries, selecting the descriptor route for the two large contiguous cases and using the packed route on strided cases and the medium case. Stock 3.6 also compiled 18/18. Both 3.5 large descriptor binaries use 164,156 bytes of shared memory. Reproduce by passing `submission.py` and the frozen problem JSON to the existing specialization compiler probe under each Triton wheel. [Student decision](student.md) · [Compiler probe](../2026-12-05-b200-bootstrap/compile_specializations.py) · [Triton 3.5 results](compile-triton35.json) · [Triton 3.6 results](compile-triton36.json)

Full-card B200 correctness and device timing are pending. The dispatcher threshold is the live tenth ranked B200 v1.1 entry, currently 0.943486 SOL. The controlled performance comparison uses the unchanged 15 workloads, clocks and CUPTI protocol of the D0.1 seed.

## First controlled B200 reading

Forge job `1796493845` passed and timed 15/15 workloads at **0.9183 local SOL** (+0.0065 versus D0.1) and 8.6 µs geometric-mean kernel latency. The two affected workloads improved from 953.6 to 696.3 µs and from 671.9 to 488.4 µs. The short routes remained unchanged in source. The measured gain is below the teacher’s +0.015 screening target for this decision and the aggregate remains below the top-ten cutoff. A second full-card run on the same bytes is required to establish reproducibility. [Exact B200 evidence](b200-result.json)

## Repeat and seed decision

The byte-identical descriptor candidate repeated at **0.9184 local SOL** with 15/15 workloads passing and timed, against **0.9116** for the retimed, execution-equivalent D0.1 control. The long medians repeated at 696.4 and 488.3 µs, compared with 953.7 and 671.8 µs in the retimed control. The first and repeat readings both support a gain well above the observed control variation. This candidate is the preferred measured development seed. Its 0.9183–0.9184 local range remains below the 0.943486 top-ten cutoff, so there is no dispatcher entry. [Repeat and control](b200-repeat.json)
