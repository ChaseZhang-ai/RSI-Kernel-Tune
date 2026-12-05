# Operator 019 initial B200 bring-up

Native RSI run `rsi-fb-019_261205-215224-fb8d` ran against the shared Nebius B200 via the repository's SSH runner and GPU 0 lock. Forge reported locked graphics and memory clocks of 1500/3996 MHz, PyTorch 2.9.0 with CUDA 13.0, and CUPTI Python available. The input kernel was the exact 107558 seed (SHA-256 `c18c0fe162bb24f1da478c2b351a623b9fe3983f6514824e119b34804eeed0c0`). Its initial native workspace commit was `3ea1962067f1d9f65e16be41d34234b2dbfcdb79`. The launch used coordinator commit `fc8cf17f1170eae0fd71187c88331814d64d0dca`.

| Job | Result |
| --- | --- |
| `1796479078` | The GPU runner entered the card and held the requested clocks. The NCU capability probe exited 2 because the generated card omitted `eval/ncu_probe.py`. |
| `1796479172` | The job preflight reached workload loading. `safetensors.torch` failed at `from packaging.version import Version` with `ModuleNotFoundError: No module named 'packaging'`. A direct read-only import check confirmed the shared Python environment lacked the dependency. |

The first independent student session returned `EXHAUSTED` because `milestone.md` was missing and it had no approved decision to execute. It left the seed byte-identical. The native recovery path then diagnosed G1 at M0 and invoked the teacher separately. The teacher authored schema-valid decisions `D0.1` (live request and page mapping) and `D0.2` (query-stationary fused prefill), with remapped pages and a perturbed visible CKV row as correctness controls. A distinct student session started from the resulting milestone. The preflight produced no kernel correctness, latency, or official evaluation. [Teacher milestone](milestone.md)

The card's stock NCU probe has been restored in the local task for the next snapshot. Native run `rsi-fb-019_261205-220529-8253` declares a source-mode oracle in its teacher-only context so the teacher can distil the initial milestone before student construction. The remote dependency was reported for a coordinated fix.

The local board-runtime, workload-timing and correctness-monitor suites passed 104 tests. The archived portable source also produced all 24 SM100 cubins under upstream Triton 3.5.0, using the compiler replay and the 38 official workload shapes. These compiler results support using the archived portable route as a fallback if upstream Triton rejects the seed's wide tiles. [Portable compiler replay](sm100-portable-triton-3.5.0.jsonl)
