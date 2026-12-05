# Operator 019 initial B200 bring-up

Native RSI run `rsi-fb-019_261205-215224-fb8d` ran against the shared Nebius B200 via the repository's SSH runner and GPU 0 lock. Forge reported locked graphics and memory clocks of 1500/3996 MHz, PyTorch 2.9.0 with CUDA 13.0, and CUPTI Python available. The input kernel was the exact 107558 seed (SHA-256 `c18c0fe162bb24f1da478c2b351a623b9fe3983f6514824e119b34804eeed0c0`). Its initial native workspace commit was `3ea1962067f1d9f65e16be41d34234b2dbfcdb79`. The launch used coordinator commit `fc8cf17f1170eae0fd71187c88331814d64d0dca`.

| Job | Result |
| --- | --- |
| `1796479078` | The GPU runner entered the card and held the requested clocks. The NCU capability probe exited 2 because the generated card omitted `eval/ncu_probe.py`. |
| `1796479172` | The job preflight reached workload loading. `safetensors.torch` failed at `from packaging.version import Version` with `ModuleNotFoundError: No module named 'packaging'`. A direct read-only import check confirmed the shared Python environment lacked the dependency. |

The first independent student session returned `EXHAUSTED` because `milestone.md` was missing and it had no approved decision to execute. It left the seed byte-identical. The native recovery path then diagnosed G1 at M0 and invoked the teacher separately. The teacher authored schema-valid decisions `D0.1` (live request and page mapping) and `D0.2` (query-stationary fused prefill), with remapped pages and a perturbed visible CKV row as correctness controls. A distinct student session started from the resulting milestone. The preflight produced no kernel correctness, latency, or official evaluation. [Teacher milestone](milestone.md)

The card's stock NCU probe has been restored in the local task for the next snapshot. Native run `rsi-fb-019_261205-220529-8253` declares a source-mode oracle in its teacher-only context so the teacher can distil the initial milestone before student construction. The remote dependency was reported for a coordinated fix.

The local board-runtime, workload-timing and correctness-monitor suites passed 104 tests. The archived portable source also produced all 24 SM100 cubins under upstream Triton 3.5.0, using the compiler replay and the 38 official workload shapes. These compiler results support using the archived portable route as a fallback if upstream Triton rejects the seed's wide tiles. [Portable compiler replay](sm100-portable-triton-3.5.0.jsonl)

## First student decision bundle

The student bundled `D0.1+D0.2` in workspace commit `60920e0373b4c93b0f444088caf2f44c69d79b01`. Its kernel maps the query token to a request from live `qo_indptr`, computes that token's causal KV extent, and uses one CTA per token across all 16 heads. The fused stream uses FP32 score, softmax and value accumulation. The checked-in candidate has SHA-256 `0ad706f676dc75fea8219ef0682c18e75b82fe45d4cbabceba038ecc3898aba3`. The candidate passed static DPS signature and board-file validation. All seven dispatch specializations across the 38 problem shapes produced SM100 cubins with upstream Triton 3.5.0 and fbtriton 3.7.1. [Exact student source](kernel-60920e0.py) · [Upstream compiler replay](60920e0-sm100-triton-3.5.0.jsonl) · [fbtriton replay](60920e0-sm100-fbtriton-3.7.1.jsonl)

Forge delivered job `1796479835` in `all` mode through the shared GPU lock. It exited 1 during safetensors workload loading with the same missing `packaging` dependency, before the candidate ran. The CPU Triton interpreter was also unsuitable for this candidate's BF16 arithmetic checks. A control 16×16 BF16 dot of all ones produced `4228120576` per output instead of `16`. The B200 correctness verdict and performance measurement are pending. The candidate remains outside the official evaluation queue.

## B200 retry and short-workload profile

After the campaign owner installed `packaging` 26.4 and the matching Python 3.12 headers, the shared interpreter imported `safetensors.torch` and both previously queued NCU jobs completed. They profiled the first frozen workload, `wl0` (33 queries, 34 referenced pages), at the same 1500/3996 MHz B200 clocks under PyTorch 2.9.0+cu130 and Triton 3.5.0. Eight kernel activities per trial gave these medians. NCU counter activity is diagnostic and differs from the board's cold-L2 CUPTI timing protocol.

| Exact source | NCU job | Kernel | GPU active time | Registers/thread | Dynamic shared bytes/CTA | Active warps |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 107558 warmstart | 1796479994 | `_prefill` | 9.568 µs | 158 | 149,504 | 1.855% |
| Student 60920e0 | 1796480045 | `_attention` | 12.496 µs | 214 | 83,968 | 0.720% |

The first student kernel increased `wl0` NCU active time by 30.6% and reduced shared memory use. Test whether the fused path's register pressure and extra key iteration account for the regression before extending it to short workloads. The directed full card run for the exact `60920e0` commit was requeued as job `1796480637` after the old profiling jobs drained and the campaign gate opened.

Four auxiliary CPU interpreter cases passed both outputs after adding BF16 bit decoding to the interpreter's NumPy dot function. They exercised positive, negative and zero scales, an empty request, fully masked queries, and changed indptr and page values at unchanged addresses. The candidate source and frozen reference stayed byte-identical. Reproduce with Torch, upstream Triton 3.5.0, NumPy 2.2.6 and `TRITON_INTERPRET=1`, passing `kernel-60920e0.py` and the generated card's `eval/leaderboard/problem.json` to the diagnostic script. [CPU diagnostic](check_cpu_diagnostic.py)

The full-card retry reached the GPU after about 30 minutes in the shared queue. It recorded 26/38 correctness passes and 25/38 CUPTI timings before the Forge SSH runner hit its 1,980 s deadline, which counted both the queue wait and execution. The tested workloads had no reported numerical failures. The result therefore has no full-correctness verdict or official SOL score. Holding the 25 observed timings fixed, even assigning zero latency to the remaining 13 workloads bounds the local card score to 0.96841 after allowing for printed-score rounding. This independently rules out that measured schedule as a useful official submission candidate. Its slow `wl21` and `wl24` readings were 39.3 µs and 1,694.8 µs, respectively. [Sanitized partial card result](1796480637-evidence.json)

The next native run `rsi-fb-019_261205-220529-8253` resumed after the campaign gate reopened and all prior jobs drained. Its local submission watchdog was raised to 3,600 s to accommodate the shared wait and evaluation. The board workload set, correctness rules and CUPTI timing protocol are the same.
