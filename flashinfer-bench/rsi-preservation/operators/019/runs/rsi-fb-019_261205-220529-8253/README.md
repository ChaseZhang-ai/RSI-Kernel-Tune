# Operator 019 source-mode RSI follow-up

Native run `rsi-fb-019_261205-220529-8253` starts from exact official 107558 source, SHA-256 `c18c0fe162bb24f1da478c2b351a623b9fe3983f6514824e119b34804eeed0c0`, with 38 frozen workloads. Both roles use independent Codex sessions at `gpt-6.2-sol` medium. The teacher received the operator reference review, archived 107558 seed, measured profile comparison and the incomplete 60920e0 card result. Its published reference for distillation is the B200 v1.1 scoring-baseline geomean of 1.9569179874062397 ms, derived from all 38 official T_b rows. This declared value has no same-job baseline samples.

Native preflight succeeded in jobs `1796479538`, `1796479781` and `1796479994`. The repeated capability probe `1796482690` also completed, after the shared `packaging` fix. The coordinator reused the validated preflight for this unchanged run rather than issuing duplicate GPU work. The local runner watchdog is set to 3,600 s to account for the queue, leaving the frozen evaluator and its scoring clock in place. The resumed native backend checks the campaign supervisor gate before every teacher and student session. The student session waited for the detached repeated probe if that job was still in flight.

The separate teacher authored eight decisions. D0.1–D0.6 preserve the split and merge contract, FP32 online statistics, live page loading, short and long dispatch, and the wide feature-major accumulation path. D1.1 proposes measuring staging depth and D1.2 proposes measuring the split-KV producer-plus-merge span across partition counts. The native schema gate accepted the milestone with zero violations. The independent student session started from that milestone. The milestone SHA-256 is `cf829fb6462a519bd64c3d6b290ffb8cd3f4ab13d6f153d5c499b227baecc4ac`. [Exact teacher guidance](milestone.md)

## First student probe and SM100 compiler screen

Student probe commit `fce44d1da6f8a602907e12f34f782dbabd0b8be2` carries a standalone DPS candidate with SHA-256 `5b7eb02cadec07c586f58e668027a3329469cc9b42e884446a24947c6fe821e8`. The student preserved scalar, tiled, wide and split-KV branches, splitting the live key tiles across producer partitions and merging FP32 partials in base-two log space. Job `1796484784` runs the student's split-handoff test through Forge. It covers repeated and changed page IDs, empty ranges, scratch overwrite, and both outputs. [Exact probe source](mla_split_handoff.py) · [Exact kernel source](kernel-fce44d1.py)

The coordinator replayed the launch specializations against the same 38 official workload shapes. The exact draft's 26 specializations compiled under fbtriton 3.7.1. Under upstream Triton 3.5.0, its ten wide two-stage specializations failed at `ttng.wait_barrier` with an invalid barrier descriptor. Independent compile-only controls changed only the `_LAUNCH` entry keyed by `("wide", 0)` in a local copy of the draft.

| Wide route `(rows, keys, warps, stages)` | Upstream Triton 3.5.0 | Wide shared bytes per CTA |
| --- | --- | ---: |
| `(64, 64, 8, 2)` exact draft | 16/26 compiled | unavailable |
| `(64, 64, 8, 1)` | 26/26 compiled | 147,712 |
| `(64, 32, 8, 1)` | 26/26 compiled | 110,848 |
| `(32, 32, 4, 2)` | All captured specializations compiled | 75,776 for the wide route |

Reproduce with the archived [`check_sm100.py`](../2026-12-05-bootstrap/check_sm100.py) and the official `workload.jsonl`. The same-width one-stage control isolates the pipeline option and restores code generation on the shared compiler. These controls have compiler evidence only. They require their own GPU correctness and timing.

Job `1796484784` passed both split-handoff predicates on the shared B200 at 1500/3996 MHz using Triton 3.5.0. The maximum finite error versus the student probe's FP64 reference was `0.00095339163`, and its empty-partition sentinels matched. The native RSI driver recorded `2/2 PASS`. The same auxiliary probe under the CPU interpreter with BF16 dot decoding also passed, with maximum finite error `0.00091989352`. These are split-path mechanism checks. The full frozen card verdict and CUPTI timing for this draft remain pending.

The student subsequently committed `D0.1+D0.2+D0.3+D0.4+D0.5+D0.6` as `bc48fd8d3a5a2915f44a41cc085396821f3bb325`, SHA-256 `e6f47f9302966e135bb98fd270c9659ab604cf407b18f8ea22d608b9685712b4`. The final dispatch delivery kept the probe's device kernels and refined the host route and partition code. It passed the DPS signature and board-file static checks. The exact final source likewise generated all 26 SM100 cubins under fbtriton 3.7.1 and emitted 16/26 under upstream Triton 3.5.0, with the two-stage wide route responsible for the ten compile failures. Its native `all` evaluation is job `1796485543` on the shared B200. [Exact student delivery](kernel-bc48fd8.py)

The locked B200 job `1796485543` reproduced the upstream compiler error. The first seven workloads passed and recorded CUPTI timings. At `wl7` (1,187 queries, four indptr entries and 1,205 referenced pages), the 64×64 two-stage `_tiled_attention` lowered through `TritonGPUPipeline` and failed its `ttng.wait_barrier` verifier before launch. The card returned `RUNTIME_ERROR`, with 30 later workloads unrun and no aggregate performance record. The candidate remains outside the official queue. The measured failure and the compile-only one-stage control are available as inputs to the native loop's next repair decision. [Sanitized B200 result](1796485543-evidence.json)

The coordinator also replayed the same-width one-stage control on a copy of the exact `bc48fd8` delivery. Changing only `("wide", 0)` from `(64, 64, 8, 2)` to `(64, 64, 8, 1)` produced SHA-256 `6dad078b0e94797268103be28ee1ccd595ac270efa3b0ee1884f2f513d035e67`. All 26 captured SM100 specializations compiled with both upstream Triton 3.5.0 and fbtriton 3.7.1. This is compile-only evidence for the repair decision. The candidate requires a new B200 correctness and timing run.
