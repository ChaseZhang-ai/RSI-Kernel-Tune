# Operator 009 native source distillation setup

The repaired card's locked B200 Nsight Compute probe returned metrics in **1796479807**. The import check **1796480018** and NCU launch check **1796480465** passed. The first attempt stopped at `no_ref_baseline` before any new kernel turn because the generated leaderboard card did not supply a measured library reference for source distillation.

Forge's native baseline importer archived the full-card Nebius warmstart evaluation **1796479989** as the measured implementation reference. Its 25 workload names, locked clocks, exact source hash and CUPTI timing basis were checked against the frozen card before import. The official scoring baseline and the configured device-time target continue to come from the same task card. The source mode's oracle and admitted warmstart are byte-identical, so the operator uses the built-in exemption for oracle-derived generic KB tokens. Static KB lint and agent visibility checks still run.

The run was resumed through the supervisor after the blocked profiling preflight completed. The resume uses the original shared environment and shared GPU lock. No distinct candidate source or official evaluation was produced by this setup.

## Seed profile at M=6

The first NCU launch check profiled the seed's representative workload, M=6. It recorded eight `_pointer_gemm` activities for eight profiled calls. The dominant kernel read about 21.0 MB from DRAM and used 56 registers per thread and 24,576 dynamic shared-memory bytes. Nsight Compute reported 28.1% of peak sustained DRAM throughput. The profile covers M=6 and should be compared with the separate cold-L2 CUPTI timing at that shape. [Sanitized profile](b200-seed-ncu-m6.json)

## First measured teacher–student round

The separate Codex teacher authored [milestone v1](milestone-v1.md), then tightened the MMA and writeback overlap evidence in a [follow-up patch](teacher-decisions.jsonl). The student made two [source decisions](student/status.jsonl). D0.1 made FP16 writeback rounding explicit. D0.2 gathered the pointer dispatch constants and reused the row predicate for the load and store. The independent [pointer-coordinate probe](tests/d02_pointer_coordinates.py) passed on B200 in job **1796487939** with zero maximum difference.

| Candidate | Initial B200 job | Passing and timed | Device geomean | Local SOL estimate |
| --- | --- | --- | --- | --- |
| [D0.1](candidates/d01.py) | 1796485935 | 25/25 | 25.2 µs | 0.3868 |
| [D0.2](candidates/d02.py) | 1796488759 | 25/25 | 24.7 µs | 0.3986 |
| D0.2 confirmation | 1796490457 | 25/25 | 25.1 µs | 0.3878 |
| D0.2 confirmation | 1796490854 | 25/25 | 25.1 µs | 0.3890 |
| D0.2 confirmation | 1796491748 | 25/25 | 24.8 µs | 0.3963 |

The D0.2 source leaves the persistent kernel body unchanged. Its initial gains appeared mainly on large shapes served by that body and it returned to a 25.1 µs median over three confirmations on the same B200. The notes preserve both exact candidates, including the 25/25 result for D0.1. The original seed's 24.824 µs and 0.3952 readings remain the development baseline. [Sanitized per-workload records](b200-round-1.json)

On December 6 the B200 v1.1 ranked fifth entry **#55531** scored **0.534421 SOL**. The local readings are below the cutoff. No candidate was promoted or queued for official scoring in this round. [B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/218/B200)

To rerun the full-card evaluations from the repository root with the prepared operator 009 task and shared-lock SSH setup, use the exact archived files.

```bash
archive=flashinfer-bench/rsi-preservation/operators/009/runs/rsi-fb-009_261205-221007-903c
forge bench tasks/rsi-fb-009 --candidate "$archive/candidates/d01.py" --json .artifacts/009-d01-bench.json
forge bench tasks/rsi-fb-009 --candidate "$archive/candidates/d02.py" --json .artifacts/009-d02-bench.json
```

The native pointer probe builds three exact-data cases for aligned, strided and misaligned pointers and checks the complete destination buffer including its untouched sentinel region. In a GPU-locked probe workspace, place `candidates/d02.py` at `kernel.py` and run `python3 tests/d02_pointer_coordinates.py`. Expected output is `PROBE PASS max_diff=0.0`.

## Top-ten qualification recheck

The B200 v1.1 cutoff on December 6 moved to ranked entry **#30976**, with **0.525140 SOL**. The archived variants' peak local estimates were **0.3868** and **0.3986**. Neither qualifies for the dispatcher. The exact warmstart from B200 job **1796479989** remains the control. [Verified source hashes and score recheck](b200-top-ten-recheck.json) · [Public B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/218/B200)

The next round uses the same 25 workload UUIDs, 1500/3996 MHz clock lock and CUPTI kernel-span timing as the seed. Compare immutable candidate and control sources in interleaved repeated runs. Retain each job's workload timings, aggregate score estimate and spread. Promotion requires a consistent gain beyond that spread. An initial local score at the live cutoff goes to the central dispatcher under the campaign's separate qualification rule.
