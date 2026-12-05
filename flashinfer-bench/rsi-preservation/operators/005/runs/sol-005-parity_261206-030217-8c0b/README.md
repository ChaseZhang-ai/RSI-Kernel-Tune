# Operator 005 on the repaired evaluator card

The coordinator reopened the gate and the supervisor activated the assigned B200 on `nebius-b200-8`, GPU 5. Forge created a fresh run from the repaired repository branch. Its [preflight](preflight.json) records the repaired evaluator hash, exact seed hash and successful locked GPU checks. The [task](task.toml) retains separate medium-effort Codex teacher and student roles, the 17-workload official definition, and SM100 for both targets.

The run starts from the byte-exact confirmed seed and the previously authored clustered-path milestone. A fresh decision ledger lets the student qualify that foundation with the repaired evaluator without conflating a new clustered candidate with the prior reverted staging sweep. The [earlier run](../sol-campaign-005_261205-215901-de1d/README.md) contains the archived decisions, direct CUPTI and NCU probes, and same-device seed timings. The older run's final monitor completed after the hold and its evidence remains attached to its exact source.

For within-kernel diagnosis, Nsight Compute samples warp state at instruction addresses. Source and SASS context are needed to connect a sampled wait with its dependency. Use sampled waits to diagnose the mechanism and keep the separate CUPTI timing window for latency comparisons. [NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

Admission to the central queue requires the live rank-ten cutoff and a full replay receipt for the exact standalone source. The replay uses the pinned evaluator image, GPU 5 and the shared native lock. The dispatcher owns scoring and its submission budget.

## Repaired-card seed qualification

The [student smoke](d01-smoke.py) passed before the numerical gate. On the repaired card, [job 1796497574](seed-b200.json) passed and timed 17/17 at 7.4 µs CUPTI geomean, with a local SOL estimate of 0.6766. The repaired advisory timer check returned `ok` on the assigned B200. The focused CPU delivery and leaderboard suite passed all 60 tests on rerun.

The [profiling jobs](profiler-compatibility.json) consumed compressed NCU reports and produced stall and role-exposure ledgers on the assigned B200. The workload 8 profile resolved 98.1% of 2,308 stall samples and produced an orchestration dossier. These profiles are diagnostic evidence for the exact seed.

For the clustered candidate, the Blackwell 2-CTA MMA guide shows how each CTA owns its part of the output tile and stages its share of the input operands. Verify partitioning at tile tails and track how pairing changes the number of independently scheduled tiles on this narrow-N operator. [NVIDIA CUTLASS tcgen05 MMA Programming Guide](https://docs.nvidia.com/cutlass/4.5.2/media/docs/pythonDSL/mma_docs/tcgen05_programming.html)

## First teacher audit

The independent [Codex teacher](teacher-m0-audit.json) asked the student to finish D0.3 by pairing the seed's issue order and waits with the live register fragments for each specialization. The native [milestone patch](teacher-m0-audit.diff) adds a transcription ledger with initial rows from the workload 8 and 14 NCU jobs. This is guidance for the next student decision and leaves the seed source at its original digest.

The [D0.2 launch probe](d02-launch-count.py) captured exactly one device kernel per call across the 17 official workloads and a strided and unaligned case. [Job 1796498205](seed-launch-count.json) recorded 144 launches across 144 calls. Forge reused the D0.1 timing because D0.2 only added notes.

The [D0.3 capture](d03-seed-capture.py) collected SASS and NCU counters for [nine scopes](seed-profile-scopes.json) in job 1796498434. This includes clustered variants, both persistent TMA workloads, the descriptor-tiled workload, and the strided fallback. The counters describe the launched specialization as a whole. The student still has to map the register live sets and waits by segment.

The student completed the [D0.3 seed ledger](d03-seed-ledger.md) with issue order, wait dependencies, and register live sets for the nine scopes. Forge accepted D0.3 and M0-gate using the original 17-workload result for the byte-identical source. The [decision record](student-decisions.json) identifies those reused readings.

At D1.1, the supervisor temporarily marked GPU 5 unavailable. The controller stopped at the [lease checkpoint](gpu-lease-checkpoint.json) with the [seed wait probe](d11-wait-profile.py) in progress.

The detached D1.1 seed probe failed when its parser mapped the demangled NCU symbol `gemm_cluster` to multiple template variants for workload 2. The failure occurred before a candidate kernel edit. The next native student turn can correct the probe using unambiguous specialization evidence.

GPU 5 later recovered. While the temporary incident record marked the operator blocked, the supervisor reassigned the card after the in-flight job drained. The incident now leaves the operator eligible for a new assignment. The controller remains checkpointed.
