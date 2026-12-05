# B200 RSI run 261205-214652-8899

The native Forge run uses separate Codex teacher and student sessions, both configured as `gpt-6.2-sol` at medium effort. The starting source is the archived #107655 candidate, SHA-256 `f973ea978cc8228785aff56aab95a97b29151d66462a854ecec7907b623d688d`. This is an open warm start. The native operator tree contains its own frozen leaderboard card and all 21 official workloads.

The first student pass found a missing milestone and made no kernel change. The independent teacher diagnosed the missing M0 contract and authored the [initial milestone](milestone.md). Forge validated the milestone structure and started a fresh student session. The teacher directs the student to verify the warm start's destination-passing contract, dispatch coverage, and launch geometry against real B200 activity before optimizing.

| Job | Outcome |
|---|---|
| `1796479079` | B200 clock lock verified at 1500/3996 MHz. The card lacked `eval/ncu_probe.py`. The generator fix is `98405dd`. |
| `1796479178` | The generated NCU target reached safetensors input creation. `from packaging.version import Version` failed because `packaging` was missing from the remote benchmark virtualenv. |
| `1796479268` | Separate exact-seed `all` job reproduced the same import failure before correctness or timing. |
| `1796479620` | Exact-seed `all` retry queued with the system package path in a job-local override. The shared virtualenv was untouched. |

These initial job results establish harness reachability and input-loading failures. Source correctness and performance require the subsequent B200 readings. There was no new official evaluation at this point.

Job `1796479620` resolved the import, then failed to build Triton's launcher because `Python.h` was missing. The coordinator initially scoped compatible CPython 3.12.3 headers to operator 017's jobs. Forge job `1796479940` then passed 21/21 and produced a complete 9.7 µs CUPTI seed reading at the two locked frequencies. [Development B200 result](../../continuation/b200-seed-1796479940.json)

The restarted student adopted D0.1+D0.2+D0.3 in native RSI commit `adef694ca807b7d782d0afd38302d0fc8ea507b6`. The kernel bytes match the warm-start source. The student's locked B200 job `1796479796` also passed 21/21 and measured 9.7 µs geometric mean. Its local SOL proxy was 0.8972. This duplicated the standalone seed result within the card's timing resolution. The separate NCU job `1796480561` is the pending mechanism check. The shared interpreter now imports `packaging` and the shared system header exists, so future runs use the unmodified shared `env.sh` without operator-specific include or import overrides. [Student timing](b200-student-1796479796.json)

The supervisor held the operator while the shared GPU lock was stalled. The controller checkpoint retained the active `ncu` request for the student commit. The detached job stayed in the queue, and no new student iteration or official evaluation was started during the hold.

After the supervisor reopened, the same controller collected the completed NCU job and recorded decision `D0.1+D0.2+D0.3` as `KEEP`, with 21/21 correctness and a 9.7 µs CUPTI gate reading. On representative workload `wl0`, NCU observed one kernel per invocation, 32 threads per block, 52 registers per thread, and zero local spill sectors. This scope covers the seven-token SIMT dispatch. [Native student record](student-keep-0.json)

The independent teacher's M0 audit added decision `D0.4` for measured QK-to-PV fragment mapping, including the shared-memory instruction families if that route uses shared storage. Forge kept the milestone patch and the same measured seed. The run reached its time budget before a distinct optimization, then queued confirmation job `1796483635` through the same GPU lock. [Audit decision](teacher-audit.json) · [Updated milestone](milestone-audit.md)

Forge confirmed the unchanged seed across three locked jobs on one B200. All three passed and timed 21/21 workloads, and their CUPTI geomeans were 9.6, 9.7 and 9.7 µs. The correctness monitor passed all applicable profiles. This closed the bootstrap run without a distinct candidate. [Confirmation jobs](confirmation.json)
