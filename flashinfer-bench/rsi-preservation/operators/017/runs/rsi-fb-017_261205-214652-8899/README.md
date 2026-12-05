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
