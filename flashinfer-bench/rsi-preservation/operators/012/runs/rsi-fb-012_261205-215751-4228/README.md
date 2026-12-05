# Operator 012 native B200 run

Native run `rsi-fb-012_261205-215751-4228` started from operator branch commit `99f20c1baf140e6037feb0e92f2f76de8a01cb8b`. The task uses the complete SOL-ExecBench kernel-221 card on SM100. It starts from the exact bytes of archived trial 106717 (`ee0dda1218fa6a81dac5e82fad0ef4339efc207ba389540edb9290b175662aa7`). The native task configures separate teacher and student Codex sessions as `gpt-6.2-sol` at medium effort.

The SSH job runner reached the shared NVIDIA B200 and used the shared GPU 0 lock. The entry read back SM/memory clocks of 1500/3996 MHz, PyTorch 2.9.0+cu130 and CUPTI Python available.

| Job | Scope | Evidence |
| --- | --- | --- |
| 1796479072 | Native NCU preflight | The board scaffold omitted `eval/ncu_probe.py`. NCU exited while trying to open the missing file. The loop continued in its timing-only mode. The next local task snapshot contains the stock probe from `src/rsi_kernel_tune/card_template/eval/ncu_probe.py`. |
| 1796479096 | Seed replay cold-start job for `wl9,wl10,wl13,wl18,wl19,wl20` | `import safetensors.torch` failed while loading the first workload, with `ModuleNotFoundError: No module named 'packaging'`. No candidate kernel ran. |
| 1796479144 | Native reference baseline, first attempt | The same missing `packaging` import stopped input construction before any baseline timing. |
| 1796479264 | Seed replay correctness and timing | The same missing import stopped input construction before the first correctness verdict. Neither the three known failures nor their controls produced a reading. |

The coordinator was notified of the missing shared dependency. No change to the shared environment was made from this clone. This checkpoint contains no performance or correctness verdict, teacher milestone, student decision, or official submission.

## Shared dependency recovery

The reference baseline also failed in jobs 1796479381, 1796479627 and 1796479873 with the same missing import. After the coordinator installed `packaging` 26.4, a read-only check through the shared `env.sh` successfully imported `safetensors.torch`. The coordinator also verified the installed Python 3.12 headers. The operator's dependency issue was cleared.

The supervisor allowed the six-workload replay retry, which queued its cold-start job 1796480409 through Forge. Native reference retry 1796480069 was already waiting on the same lock. The supervisor then held new work while these two jobs were in flight. There is still one native run, with no additional native run or official submission started.
