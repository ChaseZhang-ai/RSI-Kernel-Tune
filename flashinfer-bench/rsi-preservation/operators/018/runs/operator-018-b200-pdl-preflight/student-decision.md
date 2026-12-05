**RSI D02 decision — KEEP-for-test.** I staged one PDL candidate in `candidate.py`. The split-KV merge can set up its CSR row before it needs the producer’s partial accumulators and softmax statistics. That gives PDL a concrete opportunity to reduce latency. The teacher’s reported gain in a separate harness warrants a paired B200 test. The effect on SOL remains unknown.

**Archive.** Use **107617**, the archived 47/47 full-pass baseline, as the paired control. Trials **107813** and **107429** each passed 46/47 and reported `RUNTIME_ERROR` on batch-64 inputs with 68,745 and 48,045 indices, respectively. Both cases are validation priorities. The archive provides no exception detail to establish a cause. D02 has no submission ID.

**Candidate and verification.** Both split launches receive `launch_pdl=True` when `RSI_D02_PDL=1` and the Triton CUDA API and target checks pass. The default is the ordinary same-stream route. In PDL mode, each producer block waits before reading inputs and signals even if its slot is empty. Each merge block waits before reading scratch. Scratch is per call, and merge masks unused slots. D01, producer tiles, scratch precision, merge shape, and the DPS interface stayed fixed. A zero-batch call returns without launching. Python syntax, mocked dispatch, static synchronization placement, and split-slot coverage checks passed. GPU compilation, execution, and timing remain pending.

**Promotion gates**

1. On the exact B200 runtime, verify both launch attributes and the generated signal and waits. Trace kernel overlap and exercise the ordinary same-stream fallback. Early merge residency can compete with the producer, and synchronization overhead can erase the gain.
2. Require **47/47** under the existing output and base-2 LSE gate. Prioritize the two archived failures, then cover chunk boundaries, mixed and all-empty rows, repeated and out-of-order page IDs, and repeated calls with changing inputs and launch timing.
3. Require a repeatable improvement over **107617** in paired cold-L2, single-call CUPTI measurements. Inspect per-workload deltas alongside the geomean.
