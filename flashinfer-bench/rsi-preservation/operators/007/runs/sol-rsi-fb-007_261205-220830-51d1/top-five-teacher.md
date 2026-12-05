Operator 007 · B200 teacher handoff

The native coverage decision comes first. Smoke-test the exact D0.1 repair, then run the frozen card. Replay job 1796480285 recorded ten stock Triton 3.5 `col_stride` compile failures and ten passing PyTorch controls. The historical fbtriton M=32 failure remains unresolved. Recheck it on fbtriton using the exact candidate source.

- **Intermediate M=72/80/128.** Compare the repaired seed against TN 64 and 128 at fixed TM 64, TK 128 and three stages. Wider output tiles halve activation requests and cut CTA exposure from 128 to 64 while leaving logical weight requests at 64 MiB. Operand rings grow from 96 to 144 KiB per CTA, and accumulator footprint doubles. This tests whether reduced activation traffic outweighs lower SM exposure.
- **Small 2≤M≤16.** Test TN/intra-CTA K partitions of 16/4, 16/2 and 32/4. Wider tiles cut CTA count from 256 to 128 and double weight bytes per CTA to 256 KiB, with 32 MiB total weight requests. Fewer partitions reduce FP32 partials and reduction work but expose less parallelism within each CTA.

Numerically validate each exact arm. Require repeat native cold-L2 CUPTI gains beyond seed variation. Compare DRAM/L2 bytes and active SMs where available to falsify the proposed mechanisms.

From the forthcoming native baseline, sum signed `(0.591850 − row SOL)/43` by M regime. The largest positive sum contributes most to the aggregate deficit. Rescore projected timing gains separately.

The board cutoff snapshot is 0.591850 mean SOL. The 13.178 µs board geomean and projected per-shape timings are context. Notify the coordinator only when the exact pushed standalone source has 43/43 correctness, 43/43 CUPTI timings and measured local full-card mean SOL meeting the live cutoff.
