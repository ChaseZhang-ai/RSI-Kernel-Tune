# D0.3 seed and candidate evidence

[MEASURED, B200 job 1796498434] Scoped NCU metrics and annotated
`nvdisasm -c -lrm narrow -hex` instruction tables for the ordinary dispatch.
The job returned `PROBE PASS max_diff=n/a`. Seed and M0 candidate share the
launches and binaries below. Both use kernel SHA-256
`7670abf8fd6c7ef726b8d2782c0b11c4e13f4862d1ca576a7f0396a65dcb5f51`.
The full symbol names, instruction encodings and launch strides are in the
job's `D03-SASS` and `D03-SCOPE` records.

| Workload and launch case | Image SHA-256 prefix | Symbol or tile | Allocated GPR/thread | Local LD/ST sectors |
|---|---|---|---:|---:|
| wl7, M=4 | 1faaddf47b16 | cluster 8×16 swapped | 62 | 0/0 |
| wl4, M=16 | 1faaddf47b16 | cluster 16×8 | 64 | 0/0 |
| wl1, M=32 | 1faaddf47b16 | cluster 16×16 | 84 | 0/0 |
| wl10, M=63 | 1faaddf47b16 | cluster 32×16 peer-only | 117 | 0/0 |
| wl2, M=80 | 1faaddf47b16 | cluster 32×32 | 128 | 0/0 |
| wl3, M=901 | 944ccb690db1 | `_tma_gemm`, descriptor store | 40 | 0/0 |
| wl8, M=14104 | 9404cd0c353d | `_tma_gemm`, persistent masked store | 226 | 0/0 |
| wl9, M=11948 | 403d7dbd917f | `_tma_gemm`, persistent masked store | 226 | 0/0 |
| wl7_strided_unaligned, M=4 | 9b0c0a6e4970 | `_strided_gemm` | 128 | 0/0 |

## Clustered instruction order

[MEASURED, job 1796498434] Offsets are hexadecimal. Global operand reads feed
warp MMA through register dependencies. In the first four rows all global
operand loads precede the first MMA, including both 64-K slices. wl2 issues
its second-slice global loads inside the MMA envelope. The compiled cluster
arrival follows the last MMA in all five rows. It overlaps shared partial
deposits, the CTA rendezvous and preparation of owner/deposit indices.
The CTA barrier releases the per-warp FP32 shared deposits for rank-local
reduction. The cluster wait releases the cross-rank rendezvous after the
receive transaction has been armed by the participating rank's leader.

| Workload | LDG envelope | HMMA envelope | Receive transaction arm → cluster arrival | Shared deposit → CTA wait → cluster wait | Async exchange → receive phase check | FP16 pack → direct store |
|---|---|---|---|---|---|---|
| wl7 | 0290–0370 | 0520–0780 | 07f0 → 0810 | 0820–0850 → 0860 → 0890 | 0cb0 → 0d30 | 1010/1030 → 1040 |
| wl4 | 02d0–03f0 | 05b0–0800 | 0870 → 0880 | 0890–08a0 → 08b0 → 08e0 | 0d20 → 0da0 | 1080/10a0 → 10b0 |
| wl1 | 02b0–04c0 | 06a0–09d0 | 0a30 → 0a50 | 0a60–0a90 → 0aa0 → 0ae0 | 0f00 → 0f50 | 1260/1280 → 1290 |
| wl10 | 0380–0700 | 0750–1010 | 10d0 → 10f0 | 1100–1170 → 1180 → 11e0 | 1760 → 17f0 | 1b70/1b80 → 1b90 |
| wl2 | 0380–10b0 | 0520–17a0 | 1810 → 1820 | 1830–1920 → 1930 → 1a50 | 1d10 → 1ec0 | 21a0/21c0 → 21d0 |

Exchange lanes load CTA-local partials, sum them in FP32 and issue
`STAS.128` to the owning rank. Owners wait for all expected bytes on that
rank's receive mbarrier before peer loads. The single-deposit paths prepare
owner indices and receive addresses after the send. wl2 loops from 1d20
to 1a70 to reduce and issue more groups while earlier deposits may remain
outstanding. Owner index and output address work at 1d60–1ea0 also precedes
the receive check. The second owner group loops from 2240 to 1eb0 and
checks the same receive phase. Retry paths only recheck the phase and
invalidate after success.

wl10 rotates valid groups and retains the local FP32 sum for owner lanes.
Its peer branch alone sends at 1760, while skipped tail groups bypass sends
and owners with zero assigned groups bypass the receive. Owners load only
the other ranks' partials. wl7 and wl2 apply row predicates on operand loads
and on the owner writeback. The owner-side conversion consumes the final
FP32 sum before each FP16 store. Writeback has no added completion wait.

## Descriptor and strided instruction order

[MEASURED, job 1796498434] The descriptor routes elect TMA and MMA issuers
and use CTA rendezvous for shared state. TMA delivers pairs of A/B tiles
directly into shared stages. The first wait consumes the phase completed
by both tile-zero transactions. The prologue issues tiles 1 and 2 before
that wait. The first MMA batch commits and the supply path issues tile 3
before waiting for the next ready stage. In the steady loop, the TMA phase
check selects the ready stage and the MMA `UTCBAR` phase governs its reuse.
Stage index, phase and address arithmetic is interleaved with loads and
MMA. The tail predicates suppress future loads and the drain waits for the
last MMA phase before the TMEM result is read.

| Region | wl3 | wl8 and wl9 |
|---|---|---|
| Prologue A/B issue pairs | 10e0/1110, 1180/1200, 1240/1260 | 0eb0/0f30, 0fa0/1020, 1060/1090 |
| Tile-zero ready check and retry | 1280, 2b10 | 10b0, 4480 |
| First MMA batch and commit | 1470–16d0 → 16e0 | 11e0–1260 → 1270 |
| Tile-3 issue pair | 18e0/1900 | 1450/1480 |
| Steady stage ready check and retry | 19f0, 2b60 | 1570, 44d0 |
| Steady MMA batch and commit | 1f00–20d0 → 20e0 | 18a0–1910 → 1920 |
| MMA phase before recycle and retry | 2100, 2b90 | 1940, 4500 |
| Refill issue pair and loop edge | 2320/2360, 23d0 | 1b70/1bc0, 1c20 |
| Final MMA drain and retry | 23f0, 2bc0 | 1c50, 4530 |
| TMEM result to registers | 2520/2530, SB0 drain 2580 | 1d80/1d90/1f00/2170, scoreboard-controlled packed consumers |
| Writeback | 25a0–27d0 convert and stage, 27e0–2800 publish, 2810 TMA store, 2820 command flush, 2840 SB0 store completion before reuse | 1e00–2c80 convert and redistribute, 3260–41a0 masked global stores, outer tile branch at 41b0 |

On wl3, the output descriptor handles the five-row tail. The owner
path packs the FP32 fragment and the elected issuer launches the store.
On wl8 and wl9 all writeback warps use the output mask, including the
24-row and 44-row tails, respectively. The outer index and bound are
prepared during the drain at 1d50/1db0–1de0. The next tile has no TMA issue
before the last current-tile store, and the real grids assign one tile
per worker.

On wl7_strided_unaligned, setup through 09d0 establishes row masks and
addresses before the loop starts at 09e0. Predicated scalar loads and
zero-filled masked lanes feed shared staging. The CTA wait at 0ce0 permits
reuse of the previous shared tile, and the wait at 10c0 releases the
operands just deposited in shared. Loads at 10d0–1200 feed eight warp
MMAs at 1150–1300. In particular, 1160 and 1200 load later subfragments
while the current K tile is being consumed. Next-iteration pointer
arithmetic occurs at 12e0 and 1310, with the loop edge at 1330. The next
iteration's global loads follow the loop edge. The final synchronous
dot completes before the pack at 1370–13b0. The CTA waits at 1380 and
1680 delimit shared layout conversion before masked scalar stores at
17e0–1a00. The M=4 tail predicates govern both the fallback operand loads
and direct output stores.

## Register live-range reading

[MEASURED, job 1796498434, static transcription of the compiled images]
The tables use the annotated occupied GPRs at each offset and classify
their definitions. Each cell lists non-accumulator 32-bit GPR words per
thread at the indicated peak instruction. Running FP32 sums and TMEM
readback awaiting conversion are excluded. Packed operands, received
peer values, converted output, addressing, masks stored in GPRs and
temporaries are included. Values introduced by conversion count from
their assignment onward. Uniform GPRs and separate predicate registers
use their own files. The GPR counts are static compiled live sets at
shared and predicated PCs, with no claim about the runtime latency or
lane activity of an instruction. Seed and candidate use the same
annotation at every offset. The job's separate allocation and spill
observations are above.

| Workload | Operand issue and MMA | Deposit and rendezvous | Send and receive preparation | Owner reduction | Writeback |
|---|---|---|---|---|---|
| wl7 | 56 @0360 (40 operand + 16 address/control/temp) | 7 @0810 (4 FP32 words coexist) | 34 @09c0 (28 partial + 6 other) | 31 @0e30 (28 peer + 3 other) | 5 @1010 (1 packed + 4 other) |
| wl4 | 54 @0570 (49 + 5) | 4 @0880 (4 FP32 words coexist) | 33 @0a30 (28 + 5) | 31 @0ea0 (28 + 3) | 5 @1080 (1 + 4) |
| wl1 | 75 @0680 (69 + 6) | 7 @0a50 (8 FP32 words coexist) | 34 @0c10 (28 + 6) | 31 @1080 (28 + 3) | 5 @1260 (1 + 4) |
| wl10 | 107 @06e0 (80 + 27) | 22 @11d0 (9 operand-derived + 13 other, owner sum initialized) | 42 @1420 (32 + 10) | 37 @1990 (28 + 9, role retains its local FP32 sum) | 5 @1b80 (2 + 3) |
| wl2 | 93 @0f20 (86 + 7, 28 FP32 words coexist) | 10 @19c0 (address/control/temp) | 36 @1af0 (28 + 8) | 41 @1f90 (32 + 9) | 13 @21c0 (2 + 11, includes next owner group state) |

| Workload | Prologue | Steady reduction | Drain and writeback |
|---|---|---|---|
| wl3 | 23 @09e0 (address/stage/temp, peak 33 uniform words @10e0) | 25 @19e0 (address/stage/temp, peak 42 uniform words @1f70), steady retry also 25 @2b50 | 34 @2680 (10 packed + 24 address/control/temp), final retry 23 @2bc0 |
| wl8 and wl9 | 14 @07a0 (address/stage/temp, peak 40 uniform words @0f30), first wait retry 14 @4480 | 16 @1560 (address/stage/temp, peak 52 uniform words @18a0), steady retry also 16 @44c0 | 198 @31c0 (104 packed + 94 address/control/temp), final retry 14 @4530 |
| wl7_strided_unaligned | 93 @09a0 (address/mask/temp, 8 initialized FP32 words coexist) | 113 @0e80 (26 staged operand + 87 address/mask/temp, 8 FP32 words coexist) | 20 @17a0 (4 packed + 16 address/mask/temp) |

The descriptor rows cover the participating supply, MMA, retry and output
paths. Compiler-inserted TMEM allocation/deallocation validation code
is identifiable separately in the disassembly, including the diagnostic
calls at 02f0 and 4420 in wl8 and wl9.
