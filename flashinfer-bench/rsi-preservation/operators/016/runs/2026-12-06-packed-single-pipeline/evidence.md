# Operator 016 continuous packed loop

**No-go at the offline gate.** The continuous pipeline exists for aligned K/V, and it increases spills on both large card signatures in Triton 3.5.0 and on the aligned-K/V packed fallbacks in both compilers. Independent K/V strides in the tested fallback cause synchronous register-mediated staging in both seed and candidate. The Triton 3.6.0 aligned card cases take the existing descriptor route and compile to identical cubins.

`kernel.py` was restored from `baseline.py`. Both hash to `95c7a7a14bd1c4f931cac037d1e8443544bb48459df20d0b9ed590b9dfde4c55`. The tested [one-line patch](candidate.patch) gives `7f5d07489c29c931ed4ec37d0d867c249499dde1d5a68825bfc1a30d4657f167` and only flips the 4096 packed bucket's split flag. The 16-token query tile, 64-key step, four warps, two requested stages, reverse grid and single launch were retained. No conditional follow-up or GPU work was run.

## Compile scope

The probe called the public DPS entry point with CPU tensor metadata, intercepted launches, ran the stock JIT argument binder and compiled for SM100. The card declares ordered BF16 Q/K/V, independent I32 Q/KV offsets, scalar scale, BF16 output and FP32 LSE destinations. GPU capability was supplied from the B200 target metadata. The aligned CPU pointers reproduce the divisibility specialization of the card's 256-byte shifts. Shapes and scalars came from the frozen problem, SHA-256 `5316fa88dd7c6828958540f43f5110c1b2d44ff937315ef20885f4cc0facc586`. Offsets are pointer arguments and their values do not enter the specialization. Stock 3.5.0 uses its packaged ptxas 12.8.93 and 3.6.0 uses 12.9.86. The cubins were decoded with cuobjdump 13.3.73.

Workload 4 has 16,294 Q and KV tokens across 33 sequences and a packed grid of (1049, 4). Workload 5 has 12,251 tokens across 27 sequences and a packed grid of (791, 4). For each, the probe covered the card layout, Q last-dimension stride 2, a contiguous Q view shifted by one BF16 element, and independent strided Q/K/V, offset and DPS destination views. Under 3.6.0 the aligned card selects `_gluon_long` with grids (4196,) and (3164,). Each of the other 13 card workloads and the medium strided-Q control has an identical seed/candidate cubin on each compiler. The local 3.5.0 seed cubins match the archived native packed route's 98,336 dynamic shared bytes and 112 LDGSTS / 64 UTCHMMA site counts on the two card workloads. The archived native cubin hashes differ from these offline cubin hashes.

## Scheduling and operand supply

Across aligned-K/V packed cases on both versions, TTGIR has two `scf.for` loops in the seed and one in the candidate. Each steady loop contains two asynchronous global-to-shared copies, two commits, a wait and both TCGEN05 dots. TTGIR shows a two-slot `2x64x128xbf16` shared ring for each of K and V with indexed slots. The seed emits two groups of five prologue copy sites and a terminal wait per loop. The candidate emits one such prologue and one terminal wait. TTGIR static copy/commit/wait/TCGEN05 counts go from **14/14/8/10 to 7/7/4/5**. PTX `cp.async`/commit/wait/TCGEN05 counts go from **112/14/8/64 to 56/7/4/32**. Native LDGSTS/LDGDEPBAR/DEPBAR/UTCHMMA counts are **112/14/10/64 to 56/7/6/32**. These are static sites. Per steady-loop span the native K/V path still has 16 LDGSTS, two LDGDEPBAR, one DEPBAR and 12 UTCHMMA, with zero ordinary LDG/STS sites in that span. The `mma_backedges` ledger also includes branches to laid-out continuations. The TTGIR loop bodies and steady SASS spans identify the pipelines.

Q is loaded into registers and staged to shared for QK. The K side of QK and the V side of PV use shared descriptors. QK FP32 scores read back from TMEM via LDTM to register softmax. The BF16 P operand goes from registers via STTM into TMEM and supplies PV directly. PV FP32 C uses TMEM with register rescaling. Both native cubins retain these exchanges. For the independent-stride signatures, TTGIR uses single K/V tiles filled by ordinary loads and local allocations. The steady SASS span has 128 LDG and 128 STS sites in both seed and candidate, and zero LDGSTS. TTGIR still lowers from two loops to one, with both dots using TCGEN05. Total UTCHMMA sites go from 48 to 24.

All large packed pairs use 255 registers/thread, 256 TMEM columns and 98,336 dynamic shared bytes for aligned K/V or 81,944 bytes for the independent views. ELF SHARED stays 1,024 B. The static residency estimate stays at two four-warp CTAs per SM for each packed pair using the 65,536-register file with 256 registers/thread after rounding, the shared allocation and the 512-column TMEM budget. The aligned descriptor route remains at 164,156 dynamic shared bytes, 512 TMEM columns and 255 registers/thread. This is resource accounting. Effective occupancy, stall cost and performance require device execution.

| Triton | WL | Layout | Cubin SHA-256 prefix, seed → candidate | ptxas spill store/load bytes, seed → candidate | Stack bytes, seed → candidate |
|---|---:|---|---|---:|---:|
| 3.5.0 | 4 | Card packed | cd1c1adbbfe7 → 5e2203acebbd | 168/236 → 644/656 | 136 → 624 |
| 3.5.0 | 5 | Card packed | 0904eb830327 → 2201775be516 | 168/232 → 644/656 | 136 → 624 |
| 3.5.0 | 4 | Strided Q | ea111efb2004 → 959dc6155175 | 152/276 → 564/580 | 112 → 568 |
| 3.5.0 | 5 | Strided Q | b51261c34495 → 0c7b87004f28 | 152/272 → 564/580 | 112 → 568 |
| 3.5.0 | 4 | Unaligned Q | 704dbea6aa58 → c4c5f41d4774 | 168/236 → 644/656 | 136 → 624 |
| 3.5.0 | 5 | Unaligned Q | 21ed71b9cd6b → e6b9591604a9 | 168/232 → 644/656 | 136 → 624 |
| 3.5.0 | 4 | Independent views | 83dcbc5a3bb8 → 22838de07e5a | 268/704 → 236/240 | 272 → 240 |
| 3.5.0 | 5 | Independent views | e099ce0f0d5e → b5f241ca65f6 | 268/704 → 232/236 | 272 → 232 |
| 3.6.0 | 4 | Card descriptor | a68e77a38ae2 → a68e77a38ae2 | 68/68 → 68/68 | 64 → 64 |
| 3.6.0 | 5 | Card descriptor | 1153295d8f4a → 1153295d8f4a | 68/68 → 68/68 | 64 → 64 |
| 3.6.0 | 4 | Strided Q | 555bd61a3127 → 798064e3066e | 136/268 → 568/584 | 104 → 568 |
| 3.6.0 | 5 | Strided Q | b506962906ef → 1653413b2518 | 136/264 → 564/580 | 104 → 568 |
| 3.6.0 | 4 | Unaligned Q | 05fcb34d52e6 → 4944d9c023b1 | 148/208 → 628/640 | 120 → 616 |
| 3.6.0 | 5 | Unaligned Q | afc5dfeab60d → 6f696ff7f9e3 | 148/204 → 628/640 | 120 → 616 |
| 3.6.0 | 4 | Independent views | eb60b77f0d6f → 6a15aa091b0d | 244/680 → 240/244 | 248 → 240 |
| 3.6.0 | 5 | Independent views | d76bac2d6b7f → 5fecbae60d1c | 244/680 → 240/244 | 248 → 240 |

For the 3.5.0 card cases, seed → candidate LDL/STL site counts are **59/42 → 164/161** and **58/42 → 164/161**. On workload 4 the two seed steady spans at `0x60f0–0x8c70` and `0xf7f0–0x13a80` become one at `0x8a20–0xd520`. On workload 5 the spans at `0x5d80–0x8900` and `0xf470–0x13700` become `0x86b0–0xd1b0`.

## CPU bounds and contract

The [discrete evidence](discrete.json) includes frozen offsets and per-KV-group counts. Workload 4 visits 15,957 ascending logical key blocks in each schedule, of which 1,034 (6.4799%) were in the seed's masked suffix. Workload 5 visits 10,972, with 779 (7.0999%) in that suffix. The CPU assertions compare each block's physical K/V interval and each active row's visible interval. The split point is a whole-block multiple within the first valid row's exclusive bound, which is no greater than the last valid row's bound. Thus every prefix position loaded by the seed passes the candidate's predicates for active rows. Unowned slots in the overprovisioned grid have no owner and issue no accesses in the model.

Four explicit fixtures and 400 deterministic randomized offset pairs cover Q longer and shorter than KV, repeated and independently strided offsets, empty Q, empty KV and partial query/key tiles. The discrete addressing checks cover independent Q/K/V and destination strides and base offsets. The padded destination model records writes only for valid output rows. The scalar state model compares finite and nonfinite cases, including NaN and infinity inputs, and checks zero O / −∞ LSE for empty KV and NaN O / −∞ LSE for fully masked rows with nonempty KV. Source checks verify direct output stores, the BF16 destination conversion and FP32 base-2 LSE expression, the unchanged FP32 online state and BF16 P conversion, and the empty-Q host return. These checks establish visitation, bounds and source invariants. They leave device numerical parity, pad contents after actual launches, timer consistency and SOL unmeasured.

## Files and replay

[3.5.0 ledger](sm100-triton35.json) and [3.6.0 ledger](sm100-triton36.json) contain full cubin, PTX and TTGIR hashes, signatures, grids, constants, register and spill counts, selected TTGIR operand lines and SASS instruction sites. In the ledgers, `kernel.py` names the patched experiment. [replay instructions](README.md) materializes it in a temporary directory under this directory, compiles it alongside the seed and runs the CPU checks. Run `./run_offline.sh --cpu-only` to replay just the CPU checks. Replay uses a temporary source path for the candidate, so location-sensitive hashes can differ. The compilation evidence was captured in one compile pass. The initial wrapper reached its trailing CPU command before the CPU script had been saved, so the CPU validation was run separately after both compilation ledgers had completed.
