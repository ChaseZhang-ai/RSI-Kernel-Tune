### D0.2 Exact-seed consumption-path ledger

- Action: Archive a route-specific operand and shared-exchange ledger from matched B200 launches of the byte-identical D0.1 seed. [VERIFY: correctness]
- Purpose: Establish the physical operand ownership and exchange baseline against which D1.1 can test direct register residency for the guarded short route.
- Trigger condition: The ordinary D0.1 full-card timing and repeat are available. Cover each reachable route and distinct lowering, including each emitted short causal-width branch, packed full and masked paths where emitted, and the descriptor loop and drain when supported. For a compiler that excludes descriptor dispatch, record its capability result and rule that route N/A for that compiler.
- Cost: Launch, disassembly, and report work. Record the existing shared buffers, producer and consumer, lifetime through the last read, and accumulator residency. The seed digest anchors the comparison.
- Depends on: ⇐ D0.1.

For each specialization, cite the B200 probe job, seed digest, compiler, dispatch symbol, specialization and cubin identity, and relevant SASS ranges. Use the lowered layouts to trace physical lane and warp ownership and follow each MMA operand to its producer and storage. Bind both access atoms to the same buffer by data flow. The tables are starting observations from the ancestor B200 probe [MEASURED, job 1796487163] and the archived descriptor probe [MEASURED, prior GB300 launch and B200-target disassembly]. Confirm rows on the D0.1 seed and replace any differing atom or operand path with the matched observation.

| Route and MMA consumer | Operand orientation and residency to verify |
| --- | --- |
| Empty Q, one-key and tiny | Empty Q returns on the host. One-key and tiny use reductions. Record no MMA consumer for each; a matched MMA instruction falsifies the reduction ruling. |
| Short HMMA, QK | A owns query rows on M and contracts head channels. B owns key rows on N and contracts head channels. Shared exchanges supply both register fragments. FP32 scores reside in registers with queries on M and keys on N. |
| Packed HMMA, QK | Same QK operand paths, with query rows and grouped heads packed onto M. FP32 scores reside in registers. |
| Short HMMA, PV | BF16 P keeps query rows on M and moves keys from QK's N to the PV reduction axis. [SOURCE: smem] The P exchange changes physical lane ownership before PV A reaches HMMA registers. V reaches B registers through its own shared exchange, with keys on the reduction axis and value channels on N. FP32 output stays in registers through normalization. |
| Packed HMMA, PV | PV A and B follow the same shared exchange paths with packed query rows and heads on M. [SOURCE: smem] BF16 P is relaid out before PV A. Loop-carried FP32 C keeps packed queries and heads on M and value channels on N in registers through rescaling. |
| Packed TCGEN05 and supported descriptor route, QK | Q and K feed A and B through shared descriptors. A has packed queries and heads on M, B has keys on N, and both contract head channels. FP32 scores reside in TMEM with queries and heads on M and keys on N. |
| Packed TCGEN05 and supported descriptor route, PV | Softmax reads scores via `LDTM`. `STTM` writes a separate BF16 P tile with packed queries and heads on M and keys on the reduction axis. `UTCHMMA` reads that A tile directly from TMEM and reads V through a shared descriptor, with keys on the reduction axis and value channels on N. Loop-carried FP32 C keeps its output orientation in TMEM across MMA updates with rescaling in registers. A shared descriptor feeding P or a different C path falsifies the corresponding residency. |

| Route | Shared exchange and consumer | Write atom | Read atom |
| --- | --- | --- | --- |
| Short and packed HMMA | Q → QK A and K → QK B, trace each buffer | `STS.128` | `LDSM.16.M88.4` |
| Short and packed HMMA | V → PV B | `STS.128` | `LDSM.16.MT88.4` |
| Short and packed HMMA | BF16 P → PV A | `STSM.16.M88.4` | `LDSM.16.M88.4` |
| Short and packed HMMA | Row max and sum reductions, where emitted | scalar `STS` | scalar `LDS` |
| Short and packed HMMA | Output layout → epilogue | `STSM.16.M88.4` | `LDS.128` |
| Packed TCGEN05 | Q → QK A | `STS.128` | `UTCHMMA` shared descriptor |
| Packed TCGEN05 | K → QK B and V → PV B, trace each buffer | `LDGSTS` | `UTCHMMA` shared descriptor |
| Packed TCGEN05 | Output layout → epilogue | `STS.128` | `LDSM.16.M88.4` |
| Packed TCGEN05 | LSE layout → epilogue, where emitted | `STSM.16.M88` | `LDSM.16.M88` |
| Supported descriptor route | Q → QK A | `UTMALDG.4D` | `UTCHMMA` shared descriptor |
| Supported descriptor route | K → QK B and V → PV B, trace each buffer | `UTMALDG.3D` | `UTCHMMA` shared descriptor |
| Supported descriptor route | Cross-warp rescale predicate | scalar `STS` | scalar `LDS` |

**M0 ruling on D1.1.** Keep the measured shared path in the exact-seed ledger when matched SASS shows the P handoff changes lane ownership through shared memory. A lane-preserving direct path in that binary would falsify the shared ruling. D1.1 remains an [ESTIMATE] candidate for the guarded short specialization. The logical query and key axes agree, so verify that the converted BF16 P fragment maps bijectively to PV A in the same lanes and remains live through consumption. A cross-thread remap at that handoff, a shared round trip, or spills falsify the proposed direct register path. The archived spill-free canonical compilations support testing the candidate under its guard. Runtime and speed are settled by M1.
