# FP16 GEMM milestone

## 0. Problem statement and target

- Compute the destination-passing GEMM for the complete frozen card in eval/leaderboard/problem.json. Use the card's eager matmul for correctness, eval/bench.py for evaluation, and eval/ncu_run.py for scoped diagnostics.
- The official B200 SOL-ExecBench device-window anchor (CUPTI kernel span) is the board's T_b geomean of 0.04686828766748478 ms [MEASURED, arch_baseline.json]. The configured target below is the rounded T_SOL geomean [MEASURED, frozen card and student/governor_ledger.jsonl].
- Target B200 SM100/SM100a under prior/HARDWARE.md. Use GB300 SM103 for local correctness and diagnosis within B200 resource limits. Rank by official B200 results with full workload coverage.

target_ms: 0.0197063862
target_window: device

## 1. Problem contract (Math Spec)

- The destination-passing entry reads FP16 A[M,K] and B[N,K] and writes FP16 C[M,N] on the current stream. Each C[m,n] is the sum over K of A[m,k] times B[n,k]. Honor the card's tensor layouts and leave an empty output untouched.
- Use the card's tolerance, repeatability and input/output integrity judge.

## 2. Decision DAG + phase order

- **M0 — D0.7 → whole-machine smoke → M0-gate.** The existing D0.7 KEEP supplies the runnable checkpoint. Apply the qualification on that tree and close the standalone M0-gate before any M1 work.
- The board archive supplies timing and has empty kernel and NCU fields. The executable architecture reference is the SHA-matched full-coverage prior/submission.py, with its compiled signatures and scoped GB300 profiles. Use the exact candidate tree for the SM100 runtime verdict.

## 3. Decision details

### D0.7 Qualify the executable topology and the SM100 large direct launch

- Action: Freeze the checkpoint's vector, split producer/finalizer and direct GEMM topology after checking ownership, intermediate lifetimes, launch footprint and completion against the executable reference. [VERIFY: ncu-direct] [VERIFY: correctness] [SYNC: none] [GATHER: none] [PHASE: none]
- Purpose: Locate the first failing stage of the repeated official large direct runtime error and establish SM100 coverage before tuning. Use the full-coverage seed as the control. The Worked Example identifies the UUID, submissions and signatures.
- Trigger condition: Apply to the first runnable full-card checkpoint. Start with the repeated official large direct failure, then cover every dispatched route, including masked output rows and split handoffs. The existing upper split choice applies when its seed producer grid undersubscribes the effective SM count. Clamp a positive FK_TARGET_SMS override to the queried count and use the queried count when the override is absent or invalid.
- Cost: Vector reduction uses CTA scratch. Direct GEMM carries an FP32 TMEM tile through K. Split-K adds an FP32 workspace, a write and read of each partial, and a same-stream finalizer launch [ESTIMATE, ABI accounting]. Budget padded operand rings, completion state, runtime reservation, terminal scratch and hardware-rounded allocations against the concurrent B200 resource ceilings.
- Depends on: none.

**Ownership and handoff**

| Route | Work and destination ownership |
|---|---|
| Single-row vector | Disjoint output columns per CTA. FP32 register sums feed a CTA-local warp-partial reduction and an FP16 destination store. |
| Split GEMM and finalizer | Each producer CTA owns an output tile over a disjoint range of whole K beats. The ranges cover K exactly, with extra beats assigned to the earliest partitions. Weight is the left MMA operand. The producer overwrites every valid element in its dense split-major FP32 plane, with N contiguous and a plane stride of M×N elements. Keep the workspace live through the same-stream finalizer, which reads corresponding elements from every plane, sums in FP32 and converts to FP16 at the destination. |
| Full-K direct GEMM | One CTA owns each output tile, with grouped rasterization using the actual extent of the final M group. Activation is the left MMA operand. After FP32 accumulation over K, the CTA masks any partial rows and writes FP16 to the destination with no partial-plane allocation. |

**Intermediate consumption paths** [MEASURED, matched SM100a TTGIR, PTX and disassembly]

| Shared buffer and consumer | Owner and lifetime | Write atom | Read atom |
|---|---|---|---|
| Activation and weight tiles → GEMM | [SOURCE: smem] Separate padded FP16 CTA rings. Recycle a slot only after its previous consumer retires. | Asynchronous vector LDGSTS with activation row-tail predication | MMA shared descriptor |
| Completion phases → reuse and drain | [SOURCE: smem] CTA-local state from setup through terminal wait. | MMA completion arrival | Phase-targeted wait |
| TMEM handle → CTA | [SOURCE: smem] Compiler-managed allocation state during setup and release. | TMEM allocation publishes the handle in shared memory | CTA scalar shared load after synchronization |
| Split FP32 readout → plane store | [SOURCE: smem] Terminal CTA-local layout exchange after drain. | Matrix STSM | Vector LDS.128 |
| Direct FP16 readout → destination store | [SOURCE: smem] Terminal CTA-local layout exchange after drain and conversion. | Vector STS.128 | Matrix LDSM |
| Vector warp partials → column reduction | [SOURCE: smem] CTA-local scratch after register accumulation and warp reduction. | Scalar STS | Scalar LDS |

The FP32 GEMM accumulator stays in TMEM through K. The finalizer reads the planes directly from global memory. Addressing is affine and the compiler coordinates the cooperative CTA with its MMA issuer.

**Issue order and segmented live set** [MEASURED, matched SM100a TTGIR and disassembly]

| Segment | Required order and allowed coexistence |
|---|---|
| Setup and prologue | Initialize completion state and the TMEM allocation. Preload the starting pairs, activation then weight per pair. Wait for the first pair, issue its MMA and fill the spare slot during that MMA. Coordinates, masks, address state, staged operands and completion state may coexist. |
| Steady issue and refill | Wait for the current operand pair, issue its MMA, and check the earlier MMA's retirement phase before recycling its slot. Refill can overlap the current MMA. Live state comprises the TMEM tile, active and retiring descriptors, staged operands, phase state, masks and addresses. |
| Drain and writeback | Wait for final MMA retirement and drain operand copies before terminal shared exchange. Direct conversion ends the upstream FP32 readout lifetime. The split readout ends at the FP32 plane store. |

Use the Worked Example's segment caps and treat stage depths as starting values. If the build spills, shorten mask and address lifetimes first, then shorten readout and conversion lifetimes within the exchange. A persistent spill, refill before the prior reader retires, or readout before drain falsifies the contract.

**SM100 launch and completion**

- Run the repeated-failure UUID first through the normal destination-passing entry with the card's dtype, strides, allocation shifts and runtime prerequisites. Compare the exact candidate with the full-coverage seed. Reproduce the historical failed source hashes when available.
- Capture the SM100 route, actual grid, compiled resources, launch status and synchronized completion in an untimed diagnostic. Distinguish admission or JIT failure from asynchronous completion failure. Check SMEM opt-in, TMEM admission, grouped output ownership and destination bounds on the direct route. Synchronize the producer and finalizer separately in split smoke to attribute failures.
- Keep the official judge intact. Collect per-UUID and full-card official B200 results for the exact candidate before closing. Cross-compilation and GB300 smoke provide static and local evidence. The candidate's SM100 runtime verdict requires a result on SM100.

### M0 Gate

- [ ] **Prerequisite** — Record a passing real-shape whole-machine smoke probe on the evaluated tree. Lower and complete every dispatched route, including both launches for split-K. Prioritize the SM100 launch-and-completion check in the Worked Example.
- [ ] **Correctness and continuity** [VERIFY: correctness] — Pass the unchanged full-card judge, including the targeted UUID's official B200 result. For split-K, vary inputs and prior workspace contents and verify valid output. Repeated identical diffs on failed evaluations trigger a handoff check.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — A per-call trace must show one launch for vector and direct and an ordered same-stream producer plus finalizer for split-K [MEASURED, scoped reference and checkpoint profiles in the Worked Example]. Match the measured starting direct footprint and the split launch delta against the seed. Use compiler metadata or a probe verdict where profiling is unavailable. Record slot reuse and terminal drain in the accompanying probe.
- [ ] **Resource conformance** — Verify B200 admission and concurrent residency against the Worked Example and confirm zero local load/store spill sectors or zero compiled stack/local allocation for the starting configuration. An admission failure, missed completion, broken slot lifetime or unexpected handoff fails its line.
- [ ] **Four-state ruling** — Record PASS in one line with measured evidence. DEFERRED requires measured reachability on the reference in the same envelope, measured non-response with a mechanism explanation, and a named receiving gate with a falsification condition. A miss there requires a final ruling. Correctness and structural completion are binary. N/A removes a structurally inapplicable line. At the last gate close unresolved lines or pursue INFEASIBLE under §6. M0 has no absolute performance threshold.

## 4. Known dead ends

| Evidence | Failure | Retry condition |
|---|---|---|
| [MEASURED, official B200 submissions in the Worked Example] | The repeated large direct runtime error leaves coverage incomplete. The grader status leaves the failing launch stage open. | Reproduce the UUID on SM100 and capture admission and synchronized completion before attribution or M1. |

## 5. Global correctness / performance gate

- Keep the frozen workload group and its per-workload numeric and integrity checks. Default absolute and relative tolerances are 0.01 each, with matched ratio at least 0.99 [MEASURED, eval/leaderboard.py].
- Compare official full-coverage B200 device-window geomean with §0 and rank by official SOL. For a resource miss, inspect actual static/dynamic SMEM, rounded register and TMEM allocation, opt-in and admission. For a continuity miss, inspect address coverage, overwrite and stream ordering.

## 6. Rules

- Follow the DAG and use neutral compile/probe self-checks during M0 construction. Smoke-test runtime-sensitive mechanisms individually, submit each milestone gate as a standalone row and freeze the signature and topology at M0 closure. After green, measure each delivery. Declare coupled deliveries and expected intermediate regressions in the ledger and settle their payoff at the closing gate.
- If the same group fails whole-machine checks twice in a row, unbundle it before retrying. Record any temporary form as a placeholder with that failure trigger and restore the qualified form before closing the gate.
- Identify measured readings by source and mark estimates. Use permitted starting implementations and sources under their licenses. Keep kernel implementation bodies and copied online code out of the milestone. Retain the confirmed full-coverage B200 source during official evaluation.
- An INFEASIBLE ruling needs measured attempts and a metric-by-metric comparison showing why the line cannot be attained in the same envelope. A reference that reaches the line in that envelope rules out INFEASIBLE. Report the diagnosis to meta for the final disposition.
- An early performance health line must state what it catches and what it permits. Set tighter thresholds at the gate that can close them. Settle declared companion-group regressions at the closing gate. Refine an independently regressing implementation when a gain is expected. When the gain is unquantified, use A/B evidence. Correctness and structural completion stay binary.

## Worked Example

- **Card and budget.** [MEASURED, frozen card and prior/HARDWARE.md] N=4096, K=14336, FP16 input and output, 43 workloads. B200 limits are 148 SMs, 48 KiB default/static and 227 KiB opt-in per CTA, 228 KiB SMEM and 65,536 32-bit registers per SM, 255 registers/thread, 64 warps, 2,048 threads and 32 CTAs per SM, 1,024 threads per CTA, 512 TMEM columns per SM and 180,000,000,000 B HBM including harness and workspace with runtime headroom. The portable cluster ceiling is 8 CTAs. The GEMMs use single-CTA FP16 MMA with FP32 accumulation [MEASURED, SM100a PTX]. Normalize modeled FP16 capacity to B200 = 1.0.
- **Workload rows.** [MEASURED, frozen card] M is 136–256 and 72–128 in increments of 8, plus 1, 2, 4, 7, 8, 15, 16, 24, 32, 35, 40, 48, 56, 64, 70, 972, 2053, 2379 and 8192. The card supplies the exact ordering and UUIDs.
- **First runtime case.** [MEASURED, card and prior/B200_CAMPAIGN.json] wl40, M=8192, UUID 86b21a3d-66e2-4837-9e15-948f282ed2df, returned RUNTIME_ERROR in 107783 (0.283917 SOL, 39/43 timed) and 106689 (0.39931 SOL, 38/43 timed). Card contiguous element strides are A/B (14336,1) and C (4096,1). Use fresh shifted addresses and record actual alignment at launch. The later live result 107838 (0.228561 SOL, 35/43 timed) reported other UUIDs [MEASURED, live feedback]. Submission 107453 (0.30316 SOL, 43/43 timed) is the full-coverage control and its SHA-256 4b96bdc29ebae9bc815dd88b45df1850e53c9c0c2ffd89968f6e7d044c098956 matches prior/submission.py. The public leader is 1.0 SOL.
- **Direct check.** [MEASURED, matched compiler artifacts] At wl40, the seed and checkpoint f979ea6 both dispatch one 2048×1 producer grid, 128 threads per CTA, a 128×128×64 tile, M-group size 8 and a four-slot starting depth. Both SM100a specializations use 131,088 B dynamic SMEM and 128 TMEM columns, with zero stack and local allocation. With the 1,024 B compiled shared reservation, the B200 SMEM ceiling is one resident CTA/SM and the launch requires opt-in [ESTIMATE, compiled resources and B200 limits]. The official card anchors for this UUID are T_b=0.672371 ms and T_SOL=0.5316 ms [MEASURED, card]. The checkpoint passed this UUID and the complete group in GB300 job 1795829781 [MEASURED]. Its SM100 runtime result remains open.
- **Split check.** [MEASURED, GB300 jobs 1795829502 (seed) and 1795830306 (checkpoint), and matched SM100a compiler metadata] At wl0 (M=256), the 128-thread producer grid is 64×2 → 64×3, dynamic SMEM 122,896 → 81,936 B, and TMEM is 256 columns on both. The same-stream finalizer grid is 4096 → 1024, with 128 threads and zero dynamic SMEM on both. The checkpoint starts at two operand slots and has a B200 ceiling of two resident producer CTAs per SM after shared reservation and rounded register/TMEM accounting [ESTIMATE]. The K range partitions into 75/75/74 complete beats and workspace is 12 MiB [ESTIMATE, card dimensions, tile and FP32 ABI].
- **Vector and tail checks.** [MEASURED, seed GB300 scoped profiles] Vector wl34 uses one grid of 2048 CTAs with 128 threads and 32 B dynamic SMEM. Direct tail wl39 uses one grid of 544 CTAs with 128 threads and 131,088 B dynamic SMEM. Run these alongside the aligned direct and split probes.

| D0.7 starting route | CTA tile M×N×K or vector N×K | K splits / operand stages / M group | Dynamic SMEM B / TMEM columns |
|---|---|---|---|
| M=1 | 2×2048 | 1 / — / — | 32 / 0 |
| 2≤M≤16 | 16×64×128 | 2 / 3 / 1 | 61,456 / 32 |
| 16<M≤32 | 32×64×128 | 2 / 3 / 1 | 73,744 / 32 |
| 32<M≤64 | 64×64×128 | 2 / 3 / 1 | 98,320 / 64 |
| 64<M≤128 | 128×64×64 | 2 / 4 / 1 | 98,320 / 128 |
| 128<M≤256, seed grid reaches the effective SM count | 256×64×64 | 2 / 3 / 1 | 122,896 / 256 |
| 128<M≤256, seed grid below the effective SM count | 256×64×64 | 3 / 2 / 1 | 81,936 / 256 |
| M>256 | 128×128×64 | 1 / 4 / 8 | 131,088 / 128 |

The route table is [MEASURED, matched executable-reference and checkpoint dispatch and SM100a compiler metadata]. The seed supplies the upper two-split specialization. The checkpoint selects the three-split route for all upper split rows of the frozen card at the B200 effective SM count. All launch blocks use four warps, and split finalizers start with 256 or 1024 destination elements per CTA for two or three planes, respectively [MEASURED, matched compilation].

- **Segment budgets.** [MEASURED, SM100a/SM103 disassembly] Reference and checkpoint GEMM maxima across card specializations are 108/110/185 live 32-bit GPRs per thread for setup, streaming and terminal readout/store. The cuts are first asynchronous copy and first TMEM readout. Use caps of 112/112/192 including terminal fragments [ESTIMATE, rounded measured maxima]. Use whole-live-set caps of 72 for vector and 32 for finalizer [ESTIMATE, rounded disassembly peaks]. Compute occupancy using the separately measured compiler allocations.
- **Evidence files.** Matched SM100a/SM103 compilation covers all card workloads at /tmp/rsi-d07-topology.181oa6/compiled.jsonl with the associated TTGIR, PTX, cubin and liveness reports. Scoped seed profiles are /tmp/rsi-d04-topology.xI4CTc/reference-wl34.log and /tmp/rsi-d04-topology.xI4CTc/reference-wl39.log. Current job outputs are under .jobs/.
