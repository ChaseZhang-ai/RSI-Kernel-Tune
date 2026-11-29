# FP16 GEMM milestone

## 0. Problem statement and target

- Compute the card matrix product in the caller's destination on the current stream. Use the frozen card workload set, integrity checks, and CUPTI device-window timing.
- The card's eager matrix product is the correctness reference. The archived B200 board `T_b` supplies the timing anchor. The shipped executable `prior/submission.py::run` supplies the matched architecture observations in the Worked Example.
- Target B200 SM100 under `prior/HARDWARE.md`. Use the locked GB300 runner for local mechanism and correctness checks, and official full-coverage B200 SOL for performance comparisons. The configured target uses the run's equivalence ratio and the archived device-window baseline.

target_ms: 0.0197063862
target_window: device

## 1. Problem contract (Math Spec)

- `run(A, B, C)` reads FP16 `A[M,K]` and `B[N,K]` and writes FP16 `C[M,N]`, where `C[m,n] = sum_k A[m,k] * B[n,k]`.
- Honor the supported tensor strides and leave an empty destination untouched. Use the card's eager result, tolerance, and integrity checks to judge equivalence.

## 2. Decision DAG + phase order

| Phase | Order | Gate |
|---|---|---|
| M0 | Recorded D0.3 KEEP → D0.4 resource-topology qualification → whole-machine smoke | M0-gate |

D0.3 is the existing runnable checkpoint. D0.4 appends its qualification on that tree. Collect matching normal-entry observations on the executable reference and the delivered tree using the same card workload, dtype, strides, seed, GPU, software, clocks and NCU window. Freeze the qualified topology when M0 closes. Only then may M1 begin. Pipeline depth and layout modes within the qualified access atoms are starting settings. Any later tuning requires its own planned decision.

## 3. Decision details

### D0.4 Qualify the D0.3 resource topology

- **Action** — Qualify the delivered CTA ownership, supply, accumulation and destination-store paths against the matched executable-reference resource and launch account.
- **Purpose** — Establish that full-K ownership eliminates the global partial-plane handover while preserving masked output coverage and B200 resource fit.
- **Trigger condition** — D0.3 has a full-card correctness KEEP and the timing archive lacks an executable resource signature. Complete this qualification before the M0 closing gate.
- **Cost** — Full-K CTAs traverse the entire reduction, trading narrower output tiles and more CTA owners for removal of the FP32 split planes and finalizer. Charge both operand rings, shared exchange and synchronization storage, register allocation and TMEM to the owning CTA, and aggregate those costs at concurrent residency.
- **Depends on** — Root on the recorded KEEP checkpoint in §2.

[VERIFY: ncu-direct] [SYNC: none] [GATHER: none] [PHASE: none]

**Ownership and precision.** Each GEMM CTA owns a disjoint destination tile throughout K, accumulates in FP32, masks the ragged M boundary and stores FP16 once. The single-row route owns disjoint output-column tiles and completes its FP32 vector reduction within the CTA. The executable reference's split routes use disjoint FP32 planes and a same-stream finalizer. For D0.3 the expected difference on those routes is one fewer launch and zero partial-plane storage. The wide GEMM and vector routes agree with the reference's one-launch ownership. The intermediate MMA-to-MMA operand ledger is empty. The carried FP32 accumulator is the MMA destination, and is never repurposed as an MMA operand. The CTA warps cooperate on loads and stores. The descriptor-operand lowering uses an elected MMA issuer and CTA-local retirement state, with no independently scheduled supply or drain warpgroup.

**CTA buffer inventory and access paths** [MEASURED, compiled IR and disassembly in the Worked Example].

| Path and owner | Write face | Read face and release |
|---|---|---|
| A and B operand rings, GEMM CTA | Cooperative global-to-shared asynchronous copies | The register-operand route reads via matrix loads into warp MMA fragments. The TMEM-accumulator route feeds the MMA through both shared descriptors. Reuse follows the consuming load or MMA retirement, respectively. |
| MMA retirement state, TMEM route CTA | Barrier initialization and MMA retirement arrival | The CTA waits on the matching phase before reusing the operand stage. A terminal wait precedes accumulator readback. |
| Output layout exchange, GEMM CTA where present | Register-to-shared matrix or vector stores of converted output | Matrix or vector shared reads deliver the store layout. The output exchange reuses expired operand storage and ends at the masked destination store. The per-route atom pairs are in the Worked Example. |
| Warp partial exchange, single-row CTA | Scalar shared writes of FP32 warp partials | Scalar shared reads complete the intra-CTA sum before FP16 conversion and destination store. |

**Issue order and segmented live sets** [MEASURED, compiled IR and disassembly in the Worked Example].

| Segment | Required order and live values |
|---|---|
| Prime | Issue the paired A and B copies before the first consumer wait. Address, predicate and stage state may coexist with the in-flight copies. |
| Register-operand steady state | Wait for the pair for the current K slice. Load operand fragments, update the FP32 register accumulator and refill the retired stage. Newer copies may be in flight during the current warp MMA chain. Keep only the current operand fragments and outstanding copy/address state alongside the accumulator. |
| TMEM steady state | Wait for the current operand pair, issue that slice's MMA chain into the resident FP32 TMEM tile, then wait on the earlier MMA that still owns the ring slot to be recycled. Address generation and copies into retired stages can overlap the current MMA chain. Keep descriptors, ring indices, phase and address state alongside the one TMEM tile. |
| Drain and store | Complete the final MMA and pending operand transfers before reusing their storage. Read back TMEM where used and end each FP32 fragment's live range at conversion. Carry the packed output and store addresses through any layout exchange and masked store. The vector route reduces its live FP32 lanes and warp partials before conversion. |

Use the compiled segment bounds in the Worked Example as the starting live-set caps. If local traffic appears, shorten obsolete address or operand lifetimes first, then check for an FP32 fragment surviving conversion. Residual spills, an early reuse event or a persistently oversized live set falsify the contract and go back to the M0 audit. A topology change would require separate pricing.

### M0 Gate

- [ ] **Whole-machine smoke prerequisite.** Record a GPU probe PASS for lowering and synchronized launch completion through the normal entry at every official workload, covering the vector, narrow GEMM, wide GEMM and ragged-tail cases.
- [ ] [VERIFY: correctness] Pass full-card correctness and integrity on the delivered tree. Verify ragged-row masking and destination continuity with changing inputs on the matched split-reference workloads.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct]. Count launches per call within the matched NCU windows from the Worked Example. On the reference split paths, require the measured one-launch reduction to a single owning GEMM. On the shared vector and wide-GEMM routes, require measured parity at one launch per call. An extra launch or a partial workspace falsifies full-K ownership. Confirm workspace absence and CTA tile ownership with a normal-entry GPU probe. Re-attribute a mechanism miss before closing, even when the timed result improves.
- [ ] [VERIFY: ncu-direct] Require `block_size` equal to warp width times the dispatched warp count and `grid_size` equal to the number of logical output tiles. At the starting settings, require zero `smem_static` and the per-route `smem_dynamic` footprint in the Worked Example. Require both local load and store sector counts to be zero. Use compiled metadata to check TMEM, allocation-rounded registers and concurrent CTA fit against the B200 ceilings. Any device-sized worker grid, split plan or per-SM scratch uses the positive `FK_TARGET_SMS` override clamped to the queried SM count and falls back to the queried count when the override is absent.
- [ ] Obtain GPU probe PASS for the compiled operand staging, slot retirement, live-set bounds, output exchange and final FP16 stores. Require the exact delivered export to compile for SM100 on each distinct card specialization. Report the device-window full-card geomean against the official anchor.

Record **PASS** with the observable and job. **DEFERRED** requires measured reachability under equivalent resources, measured non-response of available local levers with a mechanism explanation, and a named planned receiving gate with a falsification test. Dispose of unresolved applicable checks at M0 while no receiver is planned. **N/A** requires evidence of structural inapplicability and removal of the line. **INFEASIBLE** follows §6.

## 4. Known dead ends

The matched representative profile shows that removing the finalizer alone can leave a slower main GEMM. Use this observation to attribute the cost of the narrow route. Official B200 evidence governs any performance decision.

## 5. Global correctness / performance gate

- Run the frozen official checks for every workload with the card's existing tolerances, integrity checks and device timing window. A shape-scoped measurement supports attribution; full coverage determines eligibility.
- Evaluate each delivered specialization against the B200 resource envelope, including allocation granularity, concurrent residency and total HBM use. Verify the exact SM100 export and record official SOL by source digest.

## 6. Rules

- Preserve the card, correctness and timing protocol. Read the card, in-tree priors and certified hardware KB. Reuse code only under its license and run the shipped reference as delivered for measurements. Reject copied protected implementations and implementation bodies in the milestone.
- Choose delivery granularity within the DAG and file gates separately from decision delivery. Build-phase steps require compilation and a local probe. Record each post-green commit's measurement and source, rejecting regressions beyond noise per the policy. For a bundled commit, join the decision IDs with `+` and record the shared budgets and knobs. Mount high-risk launch mechanisms individually with smoke coverage. If a bundle fails whole-machine checks twice in succession, apply the policy's failure-triggered unbundling rule and clear all placeholders before closing the gate.
- Label observations with [MEASURED] and source, and predictions or derived limits with [ESTIMATE] and basis. Explain what each relaxed health limit catches and admits. Do not relax correctness or topology completion.
- INFEASIBLE requires a metric-by-metric reference and reachability counter-proof. Send the final ruling through meta as `cause_class: INFEASIBLE`.

### Tightness rules for performance metric lines

Performance metric lines may appear in early milestones in a relaxed form as health checks, but
**the comment must state what exactly is being caught and what is let through**; the tightened
version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
INFEASIBLE.

Performance relaxation during the rebuild phase is distinguished by companion group, not applied
across the board: **intermediate commits inside a companion group** (declared in the ledger) are
expected to regress (let through, not refined; the performance account is settled at the group's
end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can be
estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
this step before freezing, rather than letting it through and freezing.
**Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
implementation" cannot be told apart from "the concept is useless at this shape", so no forced
judgment — just A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid /
binary throughout, with no relaxed version and no deferral.

## Worked Example

**Card and timing** [MEASURED, `eval/leaderboard/problem.json`, `arch_baseline.json`, `student/governor_ledger.jsonl`, `prior/B200_CAMPAIGN.json`, `student/status.jsonl` and job 1795807770]. The card has 43 workloads with `N=4096` and `K=14336`. The official `T_b` device-span geomean is 0.0468682877 ms. The configured device-window target is 0.0197063862 ms. The public B200 leader is SOL 1.0. The best full-coverage seed, submission 107453, scored 0.30316 with all 43 timed. Submission 107470 is pending in the campaign input and uses a different persistent architecture. D0.3 commit `7660ce36851f25b8c3c4ea1bc93e4aa702cf378f` passed correctness for all 43 locally at a device-window geomean of 0.1051 ms.

**Matched executable evidence** [MEASURED, locked GPU job logs `/tmp/rsi-topology-XB2Lw8/{reference,delivered}-wl0.log` and archived D0.3 job 1795809135]. The measured control is the actual shipped `prior/submission.py`, SHA-256 `4b96bdc29ebae9bc815dd88b45df1850e53c9c0c2ffd89968f6e7d044c098956`, verified against submission 107453. The delivered source hash is `fe49f4842de15e8bd1c2741ea928a7caca7750fcdb4ae3add9c40f7f46714519`. Reproduce with separate source snapshots through the unchanged `gpu_entry.sh ncu`, setting `FK_LB_WORKLOAD_SCOPE` to the same workload on both. The paired wl0 reading uses the same GB300 at 1500 MHz SM and 3996 MHz memory, with eight profiled calls per side.

| wl0, M=256 | Executable reference | D0.3 |
|---|---:|---:|
| Launches per call | GEMM + sum of partials | GEMM |
| Main grid and block | 64 × 2 CTAs, 128 threads | 256 × 1 CTAs, 128 threads |
| Main dynamic SMEM | 122,896 B | 81,936 B |
| Main TMEM columns, from compiler | 256 | 32 |
| Main registers/thread, observed | 202 | 80 |
| Main spill load/store sectors | 0 / 0 | 0 / 0 |
| Main median tensor activity | 36.79% | 9.945% |
| Main median active time | 68.528 µs | 124.736 µs |
| Finalizer median active time | 7.184 µs | N/A |

The reference's two FP32 planes use 8 MiB at wl0 [ESTIMATE, plane extents × element size]. Shared memory permits at most one reference GEMM CTA and two D0.3 GEMM CTAs per B200 SM at wl0 [ESTIMATE, allocations above and hardware ceilings]. Tensor activity and time identify a follow-up question about work per CTA and operand supply. They are diagnostic readings because placement and work per CTA differ and official B200 timing is still required.

**Other route checks** [MEASURED, paired `{reference,delivered}-<workload>.log` in the same locked GPU run]. Each entry is backed by eight calls per side. The main kernels had zero static SMEM and zero local load and store sectors across the profiled calls.

| Workload | M | Launches per call, reference → delivered | Main dynamic SMEM bytes, reference → delivered |
|---|---:|---|---|
| wl32 | 4 | 2 → 1 | 61,456 → 32,768 |
| wl28 | 32 | 2 → 1 | 73,744 → 49,152 |
| wl36 | 35 | 2 → 1 | 98,320 → 61,456 |
| wl22 | 80 | 2 → 1 | 98,320 → 110,608 |
| wl34 | 1 | 1 → 1 | 32 → 32 |
| wl39 | 2053 | 1 → 1 | 131,088 → 131,088 |

**Delivered launch settings and compiled resource account** [MEASURED, D0.3 dispatch and paired SM100/SM103 compiler dumps `/tmp/rsi-topology-XB2Lw8/delivered-M*-sm{100,103}.*`]. A GEMM tile is shown as `TM × TN × TK`. Its grid is the product of the row and column tile counts. The entries use one full-K owner per output tile. The ordered M-group, compiler stages and lowered ring slots document the delivered starting configuration. Resource measurements are for the aligned card specializations.

| Route | Example M | Tile or vector work | Warps | M-group | Compiler stages / ring slots | Dynamic SMEM (B) | TMEM columns | Observed registers/thread |
|---|---:|---|---:|---:|---|---:|---:|---:|
| Single row | 1 | 2 columns × 2048 K elements | 4 | — | 1 / — | 32 | 0 | 68 |
| Smallest GEMM | 4 | 16 × 16 × 256 | 2 | 1 | 3 / 2 | 32,768 | 0 | 72 |
| Small GEMM | 32 | 32 × 16 × 256 | 2 | 1 | 3 / 2 | 49,152 | 0 | 96 |
| Mid GEMM | 64 | 64 × 16 × 128 | 4 | 1 | 3 / 3 | 61,456 | 32 | 32 |
| Larger narrow GEMM | 128 | 128 × 16 × 128 | 4 | 1 | 3 / 3 | 110,608 | 32 | 56 |
| Upper narrow GEMM | 256 | 128 × 32 × 128 | 4 | 2 | 2 / 2 | 81,936 | 32 | 80 |
| Wide GEMM | 2053 | 128 × 128 × 64 | 4 | 8 | 4 / 4 | 131,088 | 128 | 146 |

Dispatch selects the smallest matching upper bound among M=16, 32, 64, 128 and 256, with separate M=1 and M>256 routes. All GEMM kernels on the profiled card launch one CTA per output tile. The shared-memory account includes both FP16 operand rings plus 16 B of retirement state on the TMEM routes. Output layout exchange fits in the reclaimed operand allocation. At the starting settings, SMEM and register limits permit at most 7, 4, 3, 2, 2 and 1 resident GEMM CTAs per SM in increasing route order [ESTIMATE, B200 limits, compiled allocations, rounding, and SMEM reservation]. Recompute the strictest bound from actual compiled metadata on the delivery target. Validate all routes and both divisible and ragged row specializations.

All 43 card extents cross-compiled from the delivered source for SM100 and SM103 [MEASURED, `/tmp/rsi-topology-XB2Lw8/sm100-card-compile.log`].

**Access atoms and segmented liveness** [MEASURED, paired Triton IR/PTX and `nvdisasm` liveness dumps in `/tmp/rsi-topology-XB2Lw8`]. GEMM input writes use `LDGSTS` in both sources. The small register-MMA forms read the operand rings with `LDSM`. The remaining GEMMs use both operand descriptors in `UTCHMMA`, issued into one FP32 TMEM tile, with shared retirement state initialized and read by the CTA and signaled by `UTCBAR`. At wl0 the reference uses the same descriptor-MMA feed and drains FP32 into the split planes through `STSM` → `LDS.128`. The atom pairs below are from the compiled examples in the preceding table. The liveness columns take the maximum over all card workloads in each delivered route on SM100 and SM103.

| Delivered M route | Output exchange write → read | Setup | Operand issue and consume | Readback / convert / exchange | Store / exit |
|---|---|---:|---:|---:|---:|
| 2–16 | `STSM` → `LDSM` | 58 | 66 | 13 | 5 |
| 17–32 | `STSM` → `LDS.128` | 98 | 107 | 16 | 7 |
| 33–64 | Register layout to global store | 31 | 35 | 13 | 27 |
| 65–128 | `STS.128` → `LDS.128` | 57 | 67 | 23 | 56 |
| 129–256 | `STS.128` → `LDSM` | 65 | 87 | 39 | 60 |
| Above 256 | `STS.128` → `LDSM` | 81 | 78 | 134 | 76 |

The bounds are peak live GPR words per thread in the compiled segments, including accumulator words where they live in RF, and are therefore conservative caps on non-accumulator GPRs [ESTIMATE, measured liveness upper bounds]. Count uniform registers separately in the compiler ledger. The segment cuts are the first operand copy, the first accumulator readback or FP16 conversion, and the first destination store. For M=1, the FP32 vector/FMA phase peaks at 64 live GPR words, and the scalar `STS` → `LDS` reduction, conversion and store at 9 [MEASURED, same liveness dump]. At wl0, lowered IR shows that the current pair's copy wait precedes its MMA, the older pair's retirement wait precedes refilling that stage, and the terminal retirement wait precedes TMEM readback [MEASURED, paired compiler dumps]. One staged operand pair supplies the consumer's full logical K slice. The underlying instructions consume it in substeps.
