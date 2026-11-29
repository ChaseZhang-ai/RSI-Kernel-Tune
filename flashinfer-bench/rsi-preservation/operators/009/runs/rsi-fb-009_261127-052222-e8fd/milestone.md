# rsi-fb-009 milestone

## 0. Problem statement and target

- Operator — destination-passing dense FP16 GEMM with transposed weights and variable output row count. The frozen workload group and concrete dimensions are in the Worked Example.
- Correctness reference — the definition's eager `torch.matmul(A, B.T)` in `eval/leaderboard/problem.json`, judged by `eval/bench.py` and `eval/leaderboard.py`. `window.toml` fixes the call boundary from inputs A and B to caller-allocated C.
- Timing reference — [MEASURED] `arch_baseline.json` records **0.0200258202 ms** for the B200 SOL-ExecBench scoring baseline T_b, the geometric mean of per-workload device medians from the CUPTI kernel-span window. The local card does not retime that baseline. This run has no separate library timing baseline or reference NCU counters (`loop.toml`, `arch_baseline.json`).
- Target — the governor's configured device-time goal in `task.toml`, equivalent to approximately **2.316×** the measured T_b throughput [ESTIMATE, measured T_b divided by configured target]. Use the same workload group and timing window for the comparison.

target_ms: 0.0086476865
target_window: device

- Hardware envelope — [MEASURED, `prior/HARDWARE.md`, `target/B200.json`] local GB300 is CC 10.3 with 152 SMs and stock Triton 3.6.0. The official B200 is CC 10.0 with 148 SMs and fbtriton 3.7.1. The board locks graphics/memory at 1500/3996 MHz. Use the target specifications of 8 TB/s memory bandwidth and 256 KiB TMEM per SM for resource estimates. Query capability, SM count and launch resource limits on the active device. Build for the local device at runtime, check SM100 lowering, and qualify the source on the pinned B200 stack.

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Type and layout |
|---|---|---|
| A | `[M, K]` | FP16, rows hold activation vectors along K |
| B | `[N, K]` | FP16, rows hold weight vectors along K |
| C | `[M, N]` | FP16, caller-owned output with N as its last axis |

For every valid output coordinate, `C[m,n] = round_fp16(Σₖ A[m,k] × B[n,k])`. A and B are read-only and C is fully overwritten for every nonempty call. The card uses packed row-major tensors. The destination-passing entry point is `run(A, B, C)`.

## 2. Decision DAG + phase order

| Phase | Goal | Construction order |
|---|---|---|
| M0 | Qualify a runnable, single-launch-per-call architecture over the frozen workload group. The launch routes share the same destination and precision contract. | D0.1 → {D0.2, D0.3} → D0.4 → M0-gate. Confirm the provisioned routes in `kernel.py` against these decisions and record each completed decision. Submit the smoke certificate before the separate gate row. |

`prior/submission.py` and the provisioned `kernel.py` are byte-identical starting inputs. Their source supplies the route and resource choices. The current run has no student gate or probe reading. The board's timing baseline supplies the comparison clock and has no architecture counter profile.

## 3. Decision details

### M0 — Algorithm contract

#### D0.1 Destination and reduction ownership [VERIFY: correctness]

- **Action** — Preserve the destination ABI and give each output tile one owner for its full K reduction, with FP32 accumulation and a single FP16 output conversion. Use one Triton compute launch on each nonempty call and return immediately for an empty output.
- **Purpose** — Keep partial sums local to the owner, remove the need for a split-K merge, and make every route write the same C.
- **Trigger condition** — Every call through the frozen benchmark entry point.
- **Cost** — Tile-local reduction state remains live through the entire K extent. No inter-kernel intermediate or workspace is required.
- **Depends on** — none.

### M0 — Hardware architecture

#### D0.2 Pointer routes for narrow rows and descriptor-ineligible layouts [VERIFY: correctness]

- **Action** — Use the prior's direct FP32 vector reduction for the smallest packed row regime and a pointer-based FP16 tensor-core dot for the remaining narrow rows. Use stride-aware pointer GEMM for descriptor-ineligible layouts, with bounded output stores and neutral values for inactive reduction inputs. Launch geometry and starting values are in the Worked Example.
- **Purpose** — Give narrow outputs enough CTAs along N and preserve a portable path for layouts that cannot use the descriptors.
- **Trigger condition** — The narrow-row regimes or failed layout eligibility in the Worked Example. Check layout eligibility ahead of the row-count dispatch.
- **Cost** — Direct reduction rereads input elements across independent CTAs and uses FP32 arithmetic. Pointer GEMM carries predicates and retains one FP32 accumulator tile. Triton manages operand distribution and its scratch.
- **Depends on** — ⇐ D0.1.

#### D0.3 Weight-first raster for intermediate rows [VERIFY: correctness]

- **Action** — Use one CTA per output tile, a grouped M raster, and descriptor-fed FP16 operands with K contiguous at the interface. Compute the dot with weights as the left operand, restore the logical output orientation in the epilogue, and predicate the FP16 write to the live C rows. Tile regimes and starting values are in the Worked Example.
- **Purpose** — Keep output partial sums tile-local and expose independent N tiles to the scheduler while reusing each weight tile across the M group.
- **Trigger condition** — Descriptor-eligible intermediate row counts in the Worked Example on a compatible compiler/device.
- **Cost** — One FP32 tile of accumulator state per CTA, compiler-managed FP16 operand stages, and an orientation change before write-back. A supply stage covers one K tile of the logical dot.
- **Depends on** — ⇐ D0.1.

#### D0.4 Persistent Blackwell tensor-core route [VERIFY: correctness]

- **Action** — Use a single-CTA tensor-core tile with FP16 descriptor input stages and FP32 TMEM accumulation. Assign one resident-program sequence per launched CTA, with a dedicated load partition, MMA partition, and output partition. Use the grouped M raster and a stride of the launched grid through the output tiles. Drain FP16 output through a bounded, reusable epilogue slice. Use the Worked Example for topology parameters.
- **Purpose** — Overlap later operand supply with pending MMA work and overlap the preceding tile's output conversion/write-back with the next tile's accumulation.
- **Trigger condition** — Descriptor-eligible wide-row regime and a target/compiler that supports the route. Dispatch to the stride-aware pointer route when the required descriptor or specialized features are unavailable on the installed target.
- **Cost** — The operand ring and epilogue scratch consume shared memory. Accumulator slots consume TMEM. Live register values consist of descriptors/address state, the current epilogue slice, and synchronization state. Compare the compiled shared-memory allocation and launch metadata with the queried target limits and the budget in the Worked Example.
- **Depends on** — ⇐ D0.1, D0.2, D0.3.

### M0 resource-topology contract

- Synchronization ruling — D0.4 uses [SYNC: mbarrier-pipeline] for the operand ring and the accumulator-slot handoff. D0.1–D0.3 use [SYNC: none] for explicit cross-role handoffs. [GATHER: none] applies throughout because operand addresses follow affine tensor coordinates. [PHASE: none] applies throughout because there is only one MMA consumer partition on the specialized route.
- Intermediate consumption-path ledger — MMA-to-MMA intermediates: none. Each dot feeds its own accumulator and the final C epilogue. The explicit shared-memory faces below connect input or output storage to the corresponding consumer. The compiler owns scratch for the direct, pointer and raster routes.

| Face | Producer and write family | Consumer and read family | Lifetime and evidence |
|---|---|---|---|
| A operand stage | A in global memory, descriptor bulk copy | MMA shared-memory descriptor | Released after its MMA use retires. [ESTIMATE, prior source design] |
| B operand stage | B in global memory, descriptor bulk copy | MMA shared-memory descriptor in the required operand orientation | Shares readiness and retirement with its matching A stage. [ESTIMATE, prior source design] |
| FP16 output slice | Epilogue partition, distributed shared store after TMEM read and conversion | Descriptor bulk write to C | Reusable after the previous store has finished reading the slice. [ESTIMATE, prior source design] |

| Persistent segment | Issue and wait target | Concurrent live set |
|---|---|---|
| Operand supply | Prime the free ring slots before the first reuse wait. A reused slot waits for the previous occupant's retirement. The MMA waits for the current K tile's ready event while the load partition may issue later slots. | A and B ring stages plus address and phase state. Retiring a stage ends that operand pair's shared lifetime. |
| Tile MMA and handoff | The MMA waits on the previous occupant of its output slot before resetting that slot for the new tile. The output partition waits for the tile it is draining, which can be the previous tile relative to the MMA partition. | FP32 TMEM slots remain live until the output partition has read their final slices. The next tile can occupy the other slot. |
| Epilogue | Complete the previous bulk store's read of the shared slice before overwriting it. Drain the final write before the CTA exits. | One converted FP16 slice plus the corresponding shared scratch. Conversion ends the FP32 register-fragment lifetime for that slice. |

These issue relations are [ESTIMATE, prior source design]. Stage depth and swizzle mode are starting levers. A real launch across ring wrap and multiple output tiles is the falsification test for slot reuse and boundary coverage.

### M0 Gate — `M0-gate`

- [ ] **Whole-machine smoke prerequisite** — record a passing GPU smoke probe before submitting this row. Launch and synchronize every delivered route at actual card dimensions, covering the dispatch variants in the Worked Example, including a wide case with a partial M tile and repeated persistent iterations. For the pointer eligibility route, exercise a stride or alignment that selects it at card dimensions. Report launch-only results as `PROBE PASS max_diff=n/a`.
- [ ] **Correctness and ABI** [VERIFY: correctness] — the frozen card returns `correctness.pass` across the whole workload group. The probe for the pointer eligibility route also checks its emitted C against the same mathematical reference.
- [ ] **Mechanism-verification line — single-launch output ownership and persistent coverage** [VERIFY: correctness] — record a GPU launch/probe verdict using warmed calls with preallocated inputs and C. The activity trace must show one compute kernel and no inter-kernel reduction or workspace initialization per nonempty call [ESTIMATE, one owner per output tile]. For a wide case with more output tiles than SMs, the trace grid must equal `min(queried SM count, output tile count)` and be smaller than the tile count. Verify that the call writes the whole C against the reference, including the partial final tile. A full tile-count grid or a second compute kernel fails the line even if timing improves.
- [ ] **Mechanism-verification line — ring and output-slot handoff** [VERIFY: correctness] — this run lacks a measured `stall_barrier` range, so use a recorded probe verdict backed by the compiled Triton report and a GPU launch. Check that the report shows distinct per-slot ready/reuse synchronization and tile-completion/release synchronization. Exercise reuse of both rings on the actual wide tail case and compare its outputs with the reference [ESTIMATE, loop and slot counts in the Worked Example]. Report launch grid, shared-memory allocation and TMEM footprint with the probe. A missed dependency or out-of-envelope allocation keeps the gate open.

Record each gate line as one of the following.

| Ruling | Evidence and handling |
|---|---|
| PASS | Record a single line with `[MEASURED, job N]` and the reading. |
| DEFERRED | Require measured reachability within the reference's comparable resource envelope, measured lack of local response with a mechanism explanation, and a named planned receiving gate with a falsification test. The receiving gate inherits the line. Correctness and architecture completion require closure here. M0 has no receiving gate in this DAG. |
| INFEASIBLE | Follow §6 with a metric-by-metric comparison and a reachability counter-proof. |
| N/A | Remove a line when runtime evidence establishes that the workload makes the line structurally inapplicable. |

## 4. Known dead ends

None recorded. `run.log` reports exhaustion before evaluation because the milestone was absent. The initial status ledgers contain no correctness or performance rulings.

## 5. Global correctness / performance gate

| Signal | Requirement or diagnostic |
|---|---|
| Correctness | Against eager C, the frozen card requires at least 0.99 of elements to satisfy `abs(C - C_ref) <= 0.01 + 0.01 × abs(C_ref)` on each check [ESTIMATE, fixed thresholds from `SOL_TOLERANCE_DEFAULTS` in `eval/leaderboard.py`]. The judge also checks finite outputs and rejects an all-zero result against a nonzero reference. |
| Timing | Record the device-span median per workload and its group geometric mean. Compare against T_b and the configured §0 target in that window. The M0 gate closes on correctness and the verified architecture. |
| Resource and launch health | If the device trace shows extra work, check launch boundaries and output ownership. For a bad partial row tile, inspect descriptor bounds, C strides and masks. For a failed persistent launch, inspect the compiled resource metadata and then the last mounted mechanism. When NCU is available, use `stall_barrier` and tensor activity for attribution alongside the compiled wait targets. |
| Official qualification | Measure and validate the complete frozen group on B200. Keep the local SM103 result and the stock SM100 cross-compile result scoped to the device and compiler that produced them. |

## 6. Rules

- Deliver one decision or a dependency-ordered batch. Join bundled IDs with `+` and record their shared tile, resource and synchronization budgets. During build, use compile and local probe self-checks and record decision deliveries as NEUTRAL. Submit the whole-machine gate as its own row after the smoke certificate.
- For a newly mounted high-risk feature, smoke its real-shape launch before mounting the next one. If the same bundle FAILs twice in a row, unbundle it and isolate the failing mechanism with smoke probes. If a temporary conservative form is used in response to those failures, record `[PLACEHOLDER: D<x>.<y> → <real form>]` and `[RESTORED: D<x>.<y>]` upon restoration. Clear the placeholder ledger before gate closure. A reverted bundle is one record under the composite ID, with attribution to the combination. Retrying it unchanged requires a changed precondition.
- Measure each post-green delivery once and reuse a same-tree reading for a gate-only row when available. Refine independent improvements that regress beyond measurement noise before freezing. A declared companion group's intermediate deliveries can carry a measured regression until the closing gate, with the group and payoff step recorded in the ledger.
- Mark measurements with their source and estimates with their derivation. Keep correctness and architecture completion binary. For a relaxed early performance health check, specify the failure it catches, the range it allows, and the gate that tightens it. Rule any breach using the gate states. Use an A/B verdict when the expected effect is uncertain. Close every deferred line by the final gate.
- Use the frozen card, provisioned workspace, `prior/`, and the matching `hw_kb/triton/sm100/` tree. `prior/SOURCES.json` lists the prior source license as unknown, so its design can inform decisions and source copying requires permission from its license. Public material may inform independently written descriptions. Code seen online is forbidden in the milestone, KB and probes. Earn any new hardware certification through a GPU probe under the KB rules. Kernel implementation bodies and private oracle material are outside the milestone. The card's judge, timing wrapper and harness are frozen.
- Freeze the entry signature and resource topology when M0 closes. Deliver only the phases in the DAG. For an INFEASIBLE ruling, supply measured reference comparisons and a counter-proof through meta diagnosis. The driver accepts that stop only when reachability is BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, policy margin from template A.6].

## Worked Example

The card supplies FP16 `A[M,2048]`, `B[5120,2048]`, and `C[M,5120]` [MEASURED, frozen workload definition]. In card order `wl0`–`wl24`, the M values are **6, 1, 34, 17, 952, 16, 172, 16294, 12251, 64, 63, 2, 93, 4, 289, 5, 25, 8, 492, 14915, 32, 12853, 11006, 8828, 128** [MEASURED, `eval/leaderboard/problem.json`].

The choices below are [ESTIMATE, values extracted from the provisioned implementation]. Tile order is `(M, N, K)`. Stages are starting values. Packed descriptors require contiguous operands and output with 16-byte base alignment. The table assumes the active target supports the route.

| Route | Dispatch on M | Tile / epilogue slice | Warp roles and starting stages |
|---|---:|---|---|
| Stride-aware pointer dot | Descriptor-ineligible layout or feature set | `(32, 128, 64)` | 4 warps, 3 stages |
| Direct vector reduction | 1–2 | all live rows, 4 output columns and full K | 8 warps for one live row, 4 for two |
| Narrow pointer dot | 3–8 | `(16, 16, 128)` | 2 warps, 4 stages |
| Weight-first raster | 9–16 | `(16, 32, 256)` | 2 warps, 3 stages |
| Weight-first raster | 17–32 | `(32, 32, 256)` | 4 warps, 3 stages |
| Weight-first raster | 33–64 | `(64, 64, 128)` | 4 warps, 4 stages |
| Weight-first raster | 65–128 | `(128, 64, 128)` | 4 warps, 4 stages |
| Weight-first raster | 129–192 | `(64, 64, 128)` | 4 warps, 3 stages |
| Persistent | 193–384 or 769–1024 | `(128, 128, 64)` / 64 columns | 4 epilogue warps, 1 producer, 1 MMA, 5 stages |
| Persistent | 385–768 | `(128, 256, 64)` / 128 columns | 4 epilogue warps, 1 producer, 1 MMA, 4 stages |
| Persistent | above 1024 | `(128, 256, 64)` / 32 columns | 4 epilogue warps, 1 producer, 1 MMA, 4 stages |

- Grouped raster starting group height is 4 M tiles. The persistent route uses 2 TMEM accumulator slots [ESTIMATE, prior source design].
- For `wl7`, the example has 2,560 output tiles, 32 K slices per tile, and 148 launched CTAs on B200 [ESTIMATE, tile-count/grid formulas and target SM count]. At the starting depth, the operand ring wraps within each tile, and the accumulator slots are reused across tiles. The explicit FP16 buffers total 204,800 bytes before barriers, layout padding and compiler scratch, from `2 × 4 × (128 + 256) × 64 + 2 × 128 × 32`. The FP32 TMEM slots cost 262,144 bytes, from `4 × 2 × 128 × 256` [ESTIMATE, byte widths and tile extents]. Check actual allocation and legality in the compiler and smoke reports.
