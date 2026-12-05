# rsi-fb-017 milestone

## 0. Problem statement and target

Implement fused ragged causal GQA prefill for the frozen SOL-ExecBench B200 group in the Worked Example. The correctness reference is the eager FP32 attention definition in eval/leaderboard/problem.json, exercised through eval/bench.py. The campaign objective is a top-ten official B200 v1.1 result by mean per-workload SOL. The verified December 6 cutoff is 0.934099. Qualify exact candidates through the central dispatcher after full local correctness and timing meet the live cutoff. The loop equivalence judge uses the full-group geometric mean of CUPTI device spans.

target_ms: 0.0001624965
target_window: device

- **ARCH_REF** — SOL-ExecBench scoring baseline T_b, device geomean **0.09606493986770405 ms** [MEASURED, arch_baseline.json, job unavailable]. This is the published scoring baseline. The configured device threshold above controls the internal Forge stop, and live mean SOL controls campaign qualification. Its independently supplied end-to-end figure is numerically identical [MEASURED, same archive].
- **REF_BASELINE** — exact seed #107655, **0.0097 ms** device and **0.0436 ms** end to end [MEASURED, job 1796493616, ref_baseline.json]. Use the matched window when reporting the product comparison. The T_b recording contains aggregate timing only. Neither archive supplies a measured topology or NCU signature. The collection oracle supplies architecture evidence at source level.
- **Timed boundary** — one call with Q, K, V, both live indptr arrays and scale, writing O and LSE. The matching boundaries in window.toml have no priced rebuild. Read offsets within the attention launch. The call pays for any host descriptor construction from live tensor metadata.
- **Hardware** — B200 CC 10.0 / SM100, 148 SMs, 8 TB/s nominal HBM, 256 KiB tensor memory per SM and 1500/3996 MHz locked clocks (card and target/B200.json). NVIDIA specifies 65,536 32-bit registers per SM, a 255-register/thread limit, and 228 KiB shared per SM / 227 KiB per CTA. Its GB200 Blackwell L2 capacity is 126 MB, used here as a capacity comparison. Nominal dense BF16 compute is about 2.5 PFLOP/s [ESTIMATE, half the target profile's 5 PFLOP/s dense FP8 rate], or a nominal BF16/HBM ridge near 313 FLOP/B [ESTIMATE, peak divided by bandwidth]. [NVIDIA Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html)
- **Source keys** — “collection” means the supplied Apache-2.0 submission.py; “review” means the supplied reference-review.md; “seed” means the initialized workspace kernel.py and its identical prior/kernel.py. The seed file has an Apache-2.0 SPDX header despite the unresolved manifest field.

## 1. Problem contract (Math Spec)

DPS interface — run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse). Q and O are flat token-major BF16 [Tq,Hq,D]. K and V are flat token-major BF16 [Tk,Hkv,D]. The two int32 indptr arrays each have shape [B+1] and independently delimit packed query and KV requests. The scale is an FP32 scalar, and LSE is FP32 [Tq,Hq]. The frozen tensors are contiguous. The direct routes accept strides.

For a request of lengths qLen and kLen, query token i and query head h attend to KV head floor(h / (Hq/Hkv)). Visible local key indices satisfy 0 ≤ j < kLen and j < i + 1 + kLen − qLen. The score s(j) is the real-valued QK dot times sm_scale. O is the softmax-weighted V sum rounded to BF16. LSE is log₂(Σ exp(s(j))), equivalently natural logsumexp divided by ln(2). A request with no queries writes nothing. Empty KV yields zero O and negative-infinity LSE. A completely masked row of a nonempty KV request produces NaN O and negative-infinity LSE in the eager definition. The card has equal local lengths and no such NaN rows. Keep the causal displacement in unequal-length probes and test read, score and store bounds independently.

## 2. Decision DAG + phase order

**M0 → M1.** M0 mounts the fused routes, using the seed for the direct regimes and the collection for the contiguous long regime. M1 prices the knobs of those routes on the same card. The long supply and consumer handoffs jointly deliver its overlap.

- M0 build order — D0.1 “freeze fused DPS and precision”, D0.2 “map live ragged tiles”, D0.3 “mount tiny paths”, D0.4 “mount short and streaming direct paths”, then D0.5 “mount descriptor supply” ⊗ D0.6 “mount two-beat long schedule” ⊗ D0.7 “mount rescale and epilogue”. Submit M0-gate alone.
- M1 order — D1.1 “price direct staging”, D1.2 “price long ring depth”, D1.3 “price long descriptor swizzle”, D1.4 “price short live-row normalization”. Submit M1-gate alone.
- Build self-checks are compile plus local probes. Mount descriptor TMA, cross-role handoff and runtime-sensitive role specialization one at a time with a smoke after each. A launch scaffold may compute fake data without write-back to isolate a runtime mount. Whole-machine numeric correctness is adjudicated at M0-gate.

## 3. Decision details

### D0.1 Fused dataflow and numeric domain

- Action — Fuse attention per nonempty call. Keep Q and its softmax/output state CTA-local while KV traverses the request. Write both destinations directly.
- Purpose — Eliminate a global score/probability matrix, expanded heads and a cross-kernel ABI.
- Trigger condition — Every dispatch route.
- Cost — FP32 row max, sum and output accumulation. Use BF16 operands with FP32 dot accumulation on matrix routes, including BF16 probability for the PV dot. Use FP32 arithmetic for SIMT dot/reductions. Round O at write-back and keep LSE in base 2. If the running base changes from m to m′, all old exponential weights gain the common factor 2^(m−m′), so apply that factor to both the old numerator and denominator before adding the new tile.
- Depends on — Root.
- [VERIFY: correctness] Base-2 internal state and base-2 FP32 LSE. Fold log₂(e) into the live scale once on the host for the long route (collection lines 430–437) and once per CTA in the direct routes. Reject a captured scale, FP16 accumulator state and any global intermediate or persisted schedule. Probe a changed scale and distinct input values.

### D0.2 Live request ownership and GQA grouping

- Action — Pack all sibling query heads sharing a KV head in one tensor CTA. Find its request by prefix scanning the live per-request query tile counts.
- Purpose — Reuse each KV tile across the sibling heads, with disjoint query/head writes at irregular request boundaries.
- Trigger condition — Tensor routes. For single-request short use the totals without an offset scan.
- Cost — One padded offset vector and owner selection per CTA. Read the selected KV start/end once, then use an affine interval. Launch the safe upper bound in the Worked Example and reject unowned CTAs. The source visits the largest causal windows first within each streamed request for load balance.
- Depends on — ⇐ D0.1.
- [VERIFY: correctness] Probe exact owner and destination coverage against a live-offset tile enumeration with changed request lengths. [GATHER: none] Offsets provide interval bases, with no indexed gather inside the contiguous feed.

### D0.3 Single-key and tiny SIMT routes

- Action — Use the seed's separate one-key copy and score task groups within one launch, and its one-warp row/head SIMT path for tiny visibility.
- Purpose — Avoid padding small dot/reduction work. With one visible key O equals V and LSE equals the scaled QK score in base 2.
- Trigger condition — The one-key and tiny predicates in the Worked Example.
- Cost — One warp per CTA. The seed uses the second grid axis to spread copy and score in the one-key route. The collection combines the two in one CTA per head (lines 29–38, 420–427). Tiny SIMT uses request-local visibility to mask K/V and reduce from FP32 scores and values.
- Depends on — ⇐ D0.1.
- [VERIFY: correctness] Check exact BF16 copy and independent changes to Q and V on the one-key route, and first/last causal positions on tiny SIMT. [SYNC: none] [PHASE: none] These are cooperative CTA reductions without a dedicated producer or second consumer wave.

### D0.4 Short matrix and direct streaming routes

- Action — Compute short requests in one QK/PV pair. In direct streaming, peel a fully visible unmasked prefix from a narrower masked diagonal suffix.
- Purpose — Pay softmax and memory work only where useful and keep tail masking outside the prefix pipeline.
- Trigger condition — Seed padded-key and mean-KV branches in the Worked Example. Live-half softmax applies only to a specialization whose query tile fills the lower half of padded MMA rows.
- Cost — Short live-half variants reduce only live scores and restore the padded M dimension with zero BF16 probabilities for the PV dot. Use a guarded row reciprocal in the live epilogue as in the seed. The direct prefix requires every key in each unmasked tile to be visible to the earliest live query. Bound suffix loads by the latest active query and mask scores per row. Q and one FP32 output tile persist across the iterations, with one current score/probability tile. The conversion retires the FP32 probability fragment before PV. Direct prefix num_stages is a starting value, tunable round by round in D1.1. The straight-line short pair has no streaming stage knob.
- Depends on — ⇐ D0.1 D0.2.
- [VERIFY: correctness] Probe row packing, odd Q tails, prefix/suffix coverage and denominator guards. [SYNC: none] [PHASE: none] Direct paths rely on cooperative compiler dependencies. Short has no prologue. In streaming, supply can prefetch through the compiler pipeline; softmax waits for that trip's QK, and reuse of the numerator awaits that trip's PV. The diagonal consumes its current tile.

| Intermediate → consumer | Actual MMA row × column → next A orientation | Ruling and falsification |
|---|---|---|
| Short QK score after softmax/BF16 pack → short PV | Packed query/head × key → packed query/head × key | Same orientation makes a register view a candidate. Both sources use tl.dot with a compiler-owned layout conversion and allocate no explicit probability exchange. Inspect compiler lowering and verify a row/key-coded PV canary. Cross-thread reshuffle, staging or spills falsify a pure register view; the source alone does not certify a bijection. |
| Streaming QK score through online update and BF16 pack → direct PV | Packed query/head × key → packed query/head × key | Same matched orientation and compiler-owned landing. Test successive tiles with distinct maxima and V patterns to detect row/key permutations and an incorrect prior-output rescale. Compiler-generated scratch is part of the resource bill. |

### D0.5 Long operand tiles and staged supply

- Action — Mount the collection's contiguous long path using the Triton Gluon descriptor/layout and warp-specialization surfaces. Use a stationary Q tile and a paired K/V ring with the layout in the Worked Example.
- Purpose — Hold Q across the stream and cover KV supply latency with matrix and reduction work.
- Trigger condition — The long layout/size predicate in the Worked Example. Confirm installed API, lowering and launch in the native card interpreter. The collection uses tma.async_copy_global_to_shared. Local Triton 3.9.0 rejects that spelling and exposes tma.async_load for the same descriptor transfer. [EXPR: A=tma.async_copy_global_to_shared(tensor_desc, coord, barrier, result) | none(Triton 3.9.0 reports the removed API); B=tma.async_load(tensor_desc, coord, barrier, result) | none(compile error or bulk-load footprint absent)] Use the installed supported spelling and check paired-byte completion in the GPU canary.
- Cost — One producer warp owns Q and K/V fills. Two stages and 128-byte swizzle are collection starting values, tunable round by round in D1.2 and D1.3. Supply and consumer use the same key extent per slot. Collection lines 208–219, 226–240, 344–360 and 397–408 specify these access families and lifetimes.
- Depends on — ⇐ D0.1 D0.2 | ⊗ D0.6 D0.7.
- [VERIFY: correctness] Descriptor canaries must preserve row/head/channel order and mask global/request tails correctly. [SYNC: mbarrier-pipeline] Pair readiness covers both bulk loads. The slot is free only after the PV consumer retires. [GATHER: none] Descriptor origins are affine within the live request.

| Shared inventory and endorsing feed | Ownership and lifetime | Write atom → read atom |
|---|---|---|
| Q, QK A [SOURCE: smem] | Producer fills once; matrix role retains through final QK | TMA bulk → MMA shared descriptor |
| K ring, QK B [SOURCE: smem] | Producer fills by slot; matrix reads a transposed view; slot stays paired with V until PV completes | TMA bulk → MMA shared descriptor |
| V ring, PV B [SOURCE: smem] | Producer fills by slot; previous-tile PV completion releases the slot | TMA bulk → MMA shared descriptor |
| Barrier words for Q, paired K/V, and score/probability/output handoffs | One Q-ready, four handoff barriers, and readiness/release per ring slot (collection lines 344–360) | Barrier initialization and arrival or TMA/MMA completion → phase wait; control only |

The SM100 Triton KB entries blackwell_tma_and_warp_specialize.md and gpu_probe_ladder.md give interface and probe guidance. Their pending-cert material supplies no measured timing or physical atom guarantee.

### D0.6 Long score-to-PV schedule and consumption

- Action — Separate matrix issue from online softmax. Advance QK by one tile relative to PV and retain its online output in the local tensor accumulator across the whole stream.
- Purpose — Let QK(i) overlap publication of P(i−1), and let the score(i) elementwise work cover PV(i−1).
- Trigger condition — D0.5's long route. Verify both the BF16 probability and FP32 score/output layouts. Review line 44 records the development interpreter's Triton 3.5.0 layout-helper difference, including get_tmem_32x32b_reg_layout when the newer helper is absent. Resolve by installed API and real-shape smoke.
- Cost — One dedicated matrix warp and four softmax warps (collection lines 375–383). The source has fixed tile-target handoffs and no separately exposed numeric wg_wait depth. Tune the expressible supply lead through D1.2; keep the matrix/softmax skew in this decision.
- Depends on — ⇐ D0.1 D0.2 D0.5 | ⊗ D0.7.
- [VERIFY: correctness] Pass multi-tile canaries with distinct tile values and forced changes to the running maximum. [SYNC: mbarrier-pipeline] [PHASE: none] The four softmax warps act as one reduction role. Two intra-role rendezvous per softmax trip ensure all score reads complete and all P writes publish (collection lines 259–265, 281–284).

| Intermediate → consumer | Actual MMA row × column → next A orientation | Ruling and falsification |
|---|---|---|
| Long QK score through softmax → long PV | Packed query/head × key → packed query/head × key | Same orientation. The source reads FP32 scores into its softmax role and lands BF16 P in a distinct tensor-memory tile consumed directly by PV (collection lines 232–240, 259–260, 281, 361–374). The role transfer and BF16 conversion give no pure register-view alias. The explicit long operand is tensor memory, a third path beyond shared staging and a register source. Verify compiled operand storage and tile-coded PV. An added explicit shared probability landing, global intermediate or misordered row falsifies this path. |

| Wait or launch phase | Current or preceding tile and overlap (collection lines 208–289) |
|---|---|
| Prologue | Producer issues Q, then up to S paired K/V beats before needing a released slot. Matrix waits for Q once and current K/V(0), then issues QK(0), with no PV on that first matrix iteration. |
| Matrix iteration i > 0 | Wait for current K/V(i) and for the score-read acknowledgement of QK(i−1) from the previous issue trip. Issue QK(i). Then await P(i−1), which can finish under this QK, and issue PV(i−1) with completion releasing its slot. |
| Softmax iteration i | Wait for QK(i), issued by matrix in its current i trip. Read the entire score tile before acknowledging release. Mask, reduce, exponentiate and update sum while PV(i−1) can run. After that work, if i > 0, wait for PV(i−1), issued in matrix iteration i after QK(i). Finish any rescale before publishing P(i). |
| Producer slot reuse | Wait for retirement of PV(i−S), belonging to an earlier key tile, before refilling K/V(i). |
| Drain | After the last QK, the matrix role waits for its final P and issues its final PV. The softmax epilogue waits for that final PV before loading the output. No final slot-release signal is required. |

### D0.7 Long rescale, live set and epilogue

- Action — Use the collection's guarded base-2 origin advance. Correct the previous numerator before publishing the current probability tile, and normalize once after the final PV.
- Purpose — Elide FP32 output transfers on trips with unchanged base and realize the D0.5 ⊗ D0.6 ⊗ D0.7 benefit. The gain is realized when this step closes P publication and output-accumulation handoffs with a real final drain.
- Trigger condition — On the long route change the running origin only when the tile maximum exceeds it, with the source headroom in the Worked Example. Await previous PV even if the correction can be skipped.
- Cost — The softmax role tests whether any row needs correction. Read and rescale the resident FP32 numerator only when needed. Retire FP32 score/weight state at BF16 pack and mask O and LSE by the current Q end. Collection lines 253–300 establish this sequence.
- Depends on — ⇐ D0.1 D0.5 D0.6 | ⊗ D0.5 D0.6.
- [VERIFY: correctness] Force both origin-changing and origin-stable trips plus an odd padded tail. Compare both outputs. [SYNC: mbarrier-pipeline] [PHASE: none]

**Segmented live-set contract** [ESTIMATE, D0.5–D0.7 shape × dtype bill]. One score, one BF16 probability and one FP32 output tile each have distinct local tensor storage. Segment A co-locates score(i) or its FP32 weight successor with row max/sum, alpha and indexing under PV(i−1). Retire logits as weights form. Segment B permits one temporary numerator fragment on the correction path after the previous-PV wait and holds P(i) for packing. Two fully materialized FP32 tiles would average 256 words per softmax lane before scalars; use the non-accumulator cap and bounded numerator account in the Worked Example. The BF16 conversion ends the FP32 weight lifetime. The rescale fragment retires before P publication. With excess register demand, first shorten score, layout and index lifetimes, then bound numerator load/rescale to smaller channel fragments if necessary. Persistent spills after those steps falsify the budget and go to meta for a topology amendment. Preserve the wait targets throughout.

### M0 Gate

- **Entry prerequisite** — whole-machine smoke PROBE PASS for all delivered routes at real specializations, including a long walk and odd tails. Compile alone is insufficient. Clear all placeholders before the separate acceptance row.
- [VERIFY: correctness] **D0.1–D0.4, D0.7** — full card PASS on O and LSE and pass live-offset, scale and tail canaries. In particular, verify the FP32 online state and base-2 FP32 LSE against the same eager outputs after an origin change.
- **Architecture conformance, D0.1–D0.6** — scoped CUPTI plus actual kernel launch metadata asserts kernel_count = 1 per nonempty call, block_size and grid_size from the Worked Example [ESTIMATE, source-derived launch formulas]. For D0.5–D0.7 record compiled shared total or smem_static + smem_dynamic, and account for the exact logical starting inventory before allocator padding. Verify the two operand families and distinct probability landing through compiler artifacts and the ordered-layout canary. Check regs_per_thread <= 255 and spill == 0 where reported [ESTIMATE, hardware limit and D0.7 no-spill resource contract]. Extra launch, wrong role geometry, unexplained explicit storage or spills after the yield ladder falsify the contract. ARCH_REF supplies no measured launch/resource signature. Apply these starting predicates at M0 only.
- **Mechanism-verification line** — [VERIFY: correctness] long-path GPU PROBE PASS for one QK and one PV beat per walked key tile, a one-tile QK lead and zero early ring reuses [ESTIMATE, D0.5–D0.7 source schedule]. In a scoped diagnostic build, capture production/consumption tile IDs at handoffs, and check one-, two- and at least three-tile sequences with distinct V patterns, a base change and an odd tail. Check both matrix chains and accumulator dtype in compiled output. Use the uninstrumented build for timing. A correct timing result alone cannot attest either chain or the wait targets.
- **Evidence boundary** — there is no absolute performance gate at M0. There is no measured ARCH_REF topology signature and no NCU path to anchor tensor_pct, stalls or wavefronts. Record these evidence gaps. The canary above verifies concrete wait relations without claiming a tensor-active percentage.

### M0 advisory diagnosis

The stall_barrier signal for D0.5–D0.7 is unavailable in this run [VERIFY: none]. If a later read exists and barrier share is high, inspect wait targets and confirm a chain is issued between the relevant issue and wait before attributing stalls to supply. A cold CUPTI A/B with a probe-only drained schedule can price overlap after the canary. A delta inside noise leaves price unresolved.

### D1.1 Direct prefix pipeline depth

- Action — Price the seed's direct prefix staging against adjacent legal values in the Worked Example.
- Purpose — Hide affine loads without increasing spill or reducing useful occupancy.
- Trigger condition — First green and an exercised direct route with a nonempty prefix. Fix all tiles, warps, layout, masking and grids.
- Cost — Extra stages may increase shared allocation and register demand. Compare cold device spans on the affected route and full group. [EXPR: A=num_stages launch keyword; B=tl.range(..., num_stages=...) prefix-specific keyword | none(compile error or unchanged staged lowering)]
- Depends on — ⇐ D0.2 D0.4.
- Evidence — Print actual compiled launch options and prefix pipeline lowering, and rerun the prefix/suffix canary. Distinguish accepted stages from a knob the compiler ignored.

### D1.2 Long ring depth

- Action — Price the adjacent legal ring depth at fixed full-tile producer and consumer granularity.
- Purpose — Trade producer lookahead against shared occupancy/resources without moving a wait target.
- Trigger condition — D0.5–D0.7 pass. Compare the starting depth and one deeper candidate after compiled-resource and real-shape smoke checks. Rule out depth one analytically: fill(i) would wait for PV(i−1), which cannot issue before fill(i) completes.
- Cost — An additional slot is one K/V pair and two barrier words. Retain only a correct, faster form outside noise. [EXPR: A=STAGES: gl.constexpr paired slot count; B=none(tl.range(..., num_stages=...) has no verified explicit readiness/reuse footprint for this schedule)]
- Depends on — ⇐ D0.5 D0.6 D0.7.
- Evidence — Print chosen depth and shared footprint and check the first recycled slot in a walk of at least depth plus one tiles.

### D1.3 Long descriptor layout mode

- Action — Price the original shared swizzle against one narrower mode in the same NV MMA shared layout family.
- Purpose — Adjust shared feed efficiency with descriptor atom families fixed.
- Trigger condition — D1.2 resolved and the alternative compiles and passes ordered Q/K/V and PV layout canaries at the retained depth.
- Cost — Same logical bytes. Reject an illegal layout, wrong order or no gain outside noise. [EXPR: A=gl.NVMMASharedLayout(swizzle_byte_width, element_bitwidth, rank=...); B=tl.make_tensor_descriptor with compiler-managed layout | none(no independently verified swizzle or a changed access family)]
- Depends on — ⇐ D0.5 D0.6 D1.2.
- Evidence — Print the actual compiled operand layouts and descriptor settings. Confirm the measured candidate changed the layout. No NCU bank/wavefront band is available.

### D1.4 Short live-row normalization

- Action — Compare the seed's guarded row reciprocal against the collection's guarded row division at fixed tiles and active-row footprint.
- Purpose — Remove repeated divisor work across the output channel dimension.
- Trigger condition — Each half-live short specialization. Price the two key widths independently and time all peers before the full-group comparison.
- Cost — Approximation or broadcast may erase the gain or raise error. Keep the faster correct form, retaining the existing form if unresolved. [EXPR: A=FP32 x / y with the guarded row denominator | none(lowering emits no shared row reciprocal); B=tl.inline_asm_elementwise using seed's rcp.approx.f32 | none(compile error or shared reciprocal footprint absent)]
- Depends on — ⇐ D0.1 D0.4.
- Evidence — Inspect the lowered reciprocal and expanded use across columns, and test guarded normalization on changed scores and odd tails.

### M1 Gate

- [VERIFY: correctness] Both outputs PASS the complete card and every workload times in the device window.
- **Performance ladder** — device geomean ≤ **0.09606493986770405 ms** [MEASURED, ARCH_REF device reading from arch_baseline.json, job unavailable, throughput parity]. Apply the measured post-M0 watermark ratchet to the priced candidates. Report full-group and per-workload device medians and SOL for ranking. Report the product comparison separately.
- **Mechanism-verification line** — D1.1–D1.4 show their actual chosen options/lowerings in jobs, plus canary PASS. In the long canary, selected depth S produces exactly S distinct slots before the first reuse with zero early-reuse events [ESTIMATE, D0.5–D0.6 allocation and retirement schedule]. On the retained reciprocal route, verify one FP32 reciprocal per live row reused across the output channels [ESTIMATE, D1.4's explicit operation and broadcast]. If division wins, record its actual lowering and canary instead. For layout changes attach the ordered operand probe and compiled layout. A latency pass alone cannot close a missing mechanism reading.
- Give every applicable or validly deferred line a final ruling. After the listed domains finish, return a remaining gap to meta with the largest SOL deficits, mechanism misses and job IDs. When a fully swept lever loses at the oracle setting and the gate still misses, open a paired supply/consumer verdict experiment through meta. Failure to move the named metric after the coupled form lands falsifies the coupling. Send a topology winner back to M0. The remaining gap belongs to meta when v1 runs out of planned decisions.

## 4. Known dead ends

| Decision or bundle | Observed symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| — | No student trajectories to harvest at v1. | — | — |

The historical 35-token failures have no established cause. The exact seed passed that group on assigned B200 [MEASURED, job 1796493616]. Use FK_LB_WORKLOAD_SCOPE to isolate the first failing stage, then replay the entire card for acceptance.

## 5. Global correctness / performance gate

The SOL judge requires each destination to match at least 0.99 of comparable elements with abs(error) ≤ 0.01 + 0.01·abs(reference), per eval/leaderboard.py and the card's defaults. It allows coincident negative infinity, otherwise expects finite data, and rejects all zeros against a nonzero reference. Exercise both destinations, all judge rounds and every workload. At a mismatch check ownership and write coverage, right-aligned causal bounds, scale/base and then online rescale and BF16 probability rounding.

Use locked-clock cold CUPTI with the card protocol. KEEP and stop use raw device geomean. For board attribution use the card’s mean of per-workload SOL, 1 / (1 + (T_k − T_SOL)/(T_b − T_SOL)) for the card's positive reference gaps. Compare the full-group candidate with the same-card direct seed. The review identifies the long cases and the 18-/35-token cohorts as opportunities; its GB300 comparisons only prioritize the B200 tests. Probe diagnostics provide no timing claim.

| Symptom | Check in order |
|---|---|
| Long launch, hang or wrong tail | Installed descriptor/layout API, compiled resources, actual request bounds, then D0.6's waits and phase parity. |
| Long slowdown or elevated barrier stalls where observable | Check current/previous waits first, then issue-to-wait separation, stage fit and spills. |
| Matrix route is correct but slow | Confirm both BF16 tensor chains and FP32 accumulation in compiler artifacts, then check local-memory growth and unnecessary exchange. |
| Short latency or peer-only failure | Check active-half packing, reciprocal guard and odd tails. Separate compile, launch, sync, correctness and timing stages in fresh scoped processes, then recheck all peers. |

## 6. Rules

- **Delivery.** Choose any dependency-respecting commit granularity. Before first green, substeps use local probes and NEUTRAL records. After green, measure each delivered commit once. Submit each gate in its own row. A same-tree notes-only post-green closure may reuse KEEP, and a delivery declaring [CLOSES: M<k>-gate] may supply that separate row's reading.
- **Companions and ratchet.** Join bundle decision IDs with + and record shared knobs and budgets. For stepwise companion delivery, write “part k of n” first, with n ≤ 4 per template. Post-green intermediate parts must compile and pass correctness. Settle performance when the group is whole. Outside a declared group, retain improvements and treat differences inside measured noise as unresolved. The template uses about ±1% as a guide. Record a reverted bundle under its composite ID. Retry by unbundling or recording a changed precondition. A failed bundle alone cannot attribute its failure to one member.
- **Failure response.** If the same bundle fails whole-machine twice, unbundle. Only under that trigger may a high-risk member temporarily use the proven direct route to isolate the failure. Start conservative change records with [PLACEHOLDER: D<x>.<y> → <real form>], restore members individually with a smoke and [RESTORED: D<x>.<y>], and clear the ledger before acceptance.
- **Freeze.** Freeze the DPS signature, numeric domain and resource topology at M0 close. M1 changes only named levers. Starting resource predicates apply once. Meta owns any topology amendment.
- **Evidence and access.** Mark measured numbers with job provenance and estimates with their derivation. The provided oracle/review, authorized card, local priors and public material are readable. Apache-2.0 local code may be reused with its notices and attribution. Write mechanisms from public material independently and certify hardware through the SM100 Triton KB probe rules. Kernel bodies stay out of this document. Reject copying online code into the milestone, KB or probes, access to harness-sealed data, workload-ID routing, persisted offset values, hidden work, embedded answers, or judge/timer manipulation.
- **Four states.** PASS is one line with its measured job evidence. N/A removes a condition whose structural inapplicability first surfaced at runtime. DEFERRED needs all three: reference reachability in the same resource envelope (or analytical fallback where policy allows), measured local nonresponse with explanation, and a named later gate and lever with a falsification clause. Reissue all conditions on any hand-down. Correctness and structural completion stay rigid. A later nonresponse falsifies the attribution and ends that line in PASS or INFEASIBLE. INFEASIBLE requires metric-by-metric comparison and reachability counter-proof. Only meta diagnosis cause_class: INFEASIBLE can stop the loop under the policy's BLOCKED and floor_opt > target × 1.20 requirements. A reachable measured reference with the same resources is evidence to keep fixing. The driver owns stopping.
- **Mechanism vs timing.** A pass on latency with a mechanism miss requires re-attribution before closing. Unavailable counters or reference signatures are recorded as evidence gaps. Run the scoped compiler/GPU checks in §3.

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

### Fixed card group and launch values

Card facts from eval/leaderboard/problem.json and its live offset tensors. All rows have Hq=32, Hkv=8, D=128, grouping 4, BF16 Q/K/V/O, FP32 LSE/scale and right-aligned causality. Both local lengths match on the card. Workload labels are for measurement and diagnosis.

| Workloads | Tq=Tk | B | M0 route |
|---|---:|---:|---|
| wl1, wl7, wl13 | 1 | 1 | One-key split |
| wl0, wl6, wl12 | 7 | 1 | Tiny SIMT |
| wl10, wl11 | 18 | 1 | Short N=32, half-live |
| wl2, wl8, wl9, wl14, wl15 | 35 | 1 | Short N=64, half-live |
| wl17, wl18 | 71 | 1 | Short N=128 |
| wl3 | 81 | 2 | Short N=128 |
| wl20 | 92 | 5 | Short N=128 |
| wl16 | 982 | 15 | Direct streaming |
| wl4 | 13,557 | 25 | Long contiguous |
| wl5 | 12,845 | 36 | Long contiguous |
| wl19 | 12,571 | 10 | Long contiguous |

Let U(t) = floor((Tq+(t−1)B)/t). Adding at most t−1 ragged pad tokens per request before division bounds the number of request-local query tiles. Eight groups correspond to the eight KV heads. A tensor CTA packs row 4i+j for local query row i and sibling head j. Dispatch in table order after the empty-Q no-launch case. These are source-transcribed values [ESTIMATE for projected B200 launch footprint, with no measured ARCH_REF topology signature].

| Predicate | Collection call-site values | M0 build values and grid |
|---|---|---|
| Tq=Tk=B=1 | (32) grid, one warp, combined score/copy (lines 420–422). | Seed grid (32,2), one warp = 32 threads, stage 1. Head axis first, score/copy second. |
| B=1, Tq≤35, 0<Tk≤8 | (Tq,32), one warp, N=power-of-two ceiling of Tk (lines 424–428). | Same, with 32 threads and seed stage 1. The card uses N=8. |
| Tq≥4096, Tk>0, all tensor args contiguous | MT=32 query tokens, BN=128, S=2, base-2 margin 8.0 (lines 430–437). num_warps=4 on the default softmax partition (397–408) plus one producer and one matrix warp (375–383). | Same. Grid (8U(32)), group fast. Six active warps across three roles are declared in source. Local Triton 3.9.0 SM100 cross-compilation of the three batch specializations with only the renamed TMA API generates an eight-warp block, 256 threads [MEASURED, local compile-only metadata and PTX, no GPU job]. Accept the loaded compiler’s matching specialization geometry via launch metadata and record any different padding with its compiled role allocation. QK and PV logical (M,N,K)=(128,128,128), BF16 inputs/FP32 accumulation, TCGen05 tile 128×128 per beat with BF16 K quantum 16. Q descriptor tile [32,1,4,128], KV tiles [128,1,128] per operand per slot; Q rank 4, KV rank 3, 16-bit element swizzle at 128 bytes. Grid sizes wl4/wl5/wl19 are 3576/3488/3216 by U(t). |
| Tq≤128, 0<Tk≤128 | M=16, N=max(16,power-of-two ceiling of Tk), t=4, grid (U(4),8), 4 warps, stage 1, and bound loads by visible union for Tq>64 or B>1 (lines 444–451). | Seed _SHORT_LAUNCH lines 17–23. N=16/32/64/128 → t=4/2/2/4 for B=1, otherwise t=4. Warps 2/2/2/4 = 64/64/64/128 threads, stage 1. Grid (U(t),8), token tile fast. Limit K/V loads to visible union on all short branches. Logical QK (16,N,128), PV (16,128,N). t=2 uses eight live score rows, with P padded to M=16. |
| Other nonempty inputs | M=64, t=16, prefix/diagonal widths 64/32, grid (8U(16)), 4 warps, stage 2 (lines 454–459). | Seed _RAGGED_LAUNCH lines 24–28. M=64, t=16, four warps = 128 threads. If Tk≥256B, widths 128/64 and stage 1. Otherwise 64/32 and stage 2; wl16 takes this route. Grid (8U(16)), group fast. Logical QK (64,N,128), PV (64,128,N) at the current segment's N. |

The direct prefix rounds the earliest live query's visible key count down to a prefix tile boundary. The suffix stops at the latest active query's visible key count. Long descriptor loads at a request boundary can fetch adjacent request rows within the global extent, with those logits masked from the weights by the request-local causal limit. Global descriptor bounds handle the physical tail. Use real finite card inputs for the tail smoke and preserve the direct route for layouts that do not qualify.

### Starting budgets and bounded lever domains

- **Shared** [ESTIMATE, logical shapes from D0.5] — Q=32,768 B, K=32,768 B and V=32,768 B per stage. At S=2, BF16 payload is 163,840 B. The 1+4+2S 64-bit barrier words add 72 B before alignment, giving 163,912 B logical. Local Triton 3.9.0 reports 164,156 B shared after the TMA API rename for all three long batches [MEASURED, local compile-only, no GPU job]. That is 244 B beyond the logical inventory. Check native compiler overhead separately. The compiled launch option named num_stages is independent of the explicit ring constexpr S. Two such CTAs exceed 228 KiB/SM. At S=3 logical subtotal is 229,464 B, leaving 2,984 B below the 232,448 B/CTA limit for allocator overhead. S=4 exceeds that cap before alignment.
- **Local tensor storage** [ESTIMATE, D0.6] — 64 KiB score, 32 KiB P and 64 KiB numerator, totaling 160 KiB logical. Account for allocation granularity within 256 KiB/SM. The same local SM100 cross-compile reports 512 tensor-memory columns [MEASURED, local compile-only, no GPU job]. The physical atom chosen for a direct tl.dot is compiler-owned; inspect compilation rather than extrapolating from the long route.
- **Long live registers** [ESTIMATE, D0.7] — 128×128 values over 128 softmax lanes average 128 words/lane per FP32 tile or 64 words for tightly packed BF16. Non-accumulator working-set cap is 160 words per softmax lane, accounting for 128 score/weight words and a 32-word scalar/index/layout allowance. A temporary numerator segment has at most the remaining 95 words with that full allowance and the 255-word ceiling. Check actual allocation and spill under the segment budgets.
- **D1.1** [ESTIMATE, seed depth 2 ± one] — depths 1, 2, 3 at the exercised 64-key prefix. The wider direct route starts at seed depth 1 and is unexercised in this card.
- **D1.2** [ESTIMATE, shared bill and D0.6 dependencies] — depths 2 and 3 if the compiled allocation fits. One slot causes a dependency cycle at the fixed skew. No shape or stage granularity change.
- **D1.3** [ESTIMATE, adjacent candidate layout] — 128-byte source layout versus 64-byte candidate, subject to the legal TMA/MMA atom pair and order canary. D1.4 covers only the N=32 and N=64 half-live routes.

### Compulsory traffic and dispatch ruling

[ESTIMATE, card offsets and tensor shapes] With equal local lengths L_b, useful matrix work is 4·Hq·D·Σ L_b(L_b+1)/2 FLOPs. Compulsory traffic is Tq·(4·Hq·D+4·Hq)+Tk·4·Hkv·D+8·(B+1) bytes, excluding scalar launch metadata. Long cases give about 175–180 GFLOPs, 643–687 FLOP/B and 51.5–55.5 MB of unique KV. wl16 gives 1.72 GFLOPs, 85 FLOP/B and 4.02 MB unique KV. Other cases have at most 0.38 MB unique KV. Without reuse, each long request implies about (L/t+1)/2 average logical KV scans over its query tiles before rounding. A 2,580-token request and t=32 therefore imply about 41× CTA KV fetches, with no measured DRAM amplification. The long shapes are above the nominal dense compute ridge and the unique KV is smaller than the published Blackwell cache comparison. The short/mid cases are below the ridge with much smaller KV. There is no evidence of load-bearing residency. Keep the source's larger-window-first schedule for load balance and omit a residency acceptance line.
