# Forge teacher guidance for the repaired run

### M1 — Tune the large path inside its established topology

Keep the short/middle paths and the large presets' tile geometry, grid ownership and output drain while isolating each supply lever. Start with the same-device seed control and compare full-card CUPTI timing and local score under the same clock. Roll forward only from a repeatable win. D1.1 and D1.2 share operands and barriers but can each be priced separately.

### D1.1 — K-sector traversal

- Action: A/B the seed's tile-dependent K-sector rotation against ascending K from zero. Change the K coordinate stream in the producer only, keeping the issue ordinal and barrier epochs intact.
- Purpose: Test whether dephasing simultaneous requests improves supply or gives away weight-sector reuse on the locked B200.
- Trigger condition: M0 closes and the campaign bar has room. Test this first. The archived K-order probe is a draft without a GPU verdict.
- Cost: [ESTIMATE, ascending oracle `_stream` versus seed `_load`] The range is seed stride five or ascending stride zero for the tile-dependent rotation. Both process each K block once and use identical A/B sector coordinates per beat. Ascending traversal removes the rotation address work and increases same-sector concurrency. Keep the same ring bytes, consumer grain and output drain. [EXPR: A=Gluon constexpr K rotation stride {5,0} with the same tma.async_copy_global_to_shared surface; B=Gluon specialization with ascending K offsets and no rotation expression] Print the specialization and GPU-probe the paired logical K sequence. The distinct schedule itself is the acceptance observable.
- Depends on: ⇐ D0.4 D0.5 D0.6.

### D1.2 — Price adjacent lookahead depths

- Action: Price one adjacent ring-depth change at a time within the selected K traversal and fixed producer/consumer grain.
- Purpose: Improve overlap while making shared-memory and spill costs visible.
- Trigger condition: D1.1 has a verdict and the campaign gap remains. For the longer ring test one deeper stage if compilation fits and the schedule probe shows input starvation or a depleted lead. Test an adjacent shallower setting only on evidence that the revised schedule leaves slots idle or removes a measured resource constraint.
- Cost: [ESTIMATE, D0.5 payload formula and B200 per-CTA shared bound] The short ring domain is {3,4} and the long ring domain is {5,6,7}. One stage changes operand bytes by one A/B tile pair plus two barriers. The existing depths are the control. The next deeper short setting exceeds the per-CTA shared limit by operand bytes alone. The deeper long setting needs a compiler resource screen including barrier storage and zero spills. Earlier isolated halvings at the seed geometry are priced in §4. The source supply stage is consumed by one logical MMA beat. If the actual lowering or a future grain change breaks that relation, meta must price a joint stage/consumer-grain choice before opening another depth sweep. [EXPR: A=Gluon STAGES constexpr {3,4} or {5,6,7}; B=Gluon explicit allocation extents for shared operands and mbarrier arrays with the same ring schedule] Verify actual depth from the printed specialization and GPU lead/recycle probe. Use compiler metadata to price bytes.
- Depends on: ⇐ D0.5 D1.1.

### M1 Gate

- [ ] Public correctness and CUPTI device timing for every card workload. Retain the best certified tree when a candidate loses or lands within measurement noise.
- [ ] Performance ladder — full-card device geomean at or below **0.01047755330038524 ms** [MEASURED, ARCH_REF board T_b device parity from `arch_baseline.json`]. The driver's explicit stop threshold remains in §0. Compare a competitive candidate's per-workload SOL with the campaign floor using §5.
- [ ] Mechanism-verification line — D1.1 probe prints the selected K schedule and reports full unique matching K coverage with the expected issue order for that specialization. For a D1.2 change the compiler report must show one stage's expected direction and payload-sized shared-memory delta, zero spills and the GPU schedule probe must still PASS. [ESTIMATE, D0.5 ring formula and unique K partition] [VERIFY: correctness] If only the control survives, record measured A/B rejections and the control probe with the final verdict.
- [ ] All deferred obligations receive a final ruling. If timing passes while a mechanism line misses, attribute the measured gain before closing. If the campaign floor remains out of reach, route the full-card residual through §5 to meta for the next isolated foundation experiment.
