# Independent teacher reconnaissance

The shipped Codex backend completed a separate teacher turn with requested model `gpt-6.2-sol` at medium effort. This code-free guidance precedes the native measured loop and records hypotheses for its milestone. No student turn or GPU measurement occurred.

### Archive evidence

Public B200 first place is #65331. Former leader #104768 is disqualified. Exact-seed standalone #106241 completed all 14 workloads, while exact-seed collection child #107122 completed 13 of 14. Other archived runs report undiagnosed runtime errors at batches 24, 256, 2,048, and 2,528. The cause remains open.

CPU-only SM100 compilation of the aligned 32-row tile emitted 9 wide global load sites and 8 wide store sites. Without stronger pointer alignment information it emitted 72 scalar load sites and 64 scalar store sites. These are static instruction counts. The GB300 screen gives directional context for tile choices, and its paired results flag 65,016 for a B200 recheck.

### Ranked B200 hypotheses

1. **Streaming vectorization and tail predication.** At 49,532 and 65,016, hold tile geometry fixed and vary pointer alignment and row predication independently. Compare the existing masked launch with full interior tiles and a guarded tail in the same launch. Check native memory instruction widths and counts, then compare paired cold-L2 CUPTI results. Reject if the targeted instruction difference fails to materialize, the benefit fails to repeat, or legally offset buffers fail.
2. **Small and mid-batch grid geometry.** Compare one row per CTA with the current grouped layout on tiny batches, and four versus eight rows per CTA around 1,088–2,528. Keep direct launch and memory policy fixed. Use CTA coverage and paired CUPTI measurements to test whether spreading work across more SMs helps. Reject if the benefit falls within seed repeat variation or comes with a repeatable regression elsewhere in the affected tier.
3. **Large-streaming tile size.** At 396,256 and 520,128, compare 16 and 32 rows per CTA with four warps, the same lane layout, and default memory policy. Check registers, spills, and memory stalls alongside paired CUPTI measurements. Reject if the larger tile spills or fails to deliver a repeatable benefit.

### Milestone gates

Start with repeated exact-seed standalone and collection controls. Record per-workload outcomes and diagnostics, with priority on the four known failure sizes. Require repeated correctness and valid timing on **all 14 official workloads**, plus a paired gain beyond seed variation and no repeatable material per-workload regression before promotion.

Preserve `run(hidden_states, weight, output)`, writing into the supplied destination. Keep the 128-element mean square, epsilon `1e-6` inside the reciprocal square root, FP32 reduction and multiplications, and a single final BF16 cast. Check empty input, partial tiles, zero and small-magnitude inputs, signed and zero weights, independently offset legal buffers, and output guards.
