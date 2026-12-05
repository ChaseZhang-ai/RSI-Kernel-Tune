1. **Action**

   Test 256 pages per split against the warm start’s 128 in the existing multi-batch long-context branch. Keep the 32-page Triton tile, launch settings, merge, and intermediate dtypes fixed so the comparison isolates split size.

2. **Purpose**

   The warm-start code writes a partial output and softmax statistics for each nonempty split, then reads them back in the merge. Larger splits should reduce that traffic and repeat query loads on long rows. The regression risk is lower producer parallelism on ragged batches. Longer splits also change where partial outputs are rounded to BF16, so numerical agreement needs checking.

3. **Trigger condition**

   When the B200 is reachable, pair baseline and candidate runs on identical inputs under cold-L2 single-call CUPTI timing. Prioritize the archived batch-64 cases with 48,045 and 68,745 indices, then cover ragged rows around the 128- and 256-page boundaries, including empty rows and repeated or out-of-order page IDs. Require a full 47/47 correctness pass for both output and base-2 LSE, plus a repeatable latency gain on the affected workloads before adopting the candidate.

4. **Cost**

   One split-size variant and a paired correctness and timing sweep. Larger splits trade fewer partials for more sequential tile iterations per producer program.

5. **Depends on**

   The archived warm start passed 47/47 at a 23.587 µs geomean. Public 47/47 results show headroom, including 9.543 µs for ID 102901, but provide no evidence that split size explains the gap. The two archived batch-64 runtime errors make those shapes test priorities. Their causes and the candidate’s correctness and latency remain unmeasured.
