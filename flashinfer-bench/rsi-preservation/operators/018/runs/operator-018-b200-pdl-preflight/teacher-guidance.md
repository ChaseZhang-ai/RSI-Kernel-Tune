**Action**
Test producer-to-reducer Programmatic Dependent Launch (PDL) as the only change to the full-pass 107617 baseline. Compare ordinary same-stream launch against PDL on the existing split-KV path. Exclude D01. Keep the historical 128-page long split, producer tile, reducer configuration, scratch layout and dtypes, numerics, and public signature fixed.

**Purpose**
Measure whether the reducer can overlap independent setup with the producer and lower cold-L2 single-call latency on B200. `kernel.py` shows a split producer that writes partial accumulators and FP32 softmax maxima and sums, followed by a reducer that reads all three. `reference-findings.md` records a reported isolated 11.41% PDL improvement and 47/47 for the combined PDL and reducer-warp variant in MIT AKO4X’s separate B200 FlashInfer-Bench harness. `evidence.md` records 107617 at 47/47 and 23.587 µs geomean. The PDL effect on SOL and the causes of the archived 107813 and 107429 runtime errors remain unknown.

**Trigger condition**
Run the comparison once B200 access returns and the target runtime and toolchain demonstrate support for both sides of the PDL contract. Require 47/47 under the existing correctness gate and a repeatable improvement in paired cold-L2 CUPTI measurements before advancing. Prioritize the archived batch-64 cases with 68,745 and 48,045 indices during validation. Dispatch should depend on runtime capability and the existing split-path selection.

**Cost**
One launch-and-synchronization variant, plus B200 correctness and timing runs. The wait and early reducer residency may add overhead or compete with producer work. The amount of overlap, its cost, and the net latency effect are unknown.

**Depends on**
Every producer block must satisfy the launch protocol, including blocks with no live work. An early launch signal permits independent reducer setup. Every reducer block must complete the dependency wait before its first load of a live partial, maximum, or sum, with producer writes visible after that wait. Preserve disjoint destination writes and keep scratch live and isolated until its reducer completes. Mask unused slots, which can contain uninitialized data. Select ordinary same-stream launch before enqueue when PDL support is absent or unverified, and exercise that fallback.

Validate both output and base-2 LSE across single-split and multi-split rows, chunk boundaries, mixed empty and nonempty rows, and all-empty split-path inputs where valid. Empty rows must yield zero output and negative-infinite LSE. Repeat calls with changing inputs, repeated and out-of-order page IDs, and varied execution timing to probe stale scratch, cross-call races, and read-before-ready failures.
