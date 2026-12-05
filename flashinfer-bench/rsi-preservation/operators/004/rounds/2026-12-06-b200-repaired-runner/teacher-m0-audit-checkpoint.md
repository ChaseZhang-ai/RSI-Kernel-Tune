# Interrupted teacher audit

### D0.7 — Certify D0.5 segmented live ranges [VERIFY: correctness]

- Action: Certify the D0.5 issue and wait order together with the coexisting fragments and non-accumulator budget of each segment.
- Purpose: Bound the state that must coexist to hide operand supply and drain latency at the M0 starting schedule.
- Trigger condition: Both starting large-route presets at M0 closure, including ragged ownership and reduced-grid output-slot reuse. Settle this check before M1.
- Cost: One paired schedule and live-range report per preset. Charge shared operand storage once across roles and account for the resident TMEM accumulators separately. Apply the segment-specific payload and control/address caps from the Worked Example. Conversion ends the FP32 readout's live range. If a cap is exceeded, retire duplicate result views and any retained FP32 readout first, then shorten descriptor, address and layout-conversion lifetimes. A persistent overrun or spill falsifies the live-set contract and goes to meta before M1.
- Depends on: ⇐ D0.5 D0.6.

| Segment | D0.5 issue and hiding relation | Coexisting fragments to certify |
|---|---|---|
| Prime and refill | Initially free stages provide the prewarm capacity. Refill targets the prior use of the same ring slot. The current A/B pair is issued together, with future pairs eligible to issue while MMA consumes an earlier beat. | Current TMA destinations and prior or future A/B pairs in the shared ring, with descriptors, coordinates, and ready/free epochs. |
| MMA and publication | The consumer waits for the producer's fill of the current beat. MMA retirement makes that beat's operand stage reusable. Completion of the final beat publishes the current output ordinal. Output reuse waits for the prior owner of that slot. | The consumed shared pair is part of the same ring. Stage and output descriptors and epoch controls coexist with the active TMEM accumulator and any completed accumulator awaiting drain. |
| Drain, convert and store | The drain waits for the current output ordinal's completion and releases its slot after the readout and conversion. The masked store can overlap MMA in the alternate slot. | The ring can coexist with a single distributed FP32 readout, its FP16 conversion result at the conversion boundary, and output coordinates and predicates. Only the FP16 payload survives conversion for the store. |
