Updated `milestone.md` with a reversible B200 kernel design. The first native delivery tests whether a single thread-block cluster kernel can remove the global split handoff and merge launch for moderate batch-1 rows. The measured baseline serves as the control.

The milestone defines the correctness and timing gates, the batch-16 and short-row follow-ups, and the promotion rule of 47 passed, 47 timed, and local mean SOL ≥ 0.973715. The theoretical device stop remains 0.0008546855 ms. Candidate correctness and performance are pending native measurement.
