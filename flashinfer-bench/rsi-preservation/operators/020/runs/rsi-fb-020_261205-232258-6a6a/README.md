# Operator 020 native RSI run

This native run started from the exact source behind official submission 106686. It uses the schema-validated milestone from the independent native teacher session. Both Codex roles request `gpt-6.2-sol` at medium effort. [Teacher milestone](../rsi-fb-020_261205-214335-f18e/native-milestone.md)

The student's D0.1 decision consolidates expert counts, row offsets, tile offsets, totals, and tile owners into one INT32 metadata allocation. The clear kernel initializes the live counts and accumulation ranges. Locked B200 job `1796485993` exercised one token, a partial last clear tile, and guard sentinels. It passed with maximum difference 0.0. The exact student commit also compiled all 24 SM100 launch specializations offline with Triton 3.5.0. The probe and compilation give no full-workload verdict or latency result for this decision. [Student kernel](kernel.py) · [Probe source](notes/d01_clear.py) · [SM100 compilation](d01-sm100-triton-3.5.json)

Run the probe within the native card using `python3 notes/d01_clear.py` through its locked `cmd` entry. The probe source imports the staged kernel from the card root.

The separate, fully verified bounded down-projection candidate remains the warm start prepared for the next native run. [Alternating B200 comparison](../rsi-fb-020_261205-214335-f18e/b200-abba-confirmation.json)

The student submitted a D0.1 scaffold to full-evaluation job `1796487165`. Its source differs from the successful clear-probe revision and does not yet implement the complete routing and projection pipeline. The driver was checkpointed with its in-flight record intact. The detached evaluation stays queued while the next teacher-led run starts from the complete confirmed warm start. [Submitted scaffold](d01-submitted-scaffold.py)

The detached job completed and rejected the scaffold at `wl0` because it produced all-zero output against a nonzero reference. The other 18 workloads remained unrun and the card recorded no timing. This verdict belongs to the submitted scaffold and follows the successful clear-kernel probe of the earlier revision.

Native continuation `rsi-fb-020_261206-001428-d8b3` was created from the exact, repeatedly validated down-projection candidate and entered the shared GPU queue as job `1796487269`. Its source-mode oracle is the public frozen correctness definition, with visibility restricted to the teacher by the native policy, and its reference measurement runs separately from the candidate. The board workload definitions, timing, and target remain in force.
