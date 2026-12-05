# D2.1 Direct value on one-visible-key rows

The independent teacher added route-matched diagnostics and the student tested a CTA-uniform branch that returns the first value for rows with exactly one causal key. The branch retains the scaled QK reduction for LSE. The B200 route probe passed, then Forge job `1796495497` passed and timed 15/15 at **0.9175 local SOL**. [Teacher decision](teacher.md) · [Student decision](student.json) · [Exact source](submission.py)

All three targeted six-token workloads regressed to 3.6 µs from 3.0 µs on the two-stage packed parent. The strongest confirmed causal-width control also times these cases at 3.0–3.1 µs and scores 0.9204–0.9205 overall. Forge retained the candidate as a native milestone checkpoint. The operator retained the independently confirmed causal-width source as its development seed. [Comparable result](b200-result.json) · [Causal-width control](../../../2026-12-06-short-causal-keywidth/b200-repeat.json)

Replay `probe_m2_routes.py` as a native workspace probe using the M0 and M1 revisions from the student evidence. The archived source can also run alone as the card's `kernel.py` with mode `all`. [Route probe](probe_m2_routes.py) · [Immediate parent repeat](../D1.1/b200-repeat.json)
