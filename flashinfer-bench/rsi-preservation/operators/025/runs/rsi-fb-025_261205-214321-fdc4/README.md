# Native B200 run

Run `rsi-fb-025_261205-214321-fdc4` uses the frozen 14-workload SOL-ExecBench card and the shared B200 lock. Teacher and student invoked separate native Codex sessions with `gpt-6.2-sol` requested at medium effort.

The first student session returned EXHAUSTED because the fresh leaderboard card had no milestone. The teacher diagnosed G1 at M0 and landed three decisions for the destination-passing precision contract, fused row ownership and launch geometry. The subsequent student session delivered D0.1, D0.2 and D0.3 as workspace commit `c1ab4bcb34c6172f20a4dedd5ada6772ea4be0aa`. [Teacher milestone](milestone.md) · [Meta trajectory](meta_status.jsonl) · [Exact student source](workspace/kernel.py)

The source SHA-256 is `073e09b04b534a75af7e10da4a900b992a904d5d13f3ffb082d100ec6ee04fd8`. It passed local signature and public submission validation. Six CPU interpreter cases covered all four launch configurations, contiguous and stride-two layouts, and the small-batch fallback at a simulated lower SM limit. Every element matched the card tolerance. The native full-workload B200 evaluation was queued as job `1796479800`. The earlier preflight job `1796479187` failed in Triton's GCC build of `cuda_utils.c` because the shared host lacked Python 3.12 development headers. There is no official submission ID for this source.
