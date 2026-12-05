# M1 gate

The native student retained the exact D1.1 packed kernel. Forge reused the confirmed full-card correctness and latency reading, and the B200 probe verified all 15 frozen launches and the empty-query early return. On the two largest cases, eight order-alternated pairs per case gave a **1.474553×** geometric-mean speedup for two stages over three stages, with paired 95% interval **1.473881–1.475236×**. Supplemental numeric ragged correctness remains unverified. [Teacher milestone](../../milestone.md) · [Student decision and paired measurements](evidence.json) · [Exact tested source](../D1.1/submission.py) · [Full-card repeat](../D1.1/b200-repeat.json)

The first probe job tried to inspect Git metadata in a deployed snapshot and produced no verdict. The retry used a SHA256 digest of the loaded source. [Reproducible probe](probe_m1_stages.py)
