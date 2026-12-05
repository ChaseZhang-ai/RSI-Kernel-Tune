Approve the parent bound for guarded packed MT8. For both halves, use `parent = qs + 16*((first-qs)//16)` and exclusive `high = max(0, min(parent+16, qe) + (ke-ks) - qe)`.

Keep Q and KV offsets independent. Assert identical ordered BN=64 visits to the seed per active row, unchanged causal and KV-tail masks, valid loads, and one O/LSE write per active element. Retain the half-local prefix split only for fully visible, in-range blocks. Extra visits are score-masked for that half, leaving finite-input attention math unchanged while preserving the PV operations that can propagate masked nonfinites.

Offline, check ragged, empty, partial, and nonfinite cases and recheck compilation. CPU validates scheduling and scalar semantics only. Keep metadata-only dispatch and exact MT16 fallback. Require device correctness before B200 timing.
