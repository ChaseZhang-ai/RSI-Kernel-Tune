import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel


def main():
    # The single-row split witness uses wl2's index count and operand widths.
    tokens = 208
    chunk = 64
    head = 3
    sm_scale = 0.25
    scale = sm_scale * math.log2(math.e)
    index = np.arange(tokens)
    pages = (53 * index + 17) % tokens

    query = np.zeros((1, 16, 512), dtype=np.float32)
    query_pe = np.zeros((1, 16, 64), dtype=np.float32)
    query[0, head, 0] = 1.5
    query[0, head, 1] = -0.5
    query_pe[0, head, 0] = 0.75

    cache = np.zeros((tokens, 1, 512), dtype=np.float32)
    cache_pe = np.zeros((tokens, 1, 64), dtype=np.float32)
    cache[pages, 0, 0] = 2 * (index // chunk) + (index % 5) / 8
    cache[pages, 0, 1] = (index % 7) / 8
    cache[pages, 0, 37] = (index % 11 - 5) / 16
    cache[pages, 0, 511] = (index % 13 - 6) / 16
    cache_pe[pages, 0, 0] = (index % 3 - 1) / 4

    inputs = [torch.tensor(a, device="cuda", dtype=torch.bfloat16)
              for a in (query, query_pe, cache, cache_pe)]
    indptr = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
    indices = torch.tensor(pages, device="cuda", dtype=torch.int32)
    output = torch.empty_like(inputs[0])
    lse = torch.empty((1, 16), device="cuda", dtype=torch.float32)

    decoder = kernel._decode
    launches = []

    class ObserveDecode:
        def __getitem__(self, grid):
            launch = decoder[grid]

            def observed(*args, **kwargs):
                launches.append(args[6:13])
                return launch(*args, **kwargs)

            return observed

    with patch.object(kernel, "_decode", ObserveDecode()):
        kernel.run(*inputs, indptr, indices, sm_scale, output, lse)
    assert len(launches) == 1
    partial, stats, _, _, actual_scale, batch, actual_chunk = launches[0]
    assert batch == 1 and actual_chunk == chunk
    assert partial.dtype == stats.dtype == torch.float32

    slots = (tokens + chunk - 1) // chunk
    x = scale * (cache[pages, 0].astype(np.float64) @ query[0, head]
                 + cache_pe[pages, 0].astype(np.float64) @ query_pe[0, head])
    chunks = [x[start:start + chunk] for start in range(0, tokens, chunk)]
    expected_peaks = np.array([values.max() for values in chunks])
    expected_sums = np.array([np.exp2(values - peak).sum()
                              for values, peak in zip(chunks, expected_peaks)])
    assert np.all(np.diff(expected_peaks) > 0)

    observed_stats = stats[:slots].cpu().numpy().astype(np.float64)
    peaks = observed_stats[:, head]
    sums = observed_stats[:, head + 16]
    numerators = partial[:slots, head].cpu().numpy().astype(np.float64)
    common_peak = peaks.max()
    factors = np.exp2(peaks - common_peak)
    denom = factors @ sums
    expected_output = (factors @ numerators) / denom
    expected_lse = common_peak + np.log2(denom)
    observed_output = output[0, head].float().cpu().numpy()
    stats_error = np.max(np.abs(np.stack((peaks, sums))
                               - np.stack((expected_peaks, expected_sums))))
    output_errors = np.abs(observed_output - expected_output)
    lse_error = abs(lse[0, head].item() - expected_lse)
    errors = np.array([abs(actual_scale - scale), stats_error, lse_error])
    stats_match = np.isfinite(errors).all() and np.all(errors <= [1e-8, 2e-4, 2e-5])
    output_matches = np.all(output_errors <= 2e-6 + 0.004 * np.abs(expected_output))
    max_diff = np.max(np.append(errors, output_errors.max()))
    print(f"PROBE {'PASS' if stats_match and output_matches else 'FAIL'} max_diff={max_diff:.9g}")


if __name__ == "__main__":
    main()
