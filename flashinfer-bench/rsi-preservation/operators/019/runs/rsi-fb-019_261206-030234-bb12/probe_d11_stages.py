"""Verify the medium and wide staging variants on multi-trip and tail tiles."""

import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel


CASES = (
    ("medium/wl4", (376,), (381,)),
    ("wide/wl15", (1028,), (1038,)),
    ("wide/wl7", (395, 397, 395), (403, 401, 401)),
)


def to_cuda(data, dtype):
    return torch.from_numpy(data).to(device="cuda", dtype=dtype)


def check_case(name, query_lengths, key_lengths):
    queries, requests = sum(query_lengths), len(query_lengths)
    keys = sum(key_lengths)
    route = name.split("/")[0]
    rows, tile_keys, warps, starting_stages = kernel._LAUNCH[route, 0]
    grid = (triton.cdiv(queries, rows // 16) + requests - 1,)

    pages = np.arange(257, dtype=np.int32)
    features = np.arange(512, dtype=np.int32)
    values = ((pages[:, None] * 3 + features[None, :]) % 17 - 8) / 8
    content_score = pages % 3 - 1
    position_score = pages % 5 - 2
    values[:, 0] = content_score
    position_keys = np.zeros((pages.size, 1, 64), dtype=np.float32)
    position_keys[:, 0, 0] = position_score
    page_ids = (np.arange(keys, dtype=np.int32) // 2 * 101 + 7) % pages.size

    # Each query selects feature zero of both operands. The scaled logits are
    # integers, giving exactly representable BF16 weights after exp2.
    q = torch.zeros((queries, 16, 512), device="cuda", dtype=torch.bfloat16)
    q_pos = torch.zeros((queries, 16, 64), device="cuda", dtype=torch.bfloat16)
    q[:, :, 0] = 2
    q_pos[:, :, 0] = 2
    ckv = to_cuda(values[:, None, :], torch.bfloat16)
    kpe = to_cuda(position_keys, torch.bfloat16)
    qo = np.cumsum((0, *query_lengths), dtype=np.int32)
    kv = np.cumsum((0, *key_lengths), dtype=np.int32)
    q_offsets = to_cuda(qo, torch.int32)
    k_offsets = to_cuda(kv, torch.int32)
    ids = to_cuda(page_ids, torch.int32)
    output = torch.empty_like(q)
    lse = torch.empty((queries, 16), device="cuda", dtype=torch.float32)

    expected_value, expected_lse = [], []
    for request, (q_len, k_len) in enumerate(zip(query_lengths, key_lengths)):
        selected = page_ids[kv[request]:kv[request + 1]]
        weights = np.exp2((content_score + position_score)[selected])
        prefix_mass = np.cumsum(weights)[k_len - q_len:]
        prefix_value = np.cumsum(values[selected] * weights[:, None], axis=0)
        expected_value.append(prefix_value[k_len - q_len:] / prefix_mass[:, None])
        expected_lse.append(np.log2(prefix_mass))
    expected_value = np.concatenate(expected_value)[:, None, :]
    expected_lse = np.concatenate(expected_lse)[:, None]

    for stages in (starting_stages, 3 - starting_stages):
        output.fill_(float("nan"))
        lse.fill_(float("nan"))
        compiled = kernel._tiled_attention[grid](
            q, q_pos, ckv, kpe, q_offsets, k_offsets, ids, output, lse, 0.5,
            requests, triton.next_power_of_2(requests), rows, tile_keys, 1,
            num_warps=warps, num_stages=stages,
        )
        torch.cuda.synchronize()
        meta = compiled.metadata
        ir = compiled.asm["ttgir"]
        ops = Counter(re.findall(
            r"\b(?:scf\.(?:for|while)|ttg\.(?:async_\w+|local_alloc)"
            r"|ttng\.(?:wait_barrier|tc_gen5_mma)|tt\.dot)\b", ir,
        ))
        print(f"{name} grid={grid} stages={meta.num_stages} shared={meta.shared} "
              f"regs={compiled.n_regs} spills={compiled.n_spills} ir_ops={dict(ops)}",
              flush=True)
        for line in ir.splitlines():
            if "scf.for" in line or "ttg.async_wait" in line:
                print(line.strip().split(" iter_args", 1)[0], flush=True)

        value_error = float(np.max(np.abs(output.float().cpu().numpy() - expected_value)))
        lse_error = float(np.max(np.abs(lse.cpu().numpy() - expected_lse)))
        print(f"{name} stages={stages} output_error={value_error:.7g} lse_error={lse_error:.7g}")
        correct = value_error <= 1 / 256 and lse_error <= 1e-4
        structure = (
            meta.num_stages == stages
            and meta.num_warps == warps
            and meta.shared <= 227 * 1024
            and ops["scf.for"] > 0
        )
        verdict = "PASS" if correct and structure else "FAIL"
        print(f"PROBE {verdict} max_diff={np.maximum(value_error, lse_error):.7g}", flush=True)


if __name__ == "__main__":
    for case in CASES:
        check_case(*case)
