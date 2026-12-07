"""Check the matrix warp's ordered cross-role TMEM relay at one to three beats."""

import sys
from pathlib import Path

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
)
from triton.experimental.gluon.language.nvidia.hopper import mbarrier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import (
    _LEGACY_WARP_SPECIALIZE,
    _long_descriptors,
    _long_operand_tiles,
    _long_supply,
    _matrix_from_shared_args,
    _matrix_role,
    _retire_tmem,
    _supply_from_shared_args,
)


@gluon.jit
def _relay(S, O, handoffs, scores, probability, numerator, case, beats):
    layout: gl.constexpr = gl.BlockedLayout([1, 128], [32, 1], [4, 1], [0, 1])
    row = gl.arange(0, 128, layout=gl.SliceLayout(1, layout))
    col = gl.arange(0, 128, layout=gl.SliceLayout(0, layout))
    offset = row[:, None] * 128 + col[None, :]

    for beat in range(beats):
        mbarrier.wait(handoffs.index(0), beat & 1)
        score = scores.load(layout)
        _retire_tmem("tcgen05.wait::ld.sync.aligned;")
        mbarrier.arrive(handoffs.index(1))
        gl.store(S + (case * 3 + beat) * 128 * 128 + offset, score)
        packed = score.to(gl.bfloat16)
        if beat > 0:
            mbarrier.wait(handoffs.index(3), (beat - 1) & 1)
        probability.store(packed)
        _retire_tmem("tcgen05.wait::st.sync.aligned;")
        mbarrier.arrive(handoffs.index(2))

    mbarrier.wait(handoffs.index(3), (beats - 1) & 1)
    gl.store(O + case * 128 * 128 + offset, numerator.load(layout))


@gluon.jit
def _check(q_desc, k_desc, v_desc, S, O, SLOTS: gl.constexpr, LEGACY: gl.constexpr):
    case = gl.program_id(0)
    beats = case + 1
    q_start = case * 35 + 1
    k_start = case * 389 + 3
    group = case * 2 + 1
    q_tile, k_ring, v_ring, q_ready, ready, released = _long_operand_tiles(
        q_desc, k_desc, v_desc, SLOTS,
    )
    handoffs = gl.allocate_shared_memory(gl.int64, [4, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(4):
        mbarrier.init(handoffs.index(i), count=1)
    layout: gl.constexpr = TensorMemoryLayout([128, 128], 1)
    scores = allocate_tensor_memory(gl.float32, (128, 128), layout)
    probability = allocate_tensor_memory(gl.bfloat16, (128, 128), layout)
    numerator = allocate_tensor_memory(gl.float32, (128, 128), layout)
    relay_args = (S, O, handoffs, scores, probability, numerator, case, beats)
    supply_args = (q_desc, k_desc, v_desc, q_tile, k_ring, v_ring, q_ready,
                   ready, released, q_start, k_start, beats, group, SLOTS)
    matrix_args = (q_tile, k_ring, v_ring, q_ready, ready, released,
                   handoffs, scores, probability, numerator, beats, SLOTS)
    if LEGACY:
        gl.warp_specialize(
            relay_args, _relay, (supply_args, matrix_args),
            [_supply_from_shared_args, _matrix_from_shared_args], [1, 1], [24, 24],
        )
    else:
        gl.warp_specialize(
            [(_relay, relay_args), (_long_supply, supply_args), (_matrix_role, matrix_args)],
            [1, 1],
        )
    for i in gl.static_range(4):
        mbarrier.invalidate(handoffs.index(i))
    mbarrier.invalidate(q_ready)
    for slot in gl.static_range(SLOTS):
        mbarrier.invalidate(ready.index(slot))
        mbarrier.invalidate(released.index(slot))


def main():
    q = torch.zeros((103, 32, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((1165, 8, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    scores = torch.zeros((3, 3, 128, 128), device="cuda", dtype=torch.float32)
    out = torch.full_like(scores[:, 0].contiguous(), float("nan"))
    expected_scores = torch.zeros_like(scores)
    expected_out = torch.zeros_like(out)
    row = torch.arange(128, device="cuda")
    eye = torch.eye(128, device="cuda", dtype=torch.bfloat16)
    for case in range(3):
        q_start = case * 35 + 1
        k_start = case * 389 + 3
        group = case * 2 + 1
        feature = (7 * row + 5 + case) % 128
        q[q_start:q_start + 32, group * 4:group * 4 + 4] = eye[feature].view(32, 4, 128)
        for beat in range(case + 1):
            start = k_start + beat * 128
            shift = 19 * beat + 11 * case
            k[start:start + 128, group] = eye[(row + shift) % 128]
            values = (13 * row[:, None] + 3 * row[None, :] + 17 * beat) % 127 - 63
            v[start:start + 128, group] = values
            key = (feature - shift) % 128
            expected_scores[case, beat, row, key] = 1
            expected_out[case] += values[key]

    q_desc, k_desc, v_desc, slots = _long_descriptors(q, k, v)
    _check[(3,)](
        q_desc, k_desc, v_desc, scores, out, slots, _LEGACY_WARP_SPECIALIZE,
        num_warps=4, num_stages=1,
    )
    for actual, expected in ((scores, expected_scores), (out, expected_out)):
        error = (actual - expected).abs().nan_to_num(
            nan=float("inf"), posinf=float("inf"),
        ).max().item()
        print(f"PROBE {'PASS' if error == 0 else 'FAIL'} max_diff={error}")


if __name__ == "__main__":
    main()
