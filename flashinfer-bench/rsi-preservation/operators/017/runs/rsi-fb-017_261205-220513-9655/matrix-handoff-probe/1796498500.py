"""Check the one-beat QK lead and BF16 TMEM probability handoff."""

import inspect
import sys
from pathlib import Path

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    tcgen05_commit,
    tcgen05_mma,
)
from triton.experimental.gluon.language.nvidia.hopper import mbarrier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import _long_descriptors, _long_operand_tiles, _long_supply

_LEGACY_SPECIALIZE = gl.constexpr("worker_partitions" in inspect.signature(gl.warp_specialize).parameters)
_LEGACY_TMEM_LAYOUT = gl.constexpr("unpacked" in inspect.signature(TensorMemoryLayout).parameters)


@gluon.jit
def _issue_matrix(q_tile, k_ring, v_ring, q_ready, ready, released,
                  handoffs, scores, probability, output, beats, SLOTS: gl.constexpr):
    score_ready = handoffs.index(0)
    score_read = handoffs.index(1)
    probability_ready = handoffs.index(2)
    output_ready = handoffs.index(3)
    mbarrier.wait(q_ready, 0, deps=[q_tile])
    q = q_tile.reshape([128, 128])
    for beat in range(beats):
        slot = beat % SLOTS
        mbarrier.wait(ready.index(slot), (beat // SLOTS) & 1, deps=[k_ring, v_ring])
        if beat > 0:
            mbarrier.wait(score_read, (beat - 1) & 1)
        k = k_ring.index(slot).reshape([128, 128]).permute((1, 0))
        tcgen05_mma(q, k, scores, use_acc=False, mbarriers=[score_ready])
        if beat > 0:
            previous = beat - 1
            mbarrier.wait(probability_ready, previous & 1)
            v = v_ring.index(previous % SLOTS).reshape([128, 128])
            tcgen05_mma(probability, v, output, use_acc=previous > 0,
                        mbarriers=[output_ready])
            tcgen05_commit(released.index(previous % SLOTS))
    last = beats - 1
    mbarrier.wait(probability_ready, last & 1)
    v = v_ring.index(last % SLOTS).reshape([128, 128])
    tcgen05_mma(probability, v, output, use_acc=last > 0, mbarriers=[output_ready])


@gluon.jit
def _role_rendezvous(WAIT: gl.constexpr):
    # Use a named barrier reserved for the four consumer warps. Older Gluon
    # versions do not expose gl.barrier, and a full CTA barrier would deadlock.
    gl.inline_asm_elementwise(
        WAIT + "\nbar.sync 14, 128;\nmov.u32 $0, 0;",
        constraints="=r", args=[], dtype=gl.int32, is_pure=False, pack=1,
    )


@gluon.jit
def _handoff_consumer(handoffs, scores, probability, output, destination, beats):
    score_ready = handoffs.index(0)
    score_read = handoffs.index(1)
    probability_ready = handoffs.index(2)
    output_ready = handoffs.index(3)
    # Each warp reads 32 rows, with one row per lane and contiguous columns.
    score_layout: gl.constexpr = gl.BlockedLayout([1, 128], [32, 1], [4, 1], [1, 0])
    row = gl.arange(0, 128, layout=gl.SliceLayout(1, score_layout))
    column = gl.arange(0, 128, layout=gl.SliceLayout(0, score_layout))
    for beat in range(beats):
        mbarrier.wait(score_ready, beat & 1)
        score = scores.load(score_layout)
        _role_rendezvous("tcgen05.wait::ld.sync.aligned;")
        mbarrier.arrive(score_read)
        # One known key per row, with a different permutation and marker per beat.
        match = (score == beat + 1) & ((beat + 1 < beats) | (column[None, :] < 111))
        p = match.to(gl.bfloat16)
        if beat > 0:
            mbarrier.wait(output_ready, (beat - 1) & 1)
        probability.store(p)
        _role_rendezvous("tcgen05.wait::st.sync.aligned;")
        mbarrier.arrive(probability_ready)
    mbarrier.wait(output_ready, (beats - 1) & 1)
    result = output.load(score_layout)
    gl.store(destination + row[:, None] * 128 + column[None, :],
             result, row[:, None] < 124)


@gluon.jit
def _probe_supply(supply_args, matrix_args):
    _long_supply(*supply_args)


@gluon.jit
def _probe_matrix(supply_args, matrix_args):
    _issue_matrix(*matrix_args)


@gluon.jit
def _probe_handoff(q_desc, k_desc, v_desc, Destination, SLOTS: gl.constexpr):
    case = gl.program_id(0)
    beats = gl.where(case < 2, case + 1, 5)
    q_tile, k_ring, v_ring, q_ready, ready, released = _long_operand_tiles(
        q_desc, k_desc, v_desc, SLOTS,
    )
    handoffs = gl.allocate_shared_memory(gl.int64, [4, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(4):
        mbarrier.init(handoffs.index(i), count=1)
    if _LEGACY_TMEM_LAYOUT:
        float_layout: gl.constexpr = TensorMemoryLayout([128, 128], unpacked=True)
        packed_layout: gl.constexpr = TensorMemoryLayout([128, 128], unpacked=False)
    else:
        float_layout: gl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        packed_layout: gl.constexpr = float_layout
    scores = allocate_tensor_memory(gl.float32, [128, 128], float_layout)
    probability = allocate_tensor_memory(gl.bfloat16, [128, 128], packed_layout)
    output = allocate_tensor_memory(gl.float32, [128, 128], float_layout)
    consumer_args = (handoffs, scores, probability, output,
                     Destination + case * 128 * 128, beats)
    supply_args = (q_desc, k_desc, v_desc, q_tile, k_ring, v_ring,
                   q_ready, ready, released, case * 32, case * 640,
                   beats, case + 2, SLOTS)
    matrix_args = (q_tile, k_ring, v_ring, q_ready, ready, released,
                   handoffs, scores, probability, output, beats, SLOTS)
    if _LEGACY_SPECIALIZE:
        gl.warp_specialize(consumer_args, _handoff_consumer,
                           (supply_args, matrix_args), [_probe_supply, _probe_matrix],
                           [1, 1], [32, 32])
    else:
        gl.warp_specialize([
            (_handoff_consumer, consumer_args),
            (_long_supply, supply_args),
            (_issue_matrix, matrix_args),
        ], [1, 1])
    for i in gl.static_range(4):
        mbarrier.invalidate(handoffs.index(i))
    mbarrier.invalidate(q_ready)
    for slot in gl.static_range(SLOTS):
        mbarrier.invalidate(ready.index(slot))
        mbarrier.invalidate(released.index(slot))


def main():
    dev = "cuda"
    q = torch.zeros((95, 8, 4, 128), device=dev, dtype=torch.bfloat16)
    k = torch.zeros((1903, 8, 128), device=dev, dtype=q.dtype)
    v = torch.zeros_like(k)
    dest = torch.full((3, 128, 128), -999.0, device=dev, dtype=torch.float32)
    expected = dest.clone()
    rows = torch.arange(128, device=dev)
    for case, beats in enumerate((1, 2, 5)):
        group = case + 2
        live_rows = rows[:min(128, (len(q) - case * 32) * 4)]
        q[case * 32 + live_rows // 4, group, live_rows % 4, live_rows] = 1
        expected[case, :124] = 0
        for beat in range(beats):
            start = case * 640 + beat * 128
            keys = rows[:min(128, len(k) - start)]
            shift = 13 * (beat + 1) + case
            k[start + keys, group, (keys + shift) % 128] = beat + 1
            values = ((keys[:, None] * 7 + rows[None, :] * 11 + 19 * beat) % 127) - 63
            v[start + keys, group] = values.to(v.dtype)
            selected = (rows[:124] - shift) % 128
            mask = selected < (111 if beat + 1 == beats else 128)
            expected[case, rows[:124][mask]] += values[selected[mask]].float()
    q_desc, k_desc, v_desc, slots = _long_descriptors(q.flatten(1, 2), k, v)
    _probe_handoff[(3,)](q_desc, k_desc, v_desc, dest, slots, num_warps=4, num_stages=1)
    error = (dest - expected).abs().nan_to_num(nan=float("inf")).max().item()
    print(f"PROBE {'PASS' if error == 0 else 'FAIL'} max_diff={error}")


if __name__ == "__main__":
    main()
