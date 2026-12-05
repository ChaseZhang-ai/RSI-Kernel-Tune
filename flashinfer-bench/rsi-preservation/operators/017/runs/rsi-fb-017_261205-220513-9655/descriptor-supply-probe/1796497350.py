"""Check the long attention route's Q and paired K/V descriptor loads."""

import torch
import triton
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, NVMMASharedLayout, SliceLayout
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


_tma_load = getattr(tma, "async_load", None) or tma.async_copy_global_to_shared


@g.jit
def _fill_pair(k_desc, v_desc, k_ring, v_ring, ready, beat, start, group):
    slot = beat % 2
    barrier = ready.index(slot)
    key = start + beat * 128
    mbarrier.expect(barrier, 2 * 128 * 128 * 2)
    _tma_load(k_desc, [key, group, 0], barrier, k_ring.index(slot))
    _tma_load(v_desc, [key, group, 0], barrier, v_ring.index(slot))


@g.jit
def _descriptor_supply(q_desc, k_desc, v_desc, QOut, KOut, VOut):
    case = gl.program_id(0)
    group = 3 + 4 * case
    # The first request ends inside the tensor, the second at its physical end.
    q_end = gl.where(case == 0, 1801, q_desc.shape[0])
    k_end = gl.where(case == 0, 1703, k_desc.shape[0])
    q_start = q_end - 17
    k_start = k_end - 345
    q_tile = gl.allocate_shared_memory(gl.bfloat16, q_desc.block_shape, q_desc.layout)
    k_ring = gl.allocate_shared_memory(gl.bfloat16, [2, 128, 1, 128], k_desc.layout)
    v_ring = gl.allocate_shared_memory(gl.bfloat16, [2, 128, 1, 128], v_desc.layout)
    barrier_layout: gl.constexpr = mbarrier.MBarrierLayout()
    q_ready = gl.allocate_shared_memory(gl.int64, [1], barrier_layout)
    ready = gl.allocate_shared_memory(gl.int64, [2, 1], barrier_layout)
    mbarrier.init(q_ready, count=1)
    for slot in gl.static_range(2):
        mbarrier.init(ready.index(slot), count=1)
    mbarrier.expect(q_ready, 32 * 4 * 128 * 2)
    _tma_load(q_desc, [q_start, group, 0, 0], q_ready, q_tile)
    _fill_pair(k_desc, v_desc, k_ring, v_ring, ready, 0, k_start, group)
    _fill_pair(k_desc, v_desc, k_ring, v_ring, ready, 1, k_start, group)

    tile_layout: gl.constexpr = BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    r = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(1, tile_layout)))
    c = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, tile_layout)))
    offsets = r[:, None] * 128 + c[None, :]
    mbarrier.wait(q_ready, 0, deps=[q_tile])
    q = q_tile.reshape([128, 128]).load(tile_layout)
    q = gl.where(((case != 0) | (q_start + r // 4 < q_end))[:, None], q, 0)
    gl.store(QOut + case * 128 * 128 + offsets, q)
    for beat in gl.static_range(3):
        slot = beat % 2
        mbarrier.wait(ready.index(slot), (beat // 2) % 2, deps=[k_ring, v_ring])
        k = k_ring.index(slot).reshape([128, 128]).load(tile_layout)
        v = v_ring.index(slot).reshape([128, 128]).load(tile_layout)
        # Request-local tails may fetch the next request. Mask them at consumption.
        if beat == 2:
            live = ((case != 0) | (k_start + beat * 128 + r < k_end))[:, None]
            k = gl.where(live, k, 0)
            v = gl.where(live, v, 0)
        gl.store(KOut + (case * 3 + beat) * 128 * 128 + offsets, k)
        gl.store(VOut + (case * 3 + beat) * 128 * 128 + offsets, v)
        if beat == 0:
            # Both shared reads and the refill use the same slot descriptors.
            # Gluon's shared-memory dependency analysis synchronizes their reuse.
            _fill_pair(k_desc, v_desc, k_ring, v_ring, ready, 2, k_start, group)
    mbarrier.invalidate(q_ready)
    for slot in gl.static_range(2):
        mbarrier.invalidate(ready.index(slot))


def main():
    generator = torch.Generator(device="cuda").manual_seed(271)
    q = torch.randint(1, 256, (4099, 8, 4, 128), device="cuda", generator=generator).bfloat16()
    k = torch.randint(1, 256, (4103, 8, 128), device="cuda", generator=generator).bfloat16()
    v = -torch.randint(1, 256, k.shape, device="cuda", generator=generator).bfloat16()
    qo = torch.full((2, 32, 4, 128), float("nan"), device="cuda", dtype=q.dtype)
    ko = torch.full((2, 384, 128), float("nan"), device="cuda", dtype=k.dtype)
    vo = torch.full_like(ko, float("nan"))
    q_layout = NVMMASharedLayout(128, 16, rank=4)
    kv_layout = NVMMASharedLayout(128, 16, rank=3)
    _descriptor_supply[(2,)](
        TensorDescriptor.from_tensor(q, [32, 1, 4, 128], q_layout),
        TensorDescriptor.from_tensor(k, [128, 1, 128], kv_layout),
        TensorDescriptor.from_tensor(v, [128, 1, 128], kv_layout),
        qo, ko, vo, num_warps=4, num_stages=1,
    )
    q_expected = torch.zeros_like(qo)
    k_expected = torch.zeros_like(ko)
    v_expected = torch.zeros_like(vo)
    for case, (group, q_end, k_end) in enumerate(((3, 1801, 1703), (7, len(q), len(k)))):
        q_expected[case, :17] = q[q_end - 17:q_end, group]
        k_expected[case, :345] = k[k_end - 345:k_end, group]
        v_expected[case, :345] = v[k_end - 345:k_end, group]
    error = max(
        (actual.float() - expected.float()).abs().nan_to_num(nan=float("inf")).max().item()
        for actual, expected in ((qo, q_expected), (ko, k_expected), (vo, v_expected))
    )
    print(f"PROBE {'PASS' if error == 0 else 'FAIL'} max_diff={error}")


if __name__ == "__main__":
    main()
