"""Check the wide epilogue's TMEM lane mapping and masked global stores."""

import numpy as np
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    get_tmem_reg_layout,
)


@gluon.jit
def _store_accumulator(dst, slot, row, col, m, TM: gl.constexpr, TN: gl.constexpr):
    FRAGMENT_N: gl.constexpr = 64
    registers: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (TM, FRAGMENT_N), TensorMemoryLayout([TM, FRAGMENT_N], col_stride=1),
        gl.num_warps(), "16x256b",
    )
    rows = gl.arange(0, TM, layout=gl.SliceLayout(1, registers))
    cols = gl.arange(0, FRAGMENT_N, layout=gl.SliceLayout(0, registers))
    base = dst + row.to(gl.int64) * 6144 + col
    offsets = rows[:, None] * 6144 + cols[None, :]
    valid_rows = (row + rows)[:, None] < m
    for start in gl.static_range(0, TN, FRAGMENT_N):
        values = slot.slice(start, FRAGMENT_N).load(registers).to(gl.float16)
        gl.store(base + start + offsets, values, valid_rows)


@gluon.jit
def _check_store(dst, m, TM: gl.constexpr, TN: gl.constexpr):
    FRAGMENT_N: gl.constexpr = 64
    registers: gl.constexpr = get_tmem_reg_layout(
        gl.float32, (TM, FRAGMENT_N), TensorMemoryLayout([TM, FRAGMENT_N], col_stride=1),
        gl.num_warps(), "16x256b",
    )
    slots = allocate_tensor_memory(gl.float32, [2, TM, TN], TensorMemoryLayout([TM, TN], col_stride=1))
    rows = gl.arange(0, TM, layout=gl.SliceLayout(1, registers))
    cols = gl.arange(0, FRAGMENT_N, layout=gl.SliceLayout(0, registers))
    for tile in range(gl.cdiv(m, TM)):
        row = tile * TM
        slot = slots.index(tile % 2)
        for start in gl.static_range(0, TN, FRAGMENT_N):
            values = ((row + rows[:, None]) * 23 + (start + cols[None, :]) * 5) % 2048 + 1
            slot.slice(start, FRAGMENT_N).store(values.to(gl.float32))
        _store_accumulator(dst, slot, row, 6144 - TN, m, TM, TN)


def main():
    m, n, tm, tn = 5 * 128 - 13, 6144, 128, 256
    dst = torch.full((m + 13, n), -1, device="cuda", dtype=torch.float16)
    _check_store[(1,)](dst, m, tm, tn, num_warps=4)
    torch.cuda.synchronize()
    expected = np.full(dst.shape, -1, dtype=np.float16)
    rows = np.arange(m, dtype=np.int32)
    cols = np.arange(tn, dtype=np.int32)
    expected[:m, -tn:] = (rows[:, None] * 23 + cols[None, :] * 5) % 2048 + 1
    max_diff = np.max(np.abs(dst.cpu().numpy().astype(np.float32) - expected))
    verdict = "PASS" if max_diff == 0 else "FAIL"
    print(f"PROBE {verdict} max_diff={max_diff:.1f}")


if __name__ == "__main__":
    main()
