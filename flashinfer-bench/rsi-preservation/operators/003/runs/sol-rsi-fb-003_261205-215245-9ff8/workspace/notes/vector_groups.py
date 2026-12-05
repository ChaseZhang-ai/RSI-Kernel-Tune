"""Check guarded BF16 vector copies at the frozen row width."""

from collections import Counter, defaultdict
import inspect
import math
import os
import re
import shutil
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.nvidia import compiler as nvidia

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import _aligned_row, _fused_row


@triton.jit
def _copy_natural(inp, out, padding, WIDTH: tl.constexpr, TILE: tl.constexpr,
                  GROUP: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, TILE)
    if GROUP:
        column = tl.max_contiguous(tl.multiple_of(column, GROUP), GROUP)
    index = row * WIDTH + column
    valid = column < WIDTH
    values = tl.load(inp + index, valid, other=0)
    lower, upper = tl.split(values.reshape((2, TILE // 2)).trans(1, 0))
    lower_column = tl.arange(0, TILE // 2)
    upper_column = lower_column + TILE // 2
    tl.store(out + row * WIDTH + lower_column, lower)
    tl.store(out + row * WIDTH + upper_column, upper, upper_column < WIDTH)
    tl.store(padding + row * TILE + column, values)


@triton.jit
def _load16(ptr, valid):
    d0, d1, d2, d3 = tl.inline_asm_elementwise(
        """
        {
            .reg .pred active;
            setp.ne.u32 active, $5, 0;
            mov.b64 $0, 0;
            mov.b64 $1, 0;
            mov.b64 $2, 0;
            mov.b64 $3, 0;
            @active ld.global.v4.b64 {$0, $1, $2, $3}, [$4];
        }
        """,
        constraints="=l,=l,=l,=l,l,r",
        args=[ptr, valid.to(tl.int32)],
        dtype=(tl.uint64, tl.uint64, tl.uint64, tl.uint64),
        is_pure=True,
        pack=1,
    )
    words = tl.interleave(tl.interleave(d0, d2), tl.interleave(d1, d3))
    # Each 64-bit word contains four consecutive BF16 elements.
    a = words.to(tl.uint16)
    b = (words >> 16).to(tl.uint16)
    c = (words >> 32).to(tl.uint16)
    d = (words >> 48).to(tl.uint16)
    lanes = tl.interleave(tl.interleave(a, c), tl.interleave(b, d))
    return lanes.to(tl.bfloat16, bitcast=True)


@triton.jit
def _store16(ptr, valid, values):
    groups: tl.constexpr = values.shape[0] // 16
    pairs = values.to(tl.uint16, bitcast=True).reshape((groups * 8, 2))
    a, b = tl.split(pairs)
    pairs32 = a.to(tl.uint32) | (b.to(tl.uint32) << 16)
    lo, hi = tl.split(pairs32.reshape((groups * 4, 2)))
    words = lo.to(tl.uint64) | (hi.to(tl.uint64) << 32)
    ea, ob = tl.split(words.reshape((groups, 2, 2)))
    d0, d2 = tl.split(ea)
    d1, d3 = tl.split(ob)
    tl.inline_asm_elementwise(
        """
        {
            .reg .pred active;
            setp.ne.u32 active, $6, 0;
            @active st.global.v4.b64 [$1], {$2, $3, $4, $5};
            mov.u32 $0, 0;
        }
        """,
        constraints="=r,l,l,l,l,l,r",
        args=[ptr, d0, d1, d2, d3, valid.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _copy(inp, out, padding, WIDTH: tl.constexpr, TILE: tl.constexpr):
    groups = tl.arange(0, TILE // 16)
    column = groups * 16
    row = tl.program_id(0)
    valid = column < WIDTH
    values = _load16(inp + row * WIDTH + column, valid)
    _store16(out + row * WIDTH + column, valid, values)
    tl.store(padding + row * TILE + tl.arange(0, TILE), values)


def check_copy(kernel, group, *, shifted=False):
    rows, width, tile = 3, 7168, 8192
    src = torch.arange(rows * width, device="cuda", dtype=torch.int32)
    # Distinct neighboring BF16 values plus a nonzero change at each row boundary.
    src = ((src * 781 + 101) % 509 - 254).to(torch.bfloat16).reshape(rows, width)
    guard = 17 if shifted else 16
    # 258 is exactly representable in BF16 and outside the input range.
    poison = 258.0
    if shifted:
        storage = torch.empty(src.numel() + 1, device="cuda", dtype=src.dtype)
        shifted_src = storage[1:].view_as(src)
        shifted_src.copy_(src)
        src = shifted_src
    backing = torch.full((rows * width + 2 * guard,), poison, device="cuda", dtype=torch.bfloat16)
    dst = backing[guard:-guard].reshape(rows, width)
    padded_storage = torch.full((rows * tile + int(shifted),), poison,
                                device="cuda", dtype=torch.bfloat16)
    padding = padded_storage[int(shifted):].reshape(rows, tile)
    knobs = {"num_warps": 8, "num_stages": 1}
    if kernel is _copy_natural:
        knobs["GROUP"] = group
    compiled = kernel[(rows,)](src, dst, padding, width, tile, **knobs)
    torch.cuda.synchronize()
    errors = {
        "output": (dst.float() - src.float()).abs().max().item(),
        "copied_lanes": (padding[:, :width].float() - src.float()).abs().max().item(),
        "padded_lanes": padding[:, width:].float().abs().max().item(),
        "leading_guard": (backing[:guard].float() - poison).abs().max().item(),
        "trailing_guard": (backing[-guard:].float() - poison).abs().max().item(),
    }
    ops = Counter(re.findall(r"\b(?:ld|st)\.global[.\w:]+", compiled.asm["ptx"]))
    print(f"group={group} shifted={shifted} PTX={dict(ops)}", flush=True)
    print(f"group={group} shifted={shifted} errors={errors}", flush=True)
    if kernel is _copy:
        assert ops["ld.global.v4.b64"] == ops["st.global.v4.b64"] == 2
        sass = Counter(re.findall(r"\b(?:LDG|STG)[.\w]+", compiled.asm["sass"]))
        print(f"group=16 inline SASS={dict(sass)}", flush=True)
        for kind in ("LDG", "STG"):
            assert any(op.startswith(kind) and op.endswith(".256") for op in sass)
    return max(errors.values()) if all(map(math.isfinite, errors.values())) else float("inf")


def report_baseline():
    matrix = torch.empty((539, 7168), device="cuda", dtype=torch.bfloat16)
    weight = torch.empty((7168,), device="cuda", dtype=torch.bfloat16)
    compiled = _aligned_row.warmup(
        matrix, matrix, weight, matrix, WIDTH=7168, TILE=8192, STRIPES=1,
        grid=(539,), num_warps=8, num_stages=1, enable_fp_fusion=False,
    )
    compiled._init_handles()
    stream_by_line = {}
    source, first = inspect.getsourcelines(_fused_row.fn)
    for number, line in enumerate(source, first):
        for stream in ("hidden", "residual", "weight", "output"):
            if f"tl.load({stream}_ptr" in line or f"tl.store({stream}_ptr" in line:
                stream_by_line[number] = stream
    counts = defaultdict(Counter)
    stream = "other"
    for line in compiled.asm["ptx"].splitlines():
        loc = re.search(r"\.loc\s+\d+\s+(\d+)\s+\d+.*// .*kernel\.py:", line)
        if loc:
            stream = stream_by_line.get(int(loc[1]), "other")
        op = re.search(r"\b(?:ld|st)\.global[.\w:]+", line)
        if op:
            counts[stream][op[0]] += 1
    print(f"A whole-row warps=8 tile=8192 stripes=1 PTX by stream={dict(counts)} "
          f"regs={compiled.n_regs} spills={compiled.n_spills} shared={compiled.metadata.shared}",
          flush=True)


def check():
    report_baseline()
    differences = [
        check_copy(_copy_natural, 0, shifted=True),
        check_copy(_copy_natural, 8),
        check_copy(_copy_natural, 16),
    ]
    default = nvidia.get_ptxas()
    if nvidia.ptx_get_version(default.version) < 88:
        print(f"B default ptxas={default.version} only supports PTX "
              f"{nvidia.ptx_get_version(default.version)}, below the 256-bit vector form",
              flush=True)
        alternate = shutil.which("ptxas")
        if alternate is not None:
            os.environ["TRITON_PTXAS_PATH"] = alternate
    selected = nvidia.get_ptxas()
    if nvidia.ptx_get_version(selected.version) >= 88:
        print(f"B probe ptxas={selected.version} path={selected.path}", flush=True)
        differences.append(check_copy(_copy, 16))
    else:
        print("B 256-bit copy unavailable with the installed assemblers", flush=True)
    diff = max(differences) if all(map(math.isfinite, differences)) else float("inf")
    result = "PASS" if diff == 0.0 else "FAIL"
    print(f"PROBE {result} max_diff={diff}")


if __name__ == "__main__":
    check()
