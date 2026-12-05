"""Check eviction encoding and guarded BF16 load behavior independently of RMSNorm."""

from collections import Counter
from pathlib import Path
import re
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import _wide_assembler, _WIDE_PTX_VERSION


@triton.jit
def _natural_copy(src, dst, WIDTH: tl.constexpr, TILE: tl.constexpr, POLICY: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, TILE)
    values = tl.load(src + row * WIDTH + column, column < WIDTH, other=0,
                     eviction_policy=POLICY)
    tl.store(dst + row * TILE + column, values)


@triton.jit
def _wide_copy(src, dst, WIDTH: tl.constexpr, TILE: tl.constexpr, OP: tl.constexpr):
    row = tl.program_id(0)
    group = tl.arange(0, TILE // 16)
    column = group * 16
    d0, d1, d2, d3 = tl.inline_asm_elementwise(
        """
        {
            .reg .pred active;
            setp.ne.u32 active, $5, 0;
            mov.b64 $0, 0;
            mov.b64 $1, 0;
            mov.b64 $2, 0;
            mov.b64 $3, 0;
            @active """ + OP + """ {$0, $1, $2, $3}, [$4];
        }
        """,
        constraints="=l,=l,=l,=l,l,r",
        args=[src + row * WIDTH + column, (column < WIDTH).to(tl.int32)],
        dtype=(tl.uint64, tl.uint64, tl.uint64, tl.uint64),
        is_pure=True,
        pack=1,
    )
    # Compare the loaded words in their original order, including the padded tail.
    dst = dst + row * (TILE // 4) + group * 4
    tl.store(dst, d0)
    tl.store(dst + 1, d1)
    tl.store(dst + 2, d2)
    tl.store(dst + 3, d3)


def check():
    rows, width, tile = 3, 7168, 8192
    leading_guard, trailing_guard = 16, 1024
    source = torch.full((leading_guard + rows * width + trailing_guard,), 300,
                        dtype=torch.bfloat16, device="cuda")
    inp = source[leading_guard:leading_guard + rows * width].view(rows, width)
    index = torch.arange(rows * width, dtype=torch.int32, device="cuda")
    inp.copy_(((index * 781 + 101) % 509 - 254).reshape_as(inp))
    expected = torch.zeros((rows, tile), dtype=torch.bfloat16, device="cuda")
    expected[:, :width].copy_(inp)
    out = torch.empty_like(expected)
    knobs = dict(WIDTH=width, TILE=tile, num_warps=8, num_stages=1)
    errors = []
    for policy in ("", "evict_last"):
        out.fill_(300)
        compiled = _natural_copy[(rows,)](inp, out, POLICY=policy, **knobs)
        torch.cuda.synchronize()
        ops = Counter(re.findall(r"\bld\.global[.\w:]+", compiled.asm["ptx"]))
        errors.append((out.float() - expected.float()).abs().max().item())
        print(f"A policy={policy or 'default'} PTX={dict(ops)} "
              f"regs={compiled.n_regs} spills={compiled.n_spills}", flush=True)

    supported, path = _wide_assembler()
    if supported:
        with triton.knobs.nvidia.scope():
            if path is not None:
                triton.knobs.nvidia.ptxas = path
            for op in ("ld.global.v4.b64", "ld.global.L1::evict_last.v4.b64"):
                out.fill_(300)
                compiled = _wide_copy[(rows,)](inp, out.view(torch.uint64), OP=op,
                                                ptx_version=_WIDE_PTX_VERSION, **knobs)
                torch.cuda.synchronize()
                ptx = Counter(re.findall(r"\bld\.global[.\w:]+", compiled.asm["ptx"]))
                sass = Counter(re.findall(r"\bLDG[.\w]+", compiled.asm["sass"]))
                errors.append((out.float() - expected.float()).abs().max().item())
                print(f"B op={op} PTX={dict(ptx)} SASS={dict(sass)} "
                      f"regs={compiled.n_regs} spills={compiled.n_spills}", flush=True)
                assert ptx[op] == 2 and any(".256" in name for name in sass)
    else:
        print("B 256-bit assembler unavailable", flush=True)
    diff = max(errors)
    print(f"PROBE {'PASS' if diff == 0 else 'FAIL'} max_diff={diff}")


if __name__ == "__main__":
    check()
