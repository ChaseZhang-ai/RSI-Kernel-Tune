"""Compile an indexed BF16 row load on SM100 without touching a GPU."""
import triton
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language.nvidia.blackwell import mbarrier, tma

@gluon.jit
def gather_compile(Desc, PageIndexes, Output, ROWS: gl.constexpr, WIDTH: gl.constexpr):
    # Each warp's four consecutive registers supply one gather4 instruction.
    gather_layout: gl.constexpr = gl.SliceLayout(
        1, gl.BlockedLayout([4, 1], [1, 32], [4, 1], [0, 1])
    )
    pages = gl.load(PageIndexes + gl.arange(0, ROWS, layout=gather_layout))
    stage = gl.allocate_shared_memory(gl.bfloat16, [ROWS, WIDTH], Desc.layout)
    barrier = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(barrier, count=1)
    mbarrier.expect(barrier, ROWS * WIDTH * 2)
    tma.async_gather(Desc, pages, 0, barrier, stage)
    mbarrier.wait(barrier, phase=0)
    mbarrier.invalidate(barrier)

    out_layout: gl.constexpr = gl.BlockedLayout([1, 2], [1, 32], [4, 1], [1, 0])
    tile = stage.load(out_layout)
    row = gl.arange(0, ROWS, layout=gl.SliceLayout(1, out_layout))
    col = gl.arange(0, WIDTH, layout=gl.SliceLayout(0, out_layout))
    gl.store(Output + row[:, None] * WIDTH + col[None, :], tile)


def main():
    failures = 0
    for width in (64, 128, 256, 512):
        layout = gl.NVMMASharedLayout(128, 16, rank=2)
        signature = {
            "Desc": f"tensordesc<bf16[1, {width}],{layout!r}>",
            "PageIndexes": "*i32", "Output": "*bf16", "ROWS": "constexpr", "WIDTH": "constexpr",
        }
        source = GluonASTSource(gather_compile, signature, constexprs={"ROWS": 64, "WIDTH": width})
        try:
            compiled = triton.compile(source, target=GPUTarget("cuda", 100, 32), options={"num_warps": 4})
            ptx = compiled.asm["ptx"]
            assert ".tile::gather4" in ptx
            print(f"{triton.__version__} 64x{width}: static gather4 sites {ptx.count('.tile::gather4')}, "
                  f"shared bytes {compiled.metadata.shared}")
        except Exception as error:
            failures += 1
            print(f"{triton.__version__} 64x{width}: {type(error).__name__}: {error}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
