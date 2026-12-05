"""Launch the student entry at every card shape and inspect the actual launches."""

import re
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from triton.compiler import CompiledKernel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel


WORKLOADS = (
    (192, 4, 2), (24, 4, 2), (32, 4, 2), (4, 4, 2), (1088, 8, 4),
    (136, 4, 2), (2528, 8, 4), (316, 4, 2), (520128, 16, 4),
    (65016, 32, 2), (396256, 16, 4), (49532, 32, 2), (2048, 8, 4),
    (256, 4, 2),
)


def main():
    actual_launches = []
    launcher = CompiledKernel.run.fget

    def trace(self):
        launch = launcher(self)

        def traced(grid_x, grid_y, grid_z, *args):
            result = launch(grid_x, grid_y, grid_z, *args)
            actual_launches.append((self, (grid_x, grid_y, grid_z)))
            return result

        return traced

    def tensor(size, offset):
        return torch.empty(size + offset, device="cuda", dtype=torch.bfloat16)[offset:]

    def smoke(batch, rows, warps, offsets):
        x = tensor(batch * 128, offsets[0]).view(batch, 128)
        w = tensor(128, offsets[1])
        y = tensor(batch * 128, offsets[2]).view(batch, 128)
        actual_launches.clear()
        assert kernel.run(x, w, y) is None
        torch.cuda.synchronize()
        if not batch:
            assert not actual_launches
            print("batch=0 launches=0", flush=True)
            return
        assert len(actual_launches) == 1, (batch, offsets, len(actual_launches))
        compiled, grid = actual_launches[0]
        assert grid == ((batch + rows - 1) // rows, 1, 1), (batch, grid)
        assert compiled.metadata.num_warps == warps, (batch, compiled.metadata)
        assert compiled.metadata.shared == 0, (batch, compiled.metadata.shared)
        assert compiled.n_spills == 0, (batch, compiled.n_spills)
        assert 0 < compiled.n_regs <= 255, (batch, compiled.n_regs)
        full_index = compiled.src.fn.arg_names.index("FULL")
        assert compiled.src.constants[(full_index,)] == (batch % rows == 0)
        instructions = sorted(set(re.findall(r"(?:ld|st)\.global[.\w]+", compiled.asm["ptx"])))
        print(
            f"batch={batch} offsets={offsets} grid={grid} block={(32 * warps, 1, 1)} "
            f"full={batch % rows == 0} variant={compiled.hash[:12]} "
            f"shared={compiled.metadata.shared} regs={compiled.n_regs} "
            f"spills={compiled.n_spills} accesses={','.join(instructions)}",
            flush=True,
        )

    with patch.object(CompiledKernel, "run", property(trace)):
        smoke(0, 4, 2, (0, 0, 0))
        for batch, rows, warps in WORKLOADS:
            smoke(batch, rows, warps, (0, 0, 0))
        for batch, rows, warps in (
            (4, 4, 2), (5, 4, 2), (520, 8, 4), (521, 8, 4),
            (4128, 32, 2), (4129, 32, 2), (131088, 16, 4), (131089, 16, 4),
        ):
            for offsets in ((0, 0, 0), (4, 8, 12), (1, 3, 5)):
                smoke(batch, rows, warps, offsets)
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
