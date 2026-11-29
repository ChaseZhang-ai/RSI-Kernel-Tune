"""Certify the seed's launch topology on the frozen card, without judging its math.

B200 #106239 scored 0.778375 with full coverage. B200 #107657 reported
RUNTIME_ERROR at batch 7, so exercise that workload first, including the
card's shifted allocation. The latest full trial, #107810, scored 0.756158.
"""

import sys
from pathlib import Path

import torch
from cupti import cupti


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import leaderboard as card


EXPECTED = {
    7: ((7, 7, 1), (512, 1, 1)),
    1: ((1, 14, 1), (512, 1, 1)),
    32: ((32, 4, 1), (512, 1, 1)),
    18: ((18, 4, 1), (512, 1, 1)),
    539: ((539, 1, 1), (256, 1, 1)),
    14521: ((14521, 1, 1), (128, 1, 1)),
    11949: ((11949, 1, 1), (128, 1, 1)),
    64: ((64, 2, 1), (512, 1, 1)),
}


def main():
    problem = card.load_problem()
    run = card.load_entry(ROOT / problem["kernel_file"], problem["entry"])
    views = card.workload_views(problem)
    views.sort(key=lambda view: view["workload"]["axes"]["batch_size"] != 7)
    assert sorted(view["workload"]["axes"]["batch_size"] for view in views) == sorted(EXPECTED)

    device = torch.device("cuda")
    torch.manual_seed(card.SOL_SEED)
    card._apply_b200_memory_cap()
    torch.cuda.synchronize(device)

    kind = cupti.ActivityKind.CONCURRENT_KERNEL
    records = []

    def complete(activities):
        for act in activities:
            if act.kind == kind:
                records.append((
                    (act.grid_x, act.grid_y, act.grid_z),
                    (act.block_x, act.block_y, act.block_z),
                    act.registers_per_thread,
                    act.static_shared_memory + act.dynamic_shared_memory,
                ))

    def check_launch(args, expected, label):
        torch.cuda.synchronize(device)
        cupti.activity_flush_all(0)
        start = len(records)
        run(*args)
        torch.cuda.synchronize(device)
        cupti.activity_flush_all(0)
        launched = records[start:]
        print(f"{label} launches={len(launched)} grid/block/regs/shared={launched}", flush=True)
        return len(launched) == 1 and launched[0][:2] == expected

    passed = True
    cupti.activity_enable(kind)
    try:
        cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), complete)
        for view in views:
            workload = view["workload"]
            batch = workload["axes"]["batch_size"]
            label = f"{view['_wl_name']} B={batch}"
            args = card.gen_inputs(view, device) + card.allocate_outputs(view, device)
            if batch == 7:
                print(f"{label} UUID={workload['uuid']} (B200 #107657)", flush=True)
                for name, arg in zip(("input", "weight", "output"), args):
                    print(f"{name} shape={tuple(arg.shape)} stride={arg.stride()} "
                          f"dtype={arg.dtype} ptr_mod_256={arg.data_ptr() % 256}", flush=True)
            passed &= check_launch(args, EXPECTED[batch], label)
            if batch == 7:
                pool = card._Shifted(args, 2, card.SOL_SEED)
                pool.next()
                shifted = pool.next()
                print(f"{label} shifted offsets={pool.offsets[1] * card.SOL_POOL_ALIGNMENT}B "
                      f"ptr_mod_256={[arg.data_ptr() % 256 for arg in shifted]}", flush=True)
                passed &= check_launch(shifted, EXPECTED[batch], f"{label} shifted")
    finally:
        cupti.activity_disable(kind)
        cupti.finalize()

    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
