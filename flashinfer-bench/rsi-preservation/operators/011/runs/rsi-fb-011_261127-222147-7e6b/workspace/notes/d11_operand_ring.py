"""Check the persistent ready/free handoff at each prescribed shorter depth."""

from hashlib import sha256
import os
from pathlib import Path
import re
import tempfile

from d07_seed_smoke import ROOT, SEED, LaunchCapture, check_build


def check_handoff(binary, depth):
    ir = binary.asm["ttgir"]
    operand_rings = re.findall(rf"local_alloc .*memdesc<{depth}x128x64xf16,", ir)
    barrier_rings = re.findall(rf"local_alloc .*memdesc<{depth}x1xi64,", ir)
    assert len(operand_rings) == len(barrier_rings) == 2, depth

    load, mma = re.split(r"^\s*partition[01]\(", ir, flags=re.MULTILINE)[1:]
    slot_index = r"(%\w+) = ttg\.memdesc_index (%\w+)\[(%\w+)\]"
    kth_barrier = rf"{slot_index} : !ttg.memdesc<{depth}x1xi64,"
    arg_order = [re.findall(r"(%\w+):", role.splitlines()[0]) for role in (load, mma)]
    supply_free, supply_ready = re.findall(kth_barrier, load)
    consume_ready, consume_free = re.findall(kth_barrier, mma)
    for supplier, consumer in ((supply_ready, consume_ready), (supply_free, consume_free)):
        assert arg_order[0].index(supplier[1]) == arg_order[1].index(consumer[1])
    assert supply_ready[1] != supply_free[1]

    for role, (first, second) in ((load, (supply_free, supply_ready)),
                                  (mma, (consume_ready, consume_free))):
        slot = first[2]
        assert second[2] == slot
        sequence, divisor = re.search(rf"{slot} = arith\.remsi (%\w+), (%\w+)", role).groups()
        assert f"{divisor} = arith.constant {depth} : i32" in role
        lap = re.search(rf"(%\w+) = arith\.divsi {sequence}, {divisor}", role)[1]
        phase, one = re.search(rf"(%\w+) = arith\.andi {lap}, (%\w+)", role).groups()
        assert f"{one} = arith.constant 1 : i32" in role
        if role == load:
            phase = re.search(rf"(%\w+) = arith\.xori {phase}, {one}", role)[1]
        wait = f"wait_barrier {first[0]}, {phase},"
        action = (f"barrier_expect {second[0]}, 32768," if role == load
                  else "tc_gen5_mma ")
        assert role.index(wait) < role.index(action)
    assert mma.index("tc_gen5_mma ") < mma.index(f"tc_gen5_commit {consume_free[0]} ")
    print(f"Depth {depth}: supply waits on previous-lap free and publishes both operands "
          "to ready; MMA waits on current-lap ready and commits to free", flush=True)


def main(scratch):
    os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton")
    os.environ["FK_TARGET_SMS"] = "148"
    import numpy as np
    import torch
    import triton
    from triton.backends.compiler import GPUTarget
    import kernel

    assert sha256(Path(kernel.__file__).read_bytes()).hexdigest() == SEED
    calls = []
    kernel._persistent = LaunchCapture("_persistent", kernel._persistent, calls)
    bn, seed_depth, width, group, warps = kernel._PERSISTENT_KNOBS[256]
    assert (bn, seed_depth, width, group, warps) == (128, 6, 64, 8, 4)

    # Each row selects one distinct K beat. Both row tiles cover all 64 beats.
    n, k = 28672, 4096
    weights = np.random.default_rng(23).integers(-63, 64, (n, 64)).astype(np.float16)
    b = torch.zeros((n, k), dtype=torch.float16, device="cuda")
    b[:, 11::64].copy_(torch.from_numpy(weights))
    max_diff = 0.0
    for depth in (seed_depth, 5, 4):
        kernel._PERSISTENT_KNOBS[256] = (bn, depth, width, group, warps)
        for m in (256, 136):
            rows = np.arange(m)
            beat = rows % 64
            activation = (1 - 2 * (rows // 64 % 2)).astype(np.float16)
            sparse = np.zeros((m, k), dtype=np.float16)
            sparse[rows, beat * 64 + 11] = activation
            a = torch.from_numpy(sparse).to("cuda")
            c = torch.full((m, n), float("nan"), dtype=torch.float16, device="cuda")
            print(f"Launching M={m}, depth={depth}", flush=True)
            kernel.run(a, b, c)
            torch.cuda.synchronize()
            assert len(calls) == 1
            _, grid, args, options, compiled = calls.pop()
            assert grid == (148,) and args[3:] == (group, bn, depth)
            assert compiled.n_spills == 0
            if m == 256:
                built = triton.compile(compiled.src, target=GPUTarget("cuda", 100, 32),
                                       options=options)
                check_build("_persistent", m, (bn, depth, width), built, scratch)
                check_handoff(built, depth)
                assert built.metadata.shared <= (depth + 0.5) * 32768 + 256
            expected = weights[:, beat].T * activation[:, None]
            actual = c.cpu().numpy()
            diff = float(np.max(np.abs(actual.astype(np.float32) - expected)))
            max_diff = max(max_diff, diff) if np.isfinite(diff) else float("inf")
            print(f"M={m}, depth={depth}, max_diff={diff}", flush=True)
    print(f"PROBE {'PASS' if max_diff == 0 else 'FAIL'} max_diff={max_diff}", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix=".d11-ring-", dir=ROOT) as scratch:
        main(Path(scratch))
