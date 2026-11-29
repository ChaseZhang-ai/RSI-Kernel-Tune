import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import triton
from cupti import cupti
from triton.backends.compiler import GPUTarget


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel


SEED_SHA256 = "f21be2479b207d02f46262624afc51df8db7e4398949a189fb655c0ca0b31b53"
EXPECTED = {
    "wl0": ("_rms_rows", (6, 4, 1), (256, 1, 1)),
    "wl1": ("_rms_rows", (1, 4, 1), (256, 1, 1)),
    "wl2": ("_rms_rows", (34, 4, 1), (128, 1, 1)),
    "wl3": ("_rms_rows", (79, 2, 1), (128, 1, 1)),
    "wl4": ("_rms_stream", (8127, 1, 1), (256, 1, 1)),
    "wl5": ("_rms_stream", (6192, 1, 1), (256, 1, 1)),
    "wl6": ("_rms_rows", (64, 2, 1), (128, 1, 1)),
}


def log(**evidence):
    print(json.dumps(evidence, sort_keys=True), flush=True)


def main():
    source_hash = hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest()
    if source_hash != SEED_SHA256:
        log(source_sha256=source_hash, expected_sha256=SEED_SHA256)
        print("PROBE FAIL max_diff=n/a")
        return

    card = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    cases = [(item["name"], item["workload"]["uuid"], item["workload"]["axes"]["batch_size"])
             for item in card["group"]]
    assert {name for name, _, _ in cases} == EXPECTED.keys()
    torch.cuda.init()
    x = torch.ones((max(batch for _, _, batch in cases), 2048), device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(2048, device="cuda", dtype=torch.bfloat16)
    output = torch.empty_like(x)
    torch.cuda.synchronize()

    activities = []
    compiled = []
    kind = cupti.ActivityKind.CONCURRENT_KERNEL

    def complete(records):
        for rec in records:
            if rec.kind == kind:
                symbol = rec.name.decode() if isinstance(rec.name, bytes) else rec.name
                activities.append((symbol, (rec.grid_x, rec.grid_y, rec.grid_z),
                                   (rec.block_x, rec.block_y, rec.block_z)))

    def capture(jit_fn):
        launch = jit_fn.run

        def traced_launch(*args, **kwargs):
            result = launch(*args, **kwargs)
            compiled.append(result)
            return result

        return patch.object(jit_fn, "run", traced_launch)

    passed = True
    single_row = None
    log(source_sha256=source_hash, triton_version=triton.__version__,
        device=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability())
    cupti.activity_enable(kind)
    try:
        cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), complete)
        with capture(kernel._rms_rows), capture(kernel._rms_stream):
            for name, uuid, batch in cases:
                first_activity, first_compile = len(activities), len(compiled)
                kernel.run(x[:batch], weight, output[:batch])
                torch.cuda.synchronize()
                cupti.activity_flush_all(0)
                launches = activities[first_activity:]
                specializations = compiled[first_compile:]
                symbol, grid, block = EXPECTED[name]
                matches = (len(launches) == len(specializations) == 1
                           and symbol in launches[0][0]
                           and launches[0][1:] == (grid, block)
                           and specializations[0].src.fn.__name__ == symbol)
                log(workload=name, uuid=uuid, batch=batch, synchronized=True,
                    launches=launches, compile_count=len(specializations), parity=matches)
                if name == "wl1" and matches:
                    single_row = (uuid, specializations[0])
                passed &= matches
    finally:
        cupti.activity_disable(kind)
        cupti.finalize()

    if single_row is not None:
        uuid, local = single_row
        opts = {key: getattr(local.metadata, key)
                for key in ("num_warps", "num_stages", "enable_fp_fusion")}
        target = GPUTarget("cuda", 100, local.metadata.target.warp_size)
        graded = triton.compile(local.src, target=target, options=opts)
        ptx_target = next(line.split()[1].rstrip(",") for line in graded.asm["ptx"].splitlines()
                          if line.lstrip().startswith(".target "))
        matches = graded.metadata.target == target and ptx_target == "sm_100a"
        log(workload="wl1", uuid=uuid, source_sha256=source_hash,
            signature=local.src.signature, constants={str(k): v for k, v in local.src.constants.items()},
            attrs={str(k): v for k, v in local.src.attrs.items()}, launch_options=opts,
            local_cubin_sha256=hashlib.sha256(local.asm["cubin"]).hexdigest(),
            target=ptx_target, target_compile=matches,
            target_cubin_sha256=hashlib.sha256(graded.asm["cubin"]).hexdigest(),
            target_shared_bytes=graded.metadata.shared)
        passed &= matches

    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
