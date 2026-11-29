"""Certify dispatch and focused numerical coverage for the inherited seed."""

from hashlib import sha256
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SEED_HASH = "e8cdfd8fd54725feb46ea6ad91cf93308ad89851a3657ba5dd1fee3ca252e44d"
FOCUSED = ("wl3", "wl6")
OFFSETS = {
    "h+2": (1, 0, 0, 0),
    "r+2": (0, 1, 0, 0),
    "w+2": (0, 0, 1, 0),
    "y+2": (0, 0, 0, 1),
    "all+2": (1, 1, 1, 1),
    "all+16": (8, 8, 8, 8),
}


def binary_resources(path):
    report = subprocess.check_output(["cuobjdump", "--dump-resource-usage", path], text=True)
    pattern = r"Function (\w+):\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)"
    return {name: tuple(map(int, values)) for name, *values in re.findall(pattern, report)}


def fits_b200(resources, dynamic_shared=0):
    registers, stack, static_shared, local = resources
    return (
        registers <= 255
        and registers * 128 <= 65536
        and static_shared + dynamic_shared <= 48 * 1024
        and stack == local == 0
    )


def compile_b200(kernel, scratch):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    def save_cubin(cubin):
        path = scratch / "native.cubin"
        path.write_bytes(cubin)
        return (0, path)

    # Run the seed's compiler without loading the B200 cubin on a GB300.
    with patch.object(kernel.driver, "cuModuleLoadData", save_cubin), patch.object(
        kernel.driver, "cuModuleGetFunction", side_effect=lambda module, name: (0, name)
    ):
        path, _, _ = kernel._compile(10, 0, 0)
    native = binary_resources(path)
    native_ok = set(native) == {"small", "row_pair"} and all(map(fits_b200, native.values()))

    signature = dict.fromkeys(kernel._unaligned_row.arg_names, "*bf16")
    fallback_ok = True
    fallback = []
    for mask in (0, 7, 11, 13, 14, 15):
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(4) if mask & (1 << i)}
        source = ASTSource(kernel._unaligned_row, signature, attrs=attrs)
        result = kernel.triton.compile(source, target=GPUTarget("cuda", 100, 32),
                                       options={"num_warps": 4})
        path = scratch / f"fallback-{mask}.cubin"
        path.write_bytes(result.asm["cubin"])
        resources = binary_resources(path)["_unaligned_row"]
        dynamic_shared = result.metadata.shared
        fallback_ok &= fits_b200(resources, dynamic_shared) and result.metadata.tmem_size == 0
        fallback.append(f"{mask}:{resources[0]}/{resources[2] + dynamic_shared}")
    print(f"FACT B200 builds native={'PASS' if native_ok else 'FAIL'} "
          f"small={native['small'][0]}/{native['small'][2]} "
          f"row_pair={native['row_pair'][0]}/{native['row_pair'][2]} "
          f"Triton={'PASS' if fallback_ok else 'FAIL'} masks={','.join(fallback)} "
          "(registers/thread and shared bytes/CTA incl. reserved); zero local/stack/TMEM on PASS")
    return native_ok and fallback_ok


def make_view(tensor, offset, copy_input):
    import torch

    storage = torch.empty(tensor.numel() + offset, dtype=tensor.dtype, device=tensor.device)
    view = storage[offset:].view(tensor.shape)
    if copy_input:
        view.copy_(tensor)
    assert view.is_contiguous() and view.data_ptr() % 32 == offset * tensor.element_size()
    return view


def check_smoke(card, kernel, device):
    import torch
    from eval import leaderboard
    from torch.profiler import ProfilerActivity, profile

    reference, custom = leaderboard.reference_callables(card)
    stream = torch.cuda.Stream(device=device)
    launch_facts = []
    smoke_ok = True
    focused_results = []
    with torch.cuda.stream(stream):
        for workload in leaderboard.workload_views(card):
            name = workload["_wl_name"]
            batch = workload["workload"]["axes"]["batch_size"]
            data = leaderboard.gen_inputs(workload, device, custom_inputs_fn=custom)
            output, = leaderboard.allocate_outputs(workload, device)
            aligned_route = "small" if batch <= 79 else "row_pair"
            cases = [("aligned", [*data, output], aligned_route)]
            if name in FOCUSED:
                for label, offsets in OFFSETS.items():
                    tensors = [make_view(tensor, offset, i < len(data))
                               for i, (tensor, offset) in enumerate(zip([*data, output], offsets))]
                    cases.append((label, tensors, "_unaligned_row"))

            for label, tensors, expected in cases:
                try:
                    assert (all(tensor.data_ptr() % 32 == 0 for tensor in tensors)
                            == (label == "aligned"))
                    kernel.run(*tensors)
                    stream.synchronize()
                    with profile(activities=[ProfilerActivity.CUDA]) as profiler:
                        kernel.run(*tensors)
                        stream.synchronize()
                except Exception:
                    print(f"FACT launch/trace exception workload={name} batch={batch} case={label} "
                          f"expected_kernel={expected}", flush=True)
                    raise
                names = [event[0] for event in leaderboard._kernel_events(profiler)]
                matched = len(names) == 1 and (
                    names[0] == expected or names[0].startswith(expected + "_")
                )
                smoke_ok &= matched
                if not matched:
                    print(f"FACT unexpected trace {name}/{label} expected={expected} actual={names}")
                if label == "aligned":
                    launch_facts.append(f"{name}:{batch}:{','.join(names)}/{len(names)}")

            if name in FOCUSED:
                focused_results.append((workload, cases))

        print("FACT GB300 synchronized aligned traces (workload:batch:kernel/count) "
              + " ".join(launch_facts))

        numeric_ok = True
        max_abs = 0.0
        for workload, cases in focused_results:
            name = workload["_wl_name"]
            tolerance = leaderboard.sol_tolerance(workload)
            gold = reference(*cases[0][1][:-1])
            summaries = []
            for label, tensors, expected in cases:
                result = tensors[-1]
                stats, exceeds = leaderboard.sol_error_stats(result, gold, tolerance)
                diff = stats["max_abs"]
                passed = (
                    result.shape == gold.shape and result.dtype == gold.dtype
                    and math.isfinite(diff) and not exceeds
                )
                numeric_ok &= passed
                max_abs = max(max_abs, diff) if math.isfinite(diff) else math.inf
                summaries.append(f"{label}={'PASS' if passed else 'FAIL'}/{diff:g}"
                                 f"/{stats['matched_ratio']:.6f}")
            print(f"FACT {name} card judge (case=verdict/max_abs/matched) "
                  + " ".join(summaries))
        print(f"FACT focused offset traces expected _unaligned_row/1; "
              f"{len(OFFSETS)} offset cases per workload; traced route aggregate "
              f"{'PASS' if smoke_ok else 'FAIL'}")
    return smoke_ok, numeric_ok, max_abs


def main():
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    source_hash = sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if source_hash != SEED_HASH:
        raise RuntimeError(f"Expected inherited seed {SEED_HASH}, found {source_hash}")
    print(f"FACT source_sha256={source_hash}")

    with tempfile.TemporaryDirectory(prefix=".d01-seed-", dir=ROOT) as path:
        scratch = Path(path)
        tempfile.tempdir = path
        os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton")
        os.environ["CUDA_CACHE_PATH"] = str(scratch / "cuda")

        import kernel

        build_ok = compile_b200(kernel, scratch)
        build_verdict = f"PROBE {'PASS' if build_ok else 'FAIL'} max_diff=n/a contract=b200_build"
        if sys.argv[1:] == ["--build-only"] or not build_ok:
            print(build_verdict)
            return

        import torch
        from eval import leaderboard

        device = torch.device("cuda", torch.cuda.current_device())
        cc = torch.cuda.get_device_capability(device)
        if cc != (10, 3):
            raise RuntimeError(f"Expected GB300 capability (10, 3), found {cc}")
        torch.manual_seed(leaderboard.SOL_SEED)
        card = leaderboard.load_problem()
        smoke_ok, numeric_ok, max_abs = check_smoke(card, kernel, device)
        print(build_verdict)
        print(f"PROBE {'PASS' if smoke_ok else 'FAIL'} max_diff=n/a contract=gb300_smoke_trace")
        print(f"PROBE {'PASS' if numeric_ok else 'FAIL'} max_diff={max_abs} "
              "contract=gb300_focused_card_tolerance")


if __name__ == "__main__":
    main()
