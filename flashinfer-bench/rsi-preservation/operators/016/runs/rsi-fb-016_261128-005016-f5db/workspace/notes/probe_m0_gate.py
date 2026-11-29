"""Certify the current M0 tree's synchronized launches and B200 lowerings."""

import hashlib
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True


def report(message):
    print(message, file=sys.stderr, flush=True)


class CaptureLaunch:
    def __init__(self, fn, launches):
        self.fn = fn
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **options):
            report(f"launch {self.fn.__name__} grid={grid} options={options}")
            compiled = self.fn[grid](*args, **options)
            self.launches.append((self.fn.__name__, grid, compiled, options))

        return launch


def b200_lowering(source, options, scratch):
    import triton
    from triton.backends.compiler import GPUTarget

    compiled = triton.compile(source, target=GPUTarget("cuda", 100, 32), options=options)
    cubin = scratch / "probe.cubin"
    cubin.write_bytes(compiled.asm["cubin"])
    usage = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(cubin)], text=True)
    fields = {key: int(value) for key, value in re.findall(r"\b(REG|STACK|SHARED|LOCAL):\s*(\d+)", usage)}
    meta = compiled.metadata
    threads = meta.num_warps * 32
    shared = fields["SHARED"] + meta.shared
    tmem = meta.tmem_size or 0
    regs_per_warp = ((fields["REG"] * 32 + 255) // 256) * 256
    assert threads <= 1024 and fields["REG"] <= 255 and regs_per_warp * meta.num_warps <= 65536
    assert fields["SHARED"] <= 48 * 1024 and shared <= 227 * 1024 and tmem <= 512
    assert meta.num_ctas == 1 and not meta.global_scratch_size and not meta.profile_scratch_size
    ptx = compiled.asm["ptx"]
    if tmem:
        assert all(op in ptx for op in ("tcgen05.mma", "tcgen05.ld", "tcgen05.st"))
        path = "TCGEN05"
    elif "mma.sync.aligned" in ptx:
        assert "ldmatrix.sync.aligned" in ptx and "stmatrix.sync.aligned" in ptx
        path = "HMMA"
    else:
        path = "scalar"
    return meta, fields, path


def smoke(scratch):
    os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton")
    os.environ["TRITON_DISABLE_LINE_INFO"] = "0"
    os.environ["CUDA_CACHE_PATH"] = str(scratch / "cuda")
    os.environ["TMPDIR"] = str(scratch)
    tempfile.tempdir = str(scratch)
    import torch
    import triton
    import kernel
    from eval.leaderboard import SOL_SEED, allocate_outputs, gen_inputs, load_problem, workload_views

    device = torch.device("cuda")
    report(f"source_sha256={hashlib.sha256((ROOT / 'kernel.py').read_bytes()).hexdigest()}")
    report(f"device={torch.cuda.get_device_name()} cc={torch.cuda.get_device_capability()} "
           f"triton={triton.__version__} torch={torch.__version__} cuda={torch.version.cuda}")
    launches = []
    lowerings = {}
    for name in ("_one_key", "_tiny", "_single_sequence", "_packed", "_gluon_long"):
        setattr(kernel, name, CaptureLaunch(getattr(kernel, name), launches))

    def launch_case(label, inputs, outputs, expected, expected_path):
        launches.clear()
        report(f"case={label} tensors=" + str([
            (tuple(x.shape), x.stride(), str(x.dtype), x.data_ptr() % 16)
            for x in (*inputs, *outputs) if isinstance(x, torch.Tensor)
        ]))
        report(f"case={label} qo_indptr={inputs[3].tolist()} kv_indptr={inputs[4].tolist()} scale={inputs[5]}")
        kernel.run(*inputs, *outputs)
        torch.cuda.synchronize()
        assert len(launches) == 1, (label, len(launches))
        name, grid, live, options = launches[0]
        assert name == expected, (label, name, expected)
        report(f"synchronized case={label} route={name} grid={grid} "
               f"block={live.metadata.num_warps * 32} dynamic_shared={live.metadata.shared}")
        if live.hash not in lowerings:
            lowerings[live.hash] = b200_lowering(live.src, options, scratch)
        meta, fields, path = lowerings[live.hash]
        assert path == expected_path, (label, path, expected_path)
        if label.split(":", 1)[0] in {"wl0", "wl6", "wl10"}:
            assert grid == (1, 32) and meta.num_warps == 4 and meta.num_stages == 1
            assert fields["SHARED"] + meta.shared <= 48 * 1024 and not meta.tmem_size
        report(f"B200 compile-only case={label} path={path} block={meta.num_warps * 32} "
               f"stages={meta.num_stages} dynamic_shared={meta.shared} "
               f"tmem_columns={meta.tmem_size or 0} {fields}")

    problem = load_problem(ROOT / "eval/leaderboard/problem.json")
    assert not problem["definition"]["custom_inputs_entrypoint"]
    views = workload_views(problem)
    assert len(views) == 15
    for view in views:
        name = view["_wl_name"]
        random.seed(SOL_SEED)
        torch.manual_seed(SOL_SEED)
        inputs = gen_inputs(view, device)
        outputs = allocate_outputs(view, device)
        label = f"{name}:{view['workload']['uuid']}"
        if name in {"wl1", "wl7", "wl11"}:
            route, path = "_one_key", "scalar"
        elif name == "wl3":
            route, path = "_packed", "HMMA"
        elif name in {"wl4", "wl5", "wl14"}:
            route, path = "_gluon_long", "TCGEN05"
        else:
            route, path = "_single_sequence", "HMMA"
        launch_case(label, inputs, outputs, route, path)

        if name in {"wl5", "wl14"}:
            q = inputs[0]
            padded = torch.empty((*q.shape[:-1], q.shape[-1] * 2), dtype=q.dtype, device=device)
            strided_q = padded[..., ::2].copy_(q)
            launch_case(f"{name}_strided_q", [strided_q, *inputs[1:]], outputs, "_packed", "TCGEN05")
        if name == "wl0":
            q, k, v, qo, ko, scale = inputs
            tiny_inputs = [q[:2], k[:1], v[:1], qo.new_tensor([0, 2]), ko.new_tensor([0, 1]), scale]
            launch_case("tiny_one_kv", tiny_inputs, [out[:2] for out in outputs], "_tiny", "scalar")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix=".m0-smoke-", dir=ROOT / "notes") as scratch:
        smoke(Path(scratch))
    print("PROBE PASS max_diff=n/a")
