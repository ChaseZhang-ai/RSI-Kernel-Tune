"""Build and launch the hash-matched seed on the card's inputs."""

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SEED_SHA = "7670abf8fd6c7ef726b8d2782c0b11c4e13f4862d1ca576a7f0396a65dcb5f51"
FAILURE_FIRST = ("wl13", "wl16", "wl3")
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))


def resource_usage(cubin, path):
    path.write_bytes(cubin)
    output = subprocess.check_output(
        ["cuobjdump", "--dump-resource-usage", str(path)], text=True
    )
    resources = {}
    for match in re.finditer(r"Function\s+(\S+):\s*([^\n]+)", output):
        fields = dict(re.findall(r"([A-Z]+):(\d+)", match[2]))
        resources[match[1]] = (int(fields["REG"]), int(fields["SHARED"]))
    if not resources:
        raise RuntimeError(f"No cubin function resources reported: {output}")
    return resources


class CubinCapture:
    """Capture the seed's native build outputs without loading the cross-target cubin."""

    def __init__(self, driver):
        self.driver = driver

    def __getattr__(self, name):
        return getattr(self.driver, name)

    def cuModuleLoadData(self, cubin):
        self.cubin = cubin
        return 0, None

    def cuModuleGetFunction(self, module, symbol):
        return 0, symbol.decode().rstrip("\0")

    def cuFuncSetAttribute(self, *args):
        return (0,)


def expected_launch(m, strided, sm_limit):
    if m == 0:
        return None
    if strided:
        return "_strided_gemm", ((m + 31) // 32, 8, 1)
    if m == 1:
        return "gemv_direct_2", (128, 1, 1)
    for ceiling, tm, tn, cluster, warps, order in (
        (8, 8, 16, 7, 8, "swap"),
        (16, 16, 8, 7, 8, "normal"),
        (32, 16, 16, 7, 8, "normal"),
        (64, 32, 16, 7, 8, "normal"),
        (128, 32, 32, 8, 7, "normal"),
    ):
        if m <= ceiling:
            return (
                f"mma_{tm}_{tn}_{cluster}_{warps}_{order}",
                (256 // tn * cluster, (m + tm - 1) // tm, 1),
            )
    if m <= 1024:
        return "_tma_gemm:32x64x128:swap=1:store=1", (((m + 31) // 32) * 4, 1, 1)
    return "_tma_gemm:128x256x64:swap=0:store=0", (min((m + 127) // 128, sm_limit), 1, 1)


class Smoke:
    def __init__(self, seed, triton, target, path):
        self.seed = seed
        self.triton = triton
        self.target = target
        self.path = path
        self.driver = seed.driver
        self.native = seed._native
        self.native_resources = {}
        self.triton_resources = {}

    def build_native(self):
        capture = CubinCapture(self.driver)
        with patch.object(self.seed, "driver", capture):
            variants = self.seed._module.__wrapped__(10, 0, 0)
        resources = resource_usage(capture.cubin, self.path)
        self.native_resources = {
            name: (*resources[symbol], dynamic, 0)
            for name, (symbol, dynamic) in variants.items()
        }
        self.audit_native(variants)

    def audit_native(self, variants):
        pass

    def audit_triton(self, cross):
        pass

    def observe(self, route, grid, threads, cluster, resources):
        self.launches.append((route, grid))
        if self.launches != [self.expected]:
            raise RuntimeError(f"expected {self.expected}, observed {self.launches}")
        regs, static, dynamic, tmem = resources
        shared = static + dynamic
        warps = (threads + 31) // 32
        registers_per_cta = ((regs * 32 + 255) // 256 * 256) * warps
        shared_per_cta = (shared + 255) // 256 * 256
        tmem_per_cta = max(32, 1 << (tmem - 1).bit_length()) if tmem else 0
        resident_upper_bound = min(
            32, 64 // warps, 2048 // threads,
            65536 // registers_per_cta if registers_per_cta else 32,
            (228 * 1024) // shared_per_cta if shared_per_cta else 32,
            512 // tmem_per_cta if tmem_per_cta else 32,
        )
        if not (
            0 < threads <= 1024 and 1 <= cluster <= 8 and 0 <= regs <= 255
            and 0 <= static <= 48 * 1024 and 0 <= shared <= 227 * 1024
            and 0 <= tmem <= 512 and resident_upper_bound >= 1
        ):
            raise RuntimeError(f"B200 resource limits exceeded: {resources}, {threads=}, {cluster=}")
        self.resources = (
            f"regs={regs},smem={static}+{dynamic},tmem_cols={tmem_per_cta},"
            f"cluster={cluster},cta_per_sm<={resident_upper_bound}"
        )
        self.stage = "launch"
        print(f"{self.label} launch {route} grid={grid} threads={threads} {self.resources}", flush=True)

    def run_native(self, A, B, C, name, x, y, threads, clustered):
        self.route = name
        self.cluster = int(name.split("_")[3]) if clustered else 1
        self.stage = "B200 native build"
        if not self.native_resources:
            self.build_native()
        self.stage = "local native build"
        self.native(A, B, C, name, x, y, threads, clustered)

    def __getattr__(self, name):
        return getattr(self.driver, name)

    def cuModuleLoadData(self, cubin):
        self.stage = "local native module load"
        return self.driver.cuModuleLoadData(cubin)

    def native_launch(self, grid, threads, dynamic):
        resources = self.native_resources[self.route]
        if dynamic != resources[2]:
            raise RuntimeError(f"dynamic shared bytes differ: {dynamic} vs {resources[2]}")
        self.stage = "resource and dispatch checks"
        self.observe(self.route, grid, threads, self.cluster, resources)

    def cuLaunchKernel(self, fn, x, y, z, bx, by, bz, dynamic, *args):
        self.native_launch((x, y, z), bx * by * bz, dynamic)
        result = self.driver.cuLaunchKernel(fn, x, y, z, bx, by, bz, dynamic, *args)
        return self.launch_result(result)

    def cuLaunchKernelEx(self, config, fn, *args):
        self.native_launch(
            (config.gridDimX, config.gridDimY, config.gridDimZ),
            config.blockDimX * config.blockDimY * config.blockDimZ, config.sharedMemBytes,
        )
        return self.launch_result(self.driver.cuLaunchKernelEx(config, fn, *args))

    @staticmethod
    def launch_result(result):
        code = result[0]
        if int(code):
            raise RuntimeError(f"{code.name} ({int(code)})")
        return result

    def watch_triton(self, jit):
        smoke = self

        class WatchedJit:
            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    route = jit.__name__
                    if route == "_tma_gemm":
                        tm, tn, tk, workers, swap, store = args[5:]
                        if workers != grid[0]:
                            raise RuntimeError("worker specialization and grid differ")
                        route += f":{tm}x{tn}x{tk}:swap={int(swap)}:store={int(store)}"
                    smoke.route = route
                    smoke.stage = "local Triton build"
                    local = jit.run(*args, grid=grid, warmup=True, **kwargs)
                    smoke.stage = "B200 Triton build"
                    if local.hash not in smoke.triton_resources:
                        cross = smoke.triton.compile(local.src, target=smoke.target, options=kwargs)
                        if not re.search(r"(?m)^\s*\.target\s+sm_100a\b", cross.asm["ptx"]):
                            raise RuntimeError("cross-compiled PTX does not target SM100a")
                        regs, static = resource_usage(cross.kernel, smoke.path)[cross.name]
                        smoke.triton_resources[local.hash] = (
                            int(cross.metadata.num_ctas),
                            (regs, static, cross.metadata.shared, getattr(cross.metadata, "tmem_size", 0) or 0),
                        )
                        smoke.audit_triton(cross)
                    cluster, resources = smoke.triton_resources[local.hash]
                    smoke.stage = "local Triton module load"
                    local._init_handles()
                    smoke.stage = "resource and dispatch checks"
                    smoke.observe(
                        route, (*grid, *((1,) * (3 - len(grid)))),
                        kwargs["num_warps"] * 32, cluster, resources,
                    )
                    return jit[grid](*args, **kwargs)
                return launch

        return WatchedJit()


def main(smoke_class=Smoke, failure_first=FAILURE_FIRST):
    sha = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if sha != SEED_SHA:
        raise RuntimeError(f"Expected official seed {SEED_SHA}, found {sha}")

    with tempfile.TemporaryDirectory(prefix="seed-smoke-", dir=ROOT / "notes") as temp:
        temp = Path(temp)
        os.environ["TRITON_CACHE_DIR"] = str(temp / "triton")
        os.environ.setdefault("FK_TARGET_SMS", "148")

        import torch
        import triton
        from triton.backends.compiler import GPUTarget

        import kernel as seed
        from eval.leaderboard import SOL_SEED, allocate_outputs, gen_inputs, load_problem, workload_views

        device = torch.device("cuda", torch.cuda.current_device())
        major, minor = torch.cuda.get_device_capability(device)
        real_sms = torch.cuda.get_device_properties(device).multi_processor_count
        override = int(os.environ["FK_TARGET_SMS"])
        sm_limit = min(real_sms, override) if override > 0 else real_sms
        print(f"source={sha} B200_build=sm_100a local_build=sm_{major}{minor}a {real_sms=} {sm_limit=}", flush=True)

        views = {p["_wl_name"]: p for p in workload_views(load_problem())}
        ordered = [*failure_first, *(name for name in views if name not in failure_first)]
        cases = [(name, views[name]) for name in ordered]
        four = views["wl7"]
        empty = {**four, "workload": {**four["workload"], "axes": {"M": 0}, "uuid": "synthetic"}}
        cases.extend((("strided", four), ("empty", empty)))
        smoke = smoke_class(seed, triton, GPUTarget("cuda", 100, 32), temp / "kernel.cubin")

        summary = {}
        with (
            patch.object(seed, "driver", smoke),
            patch.object(seed, "_native", smoke.run_native),
            patch.object(seed, "_strided_gemm", smoke.watch_triton(seed._strided_gemm)),
            patch.object(seed, "_tma_gemm", smoke.watch_triton(seed._tma_gemm)),
        ):
            for name, problem in cases:
                workload = problem["workload"]
                smoke.label = f"{name} {'synthetic' if name == 'strided' else workload['uuid']}"
                smoke.stage = "input setup"
                smoke.route = "unselected"
                smoke.launches = []
                smoke.expected = expected_launch(workload["axes"]["M"], name == "strided", sm_limit)
                print(f"{smoke.label} begin expected={smoke.expected}", flush=True)
                try:
                    torch.manual_seed(SOL_SEED)
                    a, b = gen_inputs(problem, device)
                    c, = allocate_outputs(problem, device)
                    if name == "strided":
                        a_view = torch.empty((a.shape[0], a.shape[1] * 2), dtype=a.dtype, device=device)[:, ::2]
                        a_view.copy_(a)
                        a = a_view
                    torch.cuda.synchronize(device)
                    metadata = [(tuple(t.shape), t.stride(), str(t.dtype), t.data_ptr() % 32) for t in (a, b, c)]
                    print(f"{smoke.label} A/B/C(shape,strides,dtype,address_mod_32)={metadata}", flush=True)
                    smoke.stage = "specialization selection"
                    seed.run(a, b, c)
                    smoke.stage = "synchronization"
                    torch.cuda.synchronize(device)
                    smoke.stage = "dispatch coverage"
                    if smoke.launches != ([smoke.expected] if smoke.expected else []):
                        raise RuntimeError(f"expected {smoke.expected}, observed {smoke.launches}")
                    print(f"{smoke.label} synchronized compute_launches={len(smoke.launches)}", flush=True)
                    launch = (*smoke.launches[0], smoke.resources) if smoke.launches else ("zero launches", (), "")
                    summary.setdefault(launch, []).append(name)
                except Exception as exc:
                    raise RuntimeError(f"{smoke.label} route={smoke.route} first_stage={smoke.stage}: {exc}") from exc
        print(f"SM100a build and sm_{major}{minor}a synchronization passed source={sha}")
        for (route, grid, resources), labels in summary.items():
            print(f"{','.join(labels)} {route} {grid} {resources}".rstrip())
        return smoke


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"{type(error).__name__}: {error}", flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise SystemExit(1)
    print("PROBE PASS max_diff=n/a", flush=True)
