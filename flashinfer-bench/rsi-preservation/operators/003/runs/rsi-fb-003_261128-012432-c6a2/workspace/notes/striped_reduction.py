"""D0.2 exchange certificate and synchronized smoke for the D0.1 delivery.

B200 #107665 failed the two paired workloads and #106685 failed the first.
The #106583 seed scored 0.678822 with full coverage. #107840 scored 0.669344
with full coverage. The pair uses the #106583 device body for both launches.
"""

import ctypes
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from cuda.bindings import nvrtc


ROOT = Path(__file__).resolve().parents[1]
CUDA_BIN = Path(shutil.which("nvdisasm")).resolve().parent
SEED_SHA = "a6a50bb01f67fd25e6bd51fa5fb4e3a8b8dee8a356d3f64551db90bc76f12be0"
CANDIDATE_SHA = "b596c69c56a72871894382baa95f4a1a8babd387f72cd6a97467c2f443976a8f"
AFFECTED = ("042aaf83-e452-482a-844f-0267918beaf2", "37a25eac-6754-4c33-b5ca-37775bd5acc9")
SEGMENTS = ((0x0000, 0x04A0, 36), (0x04B0, 0x0560, 29),
            (0x0570, 0x06D0, 41), (0x06E0, 0x09C0, 33))

# Physical registers holding excluded accumulators, as identified in the seed SASS.
# The shuffle destination still counts whenever it is an input to the FADD.
ACCUMULATORS = (
    (0x03C0, 0x04A0, (12, 13)), (0x03E0, 0x0490, (14, 15)),
    (0x04B0, 0x04C0, (12,)), (0x04D0, 0x04E0, (13,)),
    (0x04F0, 0x0500, (14,)), (0x0510, 0x0520, (15,)),
    (0x0520, 0x0540, (40,)), (0x0540, 0x0550, (2,)),
    (0x0690, 0x0690, (12,)),
)


def prepare_nvrtc():
    # Resolve the toolkit NVRTC before torch can load a different version.
    library = ctypes.CDLL(str(CUDA_BIN.parent / "lib64" / "libnvrtc.so.13"))
    status, major, minor = nvrtc.nvrtcVersion()
    assert int(status) == 0 and (major, minor) == (13, 2), (status, major, minor)
    return library


def compile_cubin(mod, cc):
    checked = mod._checked
    program = checked(nvrtc.nvrtcCreateProgram(mod._CUDA.encode(), b"fused_rmsnorm.cu", 0, [], []))
    flags = [f"--gpu-architecture=sm_{cc}".encode(), b"--std=c++17"]
    try:
        status = nvrtc.nvrtcCompileProgram(program, len(flags), flags)[0]
        if int(status):
            log = bytearray(checked(nvrtc.nvrtcGetProgramLogSize(program)))
            checked(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode(errors="replace"))
        cubin = bytearray(checked(nvrtc.nvrtcGetCUBINSize(program)))
        checked(nvrtc.nvrtcGetCUBIN(program, cubin))
        return cubin
    finally:
        checked(nvrtc.nvrtcDestroyProgram(program))


def certify_build(candidate, seed):
    previous_listing = None
    for cc in (100, 103):
        with TemporaryDirectory(dir=ROOT / "notes") as directory:
            cubin = Path(directory) / "paired.cubin"
            seed_bytes = compile_cubin(seed, cc)
            assert seed_bytes == compile_cubin(candidate, cc), cc
            cubin.write_bytes(seed_bytes)
            resources = subprocess.check_output(
                [CUDA_BIN / "cuobjdump", "--dump-resource-usage", cubin], text=True,
            )
            listing = subprocess.check_output(
                [CUDA_BIN / "nvdisasm", "--print-code", "--life-range-mode", "narrow", cubin],
                text=True,
            )
        split_four_resources = resources.split("Function split_four:", 1)[1].splitlines()[1]
        assert re.search(r"REG:46\s+STACK:0\s+SHARED:1080\s+LOCAL:0\b", split_four_resources)
        print(f"cc={cc} seed_and_delivery_cubins=identical {split_four_resources.strip()}")

        section = listing.split(".text.split_four:", 1)[1]
        instructions = {
            int(pc, 16): (op.strip(), int(count), live)
            for pc, op, count, live in re.findall(
                r"/\*([0-9a-f]+)\*/[ \t]+([^;\n]+);[ \t]*// \|[ \t]*(\d+) ([^|\n]*)\|", section,
            )
        }
        exchange = [(pc, op) for pc, (op, _, _) in instructions.items()
                    if re.search(r"\b(?:STS|LDS|BAR\.SYNC|LDL|STL)\b", op)]
        assert exchange == [
            (0x0550, "@!P1 STS [R43], R2"),
            (0x0560, "BAR.SYNC.DEFER_BLOCKING 0x0"),
            (0x0570, "LDS.128 R12, [UR4]"),
            (0x0580, "LDS.128 R16, [UR4+0x10]"),
            (0x0590, "LDS.128 R20, [UR4+0x20]"),
            (0x05A0, "LDS.64 R40, [UR4+0x30]"),
        ], exchange
        assert instructions[0x0150][0] == "LOP3.LUT P1, RZ, R2, 0x1f, RZ, 0xc0, !PT"
        assert instructions[0x0160][0] == "UMOV UR4, 0x400"

        def non_accumulator_count(pc):
            _, count, live = instructions[pc]
            live = live[:46]
            assert sum(state != " " for state in live) == count, (pc, count, live)
            excluded = {reg for start, end, regs in ACCUMULATORS if start <= pc <= end for reg in regs}
            assert all(live[reg] != " " for reg in excluded), (pc, excluded, live)
            return count - len(excluded)

        peaks = tuple(max(non_accumulator_count(pc) for pc in range(start, end + 1, 16))
                      for start, end, _ in SEGMENTS)
        assert peaks == tuple(cap for _, _, cap in SEGMENTS), peaks
        print(f"cc={cc} non_accumulator_GPR_peaks={peaks} user_shared_bytes=56 local_bytes=0")
        if instructions != previous_listing:
            for pc, (op, count, _) in instructions.items():
                print(f"{pc:04x} {count:2d} {op}")
        previous_listing = instructions


def certify_launches(candidate, seed):
    import torch
    from cuda.bindings import driver

    checked = candidate._checked
    problem = json.loads((ROOT / "eval" / "leaderboard" / "problem.json").read_text())
    workloads = {entry["workload"]["uuid"]: entry["workload"] for entry in problem["group"]}
    order = (*AFFECTED, *(uuid for uuid in workloads if uuid not in AFFECTED))
    plain = driver.cuLaunchKernel
    extended = driver.cuLaunchKernelEx
    records = []
    stream = torch.cuda.current_stream()

    def capture(api, function, grid, block, shared, cuda_stream, params, extra, attrs):
        name = checked(driver.cuFuncGetName(function))
        if isinstance(name, bytes):
            name = name.decode()
        assert int(checked(driver.cuCtxGetCurrent())) == context
        assert int(checked(driver.cuCtxGetDevice())) == device
        assert int(cuda_stream) == stream.cuda_stream
        assert extra == 0
        records.append((name, grid, block, shared, params[0], api, attrs))

    def launch_plain(function, gx, gy, gz, bx, by, bz, shared, cuda_stream, params, extra):
        capture("plain", function, (gx, gy, gz), (bx, by, bz), shared, cuda_stream, params, extra, ())
        if gy == 4:
            attr = driver.CUfunction_attribute
            registers = checked(driver.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_NUM_REGS, function))
            local = checked(driver.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, function))
            assert (registers, local) == (46, 0), (registers, local)
        return plain(function, gx, gy, gz, bx, by, bz, shared, cuda_stream, params, extra)

    def launch_extended(config, function, params, extra):
        cluster, policy = config.attrs
        assert config.numAttrs == 2
        ids = driver.CUlaunchAttributeID
        assert cluster.id == ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        assert policy.id == ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
        assert policy.value.clusterSchedulingPolicyPreference == (
            driver.CUclusterSchedulingPolicy.CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING
        )
        dims = cluster.value.clusterDim
        capture("extended", function, (config.gridDimX, config.gridDimY, config.gridDimZ),
                (config.blockDimX, config.blockDimY, config.blockDimZ), config.sharedMemBytes,
                config.hStream, params, extra, (dims.x, dims.y, dims.z))
        return extended(config, function, params, extra)

    max_diff = 0.0
    rng = torch.Generator(device="cuda").manual_seed(42)
    with patch.object(driver, "cuLaunchKernel", launch_plain), patch.object(
        driver, "cuLaunchKernelEx", launch_extended,
    ):
        for uuid in order:
            workload = workloads[uuid]
            batch = workload["axes"]["batch_size"]
            shapes = ((batch, 7168), (batch, 7168), (7168,))
            h, r, w = (torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=rng)
                       for shape in shapes)
            out = torch.empty_like(h)
            tensors = (h, r, w, out)
            pointers = tuple(t.data_ptr() for t in tensors)
            strides = tuple(t.stride() for t in tensors)
            alignment = tuple(pointer % 32 for pointer in pointers)
            assert strides == ((7168, 1), (7168, 1), (1,), (7168, 1)) and alignment == (0,) * 4
            context = int(checked(driver.cuCtxGetCurrent()))
            device = int(checked(driver.cuCtxGetDevice()))

            records.clear()
            candidate.run(*tensors)
            stream.synchronize()
            if batch <= 40:
                expected = ("split_four", (batch, 4, 1), (448, 1, 1), 0, pointers, "plain", ())
            elif batch <= 64:
                expected = ("split_two", (batch, 2, 1), (448, 1, 1), 0, pointers, "extended", (1, 1, 1))
            else:
                expected = ("whole_row", (batch, 1, 1), (224, 1, 1), 0, pointers, "plain", ())
            assert records == [expected], records
            print(f"smoke {uuid} batch={batch} {expected[0:4]} {expected[5:]} synchronized=ok launches=1")

            if uuid in AFFECTED:
                actual = out.clone()
                out.fill_(float("nan"))
                records.clear()
                seed.run(*tensors)
                stream.synchronize()
                assert records == [(*expected[:5], "extended", (1, 1 if batch == 32 else 4, 1))], records
                assert torch.equal(actual.view(torch.int16), out.view(torch.int16)), uuid
                values = h.float() + r.float()
                inv = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + 1e-6)
                reference = ((values * inv) * w.float()).bfloat16().float()
                error = (actual.float() - reference).abs()
                matched = (error <= 0.01 + 0.01 * reference.abs()).float().mean().item()
                assert matched == 1.0, (uuid, matched)
                max_diff = max(max_diff, error.max().item())
                print(f"pair {uuid} bitwise_equal=1 matched={matched} strides={strides} ptr_mod_32={alignment} "
                      f"device={device} context={context} stream={stream.cuda_stream}")
    print(f"whole_group_synchronized={len(order)}")
    return max_diff


def main():
    toolkit_nvrtc = prepare_nvrtc()
    sys.path.insert(0, str(ROOT))
    import kernel as candidate
    from prior import submission as seed

    assert toolkit_nvrtc and all(
        hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest() == digest
        for mod, digest in ((seed, SEED_SHA), (candidate, CANDIDATE_SHA))
    )
    certify_build(candidate, seed)
    print("PROBE PASS max_diff=n/a")
    if "--compile-only" not in sys.argv:
        max_diff = certify_launches(candidate, seed)
        print("PROBE PASS max_diff=n/a")
        print(f"PROBE PASS max_diff={max_diff}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise
