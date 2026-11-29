"""Check physical CTA width and the eight-feature per-thread copy layout."""

from ctypes import c_void_p
import re

from cuda.bindings import driver
import torch
import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import CUDABackend
from triton.compiler import ASTSource


@triton.jit
def _copy_groups(x, y, GROUPS: tl.constexpr):
    group = tl.arange(0, GROUPS)
    feature = tl.arange(0, 8)
    offsets = group[:, None] * 8 + feature[None, :]
    tl.store(y + offsets, tl.load(x + offsets))


def _compile(capability, physical_warps):
    layout_warps = triton.next_power_of_2(physical_warps)
    target = GPUTarget("cuda", capability, 32)
    backend = CUDABackend(target)
    options = backend.parse_options({"num_warps": layout_warps, "num_stages": 1})
    source = ASTSource(
        _copy_groups,
        {"x": "*bf16", "y": "*bf16", "GROUPS": "constexpr"},
        {"GROUPS": layout_warps * 32},
        {(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]},
    )
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    stages = {}
    backend.add_stages(stages, options, source.language)
    attributes = vars(options).copy()
    module = source.make_ir(
        target, options, backend.get_codegen_implementation(options),
        backend.get_module_map(), context,
    )
    for name, stage in stages.items():
        if name == "ptx":
            # The trailing groups are padding, and the kernel has no
            # cross-thread operation that requires those groups.
            module, replacements = re.subn(
                rf'("nvvm\.reqntid"="){layout_warps * 32}(")',
                rf"\g<1>{physical_warps * 32}\2",
                module,
            )
            assert replacements == 1
        module = stage(module, attributes)
        if name == "ptx":
            assert f".reqntid {physical_warps * 32}\n" in module
            assert "ld.global.v4.b32" in module and "st.global.v4.b32" in module
            assert "bar.sync" not in module and "shfl.sync" not in module
            args = module.partition(".entry ")[2].partition("(")[2].partition(")")[0]
            parameter_count = args.count(".param")
    return module, attributes["name"], parameter_count


def _checked(result):
    status, *values = result
    if int(status):
        raise RuntimeError(f"CUDA driver status {status}")
    return values[0] if values else None


def _check_width(x, out, physical_warps):
    major, minor = torch.cuda.get_device_capability(x.device)
    binary, name, parameter_count = _compile(major * 10 + minor, physical_warps)
    module = _checked(driver.cuModuleLoadData(binary))
    try:
        function = _checked(driver.cuModuleGetFunction(module, name.encode()))
        pointers = (x.data_ptr(), out.data_ptr()) + (0,) * (parameter_count - 2)
        _checked(driver.cuLaunchKernel(
            function, 1, 1, 1, physical_warps * 32, 1, 1, 0,
            torch.cuda.current_stream(x.device).cuda_stream,
            (pointers, (c_void_p,) * parameter_count), 0,
        ))
        torch.cuda.synchronize(x.device)
    finally:
        _checked(driver.cuModuleUnload(module))

    end = physical_warps * 32 * 8
    expected = torch.full_like(out, -1, dtype=torch.int16)
    expected[:end] = x.view(torch.int16)[:end]
    return (out.view(torch.int16).int() - expected.int()).abs().max().item()


def main():
    bits = torch.arange(8192, 10240, device="cuda", dtype=torch.int16)
    x = bits.view(torch.bfloat16)
    errors = []
    for warps in (3, 6):
        out = torch.full_like(bits, -1).view(torch.bfloat16)
        errors.append(_check_width(x, out, warps))
    error = max(errors)
    print(f"PROBE {'PASS' if error == 0 else 'FAIL'} max_diff={float(error)}")


if __name__ == "__main__":
    main()
