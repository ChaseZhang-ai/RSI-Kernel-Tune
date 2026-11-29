# SPDX-License-Identifier: Apache-2.0
"""Destination-passing BF16 RMSNorm for rows of width 1536."""

# The padded fallback follows RSI-Kernel-Tune's Triton RMSNorm example.
# CTA replication, prefetch, and cluster scheduling were inspired by
# QianQu/CompoundingKernel-Explorer, FlashInfer/023_rmsnorm_h1536 (Claude).
# Packed FP32 PTX arithmetic follows RSI-Kernel-Tune's 001 RMSNorm.
from ctypes import c_int, c_void_p
from functools import lru_cache
import re

import torch
import triton
import triton.language as tl
from cuda.bindings import driver
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import CUDABackend
from triton.compiler import ASTSource


_H = tl.constexpr(1536)
_EPS = tl.constexpr(1.0e-6)


@triton.jit
def _strided_row(x, w, y, xs0, xs1, ws, ys0, ys1, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < 1536
    val = tl.load(x + row * xs0 + col * xs1, valid, 0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(val * val, 0) * (1.0 / 1536) + 1.0e-6)
    weight = tl.load(w + col * ws, valid, 0).to(tl.float32)
    tl.store(y + row * ys0 + col * ys1, (val * scale) * weight, valid)


@triton.jit
def _standard_split_row(x, w, y, rows, COLS: tl.constexpr):
    # Each CTA retains its own half and reads the other half for the statistic.
    pid = tl.program_id(0)
    second = pid >= rows
    row = tl.where(second, pid - rows, pid)
    col = tl.arange(0, COLS)
    valid = col < _H // 2
    own = col + tl.where(second, _H // 2, 0)
    peer = col + tl.where(second, 0, _H // 2)
    val = tl.load(x + row * _H + own, valid, 0).to(tl.float32)
    other = tl.load(x + row * _H + peer, valid, 0).to(tl.float32)
    weight = tl.load(w + own, valid, 0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(val * val + other * other, 0) * (1.0 / _H) + _EPS)
    tl.store(y + row * _H + own, (val * scale) * weight, valid)


@triton.jit
def _standard_full_row(x, w, y, rows, ROWS: tl.constexpr, COLS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, COLS)
    offset = row[:, None] * _H + col[None, :]
    valid = col[None, :] < _H
    if ROWS > 1:
        valid = valid & (row[:, None] < rows)
    val = tl.load(x + offset, valid, 0).to(tl.float32)
    weight = tl.load(w + col[None, :], valid, 0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(val * val, 1) * (1.0 / _H) + _EPS)
    tl.store(y + offset, (val * scale[:, None]) * weight, valid)


@triton.jit
def _exact_rows(x, w, y, rows, BLOCK: tl.constexpr):
    r = tl.program_id(0) * 2 + tl.arange(0, 2)
    c = tl.arange(0, BLOCK)
    addr = x + r[:, None] * 1536 + c[None, :]
    valid = r[:, None] < rows
    a = tl.load(addr, valid, 0).to(tl.float32)
    b = tl.load(addr + 512, valid, 0).to(tl.float32)
    d = tl.load(addr + 1024, valid, 0).to(tl.float32)
    weight0 = tl.load(w + c).to(tl.float32)
    weight1 = tl.load(w + c + 512).to(tl.float32)
    weight2 = tl.load(w + c + 1024).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a + b * b + d * d, 1) * (1.0 / 1536) + 1.0e-6)
    oa = y + r[:, None] * 1536 + c[None, :]
    tl.store(oa, (a * inv[:, None]) * weight0[None, :], valid)
    tl.store(oa + 512, (b * inv[:, None]) * weight1[None, :], valid)
    tl.store(oa + 1024, (d * inv[:, None]) * weight2[None, :], valid)


@triton.jit
def _prefetch_row(base, PDL: tl.constexpr):
    prefetch: tl.constexpr = """
    {
        .reg .u32 tid;
        .reg .u64 offset, addr;
        .reg .pred active;
        mov.u32 tid, %tid.x;
        setp.lt.u32 active, tid, 24;
        mul.wide.u32 offset, tid, 128;
        add.u64 addr, $1, offset;
        @active prefetch.global.L2 [addr];
    """
    if PDL:
        return tl.inline_asm_elementwise(
            prefetch + """
                griddepcontrol.launch_dependents;
                griddepcontrol.wait;
                mov.u64 $0, 0;
            }
            """, "=l,l,~{memory}", [base], dtype=tl.int64, is_pure=False, pack=1,
        )
    tl.inline_asm_elementwise(
        prefetch + "}", "=l,l,~{memory}", [base], dtype=tl.int64, is_pure=False, pack=1,
    )
    return tl.full((), 0, tl.int64)


@triton.jit
def _row_sum(partial, WARPS: tl.constexpr):
    # One value per physical lane enters this collective. The extra
    # layout warps used during lowering never participate at launch.
    butterfly: tl.constexpr = """
    {
        .shared .align 16 .b32 warp_sums[8];
        .reg .f32 sum, other, a, b, c, d, e, f;
        .reg .u32 tid, lane, warp, offset, scratch, slot;
        .reg .pred leader;

        shfl.sync.bfly.b32 other, $1, 1, 31, -1;
        add.f32 sum, $1, other;
        shfl.sync.bfly.b32 other, sum, 2, 31, -1;
        add.f32 sum, sum, other;
        shfl.sync.bfly.b32 other, sum, 4, 31, -1;
        add.f32 sum, sum, other;
        shfl.sync.bfly.b32 other, sum, 8, 31, -1;
        add.f32 sum, sum, other;
        shfl.sync.bfly.b32 other, sum, 16, 31, -1;
        add.f32 sum, sum, other;

        mov.u32 tid, %tid.x;
        mov.u32 lane, %laneid;
        shr.u32 warp, tid, 5;
        shl.b32 offset, warp, 2;
        mov.u32 scratch, warp_sums;
        add.u32 slot, scratch, offset;
        setp.eq.u32 leader, lane, 0;
        @leader st.shared.f32 [slot], sum;
        bar.sync 0;
    """
    if WARPS == 3:
        combine: tl.constexpr = """
            ld.shared.v2.f32 {a, b}, [scratch];
            ld.shared.f32 c, [scratch+8];
            add.f32 sum, a, b;
            add.f32 sum, sum, c;
        """
    else:
        combine: tl.constexpr = """
            ld.shared.v4.f32 {a, b, c, d}, [scratch];
            ld.shared.v2.f32 {e, f}, [scratch+16];
            add.f32 a, a, b;
            add.f32 c, c, d;
            add.f32 e, e, f;
            add.f32 sum, a, c;
            add.f32 sum, sum, e;
        """
    return tl.inline_asm_elementwise(
        butterfly + combine + """
            mov.f32 $0, sum;
        }
        """, "=f,f,~{memory}", [partial], dtype=tl.float32, is_pure=False, pack=1,
    )


@triton.jit
def _aligned_row(x, w, y, rows, WARPS: tl.constexpr, GROUPS: tl.constexpr,
                 SPLIT: tl.constexpr, PDL: tl.constexpr):
    row = tl.program_id(0)
    if SPLIT:
        second_half = row >= rows
        row -= tl.where(second_half, rows, 0)

    base = x + row * 1536
    dependency = _prefetch_row(base, PDL)
    x_ready = tl.multiple_of(base + dependency, 16)
    w_ready = tl.multiple_of(w + dependency, 16)

    thread = tl.arange(0, GROUPS)
    feature = tl.arange(0, 8)
    col = thread[:, None] * 8 + feature[None, :]
    if SPLIT:
        owned_col = col + tl.where(second_half, 768, 0)
    else:
        owned_col = col

    # The launch uses only the first WARPS*32 groups of the blocked layout.
    weights = tl.load(w_ready + owned_col).to(tl.float32)
    values = tl.load(x_ready + owned_col).to(tl.float32)
    squares = values * values
    if SPLIT:
        other_col = col + tl.where(second_half, 0, 768)
        other = tl.load(x_ready + other_col).to(tl.float32)
        squares += other * other

    squares_sum = _row_sum(tl.sum(squares, 1), WARPS)
    inv = tl.rsqrt(squares_sum * (1.0 / 1536) + 1.0e-6)
    tl.store(y + row * 1536 + owned_col, (values * inv[:, None]) * weights)


@triton.jit
def _split_row(x, w, y, rows, GROUPS: tl.constexpr, PDL: tl.constexpr):
    _aligned_row(x, w, y, rows, 3, GROUPS, True, PDL)


@triton.jit
def _full_row(x, w, y, rows, GROUPS: tl.constexpr, PDL: tl.constexpr):
    _aligned_row(x, w, y, rows, 6, GROUPS, False, PDL)


def _checked(result):
    status, *values = result
    if int(status):
        raise RuntimeError(f"CUDA operation failed with {status}")
    return values[0] if values else None


def _compile_aligned(capability, warps, split, pdl):
    # Triton needs a power-of-two layout. The unused warps cover only
    # trailing columns. The inline collective handles the physical width.
    layout_warps = triton.next_power_of_2(warps)
    target = GPUTarget("cuda", capability, 32)
    backend = CUDABackend(target)
    options = backend.parse_options({"num_warps": layout_warps, "num_stages": 1})
    source = ASTSource(
        _split_row if split else _full_row,
        {"x": "*bf16", "w": "*bf16", "y": "*bf16", "rows": "i32",
         "GROUPS": "constexpr", "PDL": "constexpr"},
        {"GROUPS": layout_warps * 32, "PDL": pdl},
        {(i,): [["tt.divisibility", 16]] for i in range(3)},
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
    expected_layout = (
        "sizePerThread = [1, 8], threadsPerWarp = [32, 1], "
        f"warpsPerCTA = [{layout_warps}, 1], order = [1, 0]"
    )
    for name, stage in stages.items():
        if name == "ptx":
            module, replacements = re.subn(
                rf'("nvvm\.reqntid"="){layout_warps * 32}(")',
                rf"\g<1>{warps * 32}\2",
                module,
            )
            if replacements != 1:
                raise RuntimeError("Unexpected Triton CTA width")
        module = stage(module, attributes)
        if name == "ttgir" and expected_layout not in str(module):
            raise RuntimeError("Unexpected Triton lane layout")
        if name == "ptx":
            if f".reqntid {warps * 32}\n" not in module or module.count("bar.sync") != 1:
                raise RuntimeError("Unexpected Triton CTA collective")
            params = module.partition(".entry ")[2].partition("(")[2].partition(")")[0]
            scratch_args = params.count(".param") - 4
    if attributes["shared"] or attributes["global_scratch_size"] or attributes["profile_scratch_size"]:
        raise RuntimeError("Unexpected Triton scratch allocation")
    return module, attributes["name"], scratch_args


# Entries contain physical warps, cluster width, reserved dynamic shared
# memory, split ownership and programmatic stream serialization.
_SPLIT_PLAN = (3, 1, 0, True, False)
_FULL_ROW_PLAN = (6, 1, 0, False, False)
_ROW_PLANS = {
    7: (3, 7, 48 * 1024, True, False),
    18: (3, 9, 48 * 1024, True, False),
    64: (3, 16, 100 * 1024, True, False),
}
_SINGLE_ROW_KNOBS = {(1, 1536): (1024, 4, 1)}
_FULL_ROW_KNOBS = {(32, 1536): (2048, 8, 1)}
_PAIRED_ROW_KNOBS = (512, 2, 1)
_STRIDED_ROW_KNOBS = (2048, 4, 1)


@lru_cache(maxsize=None)
def _launch_attributes(cluster, pdl):
    attrs = []
    ids = driver.CUlaunchAttributeID
    if cluster > 1:
        attr = driver.CUlaunchAttribute()
        attr.id = ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        attr.value.clusterDim.x, attr.value.clusterDim.y, attr.value.clusterDim.z = cluster, 1, 1
        attrs.append(attr)
    if pdl:
        attr = driver.CUlaunchAttribute()
        attr.id = ids.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        attrs.append(attr)
    return attrs


def _launch_config(blocks, threads, shared, stream, attrs):
    config = driver.CUlaunchConfig()
    config.gridDimX, config.gridDimY, config.gridDimZ = blocks, 1, 1
    config.blockDimX, config.blockDimY, config.blockDimZ = threads, 1, 1
    config.sharedMemBytes, config.hStream = shared, stream
    config.attrs, config.numAttrs = attrs, len(attrs)
    return config


@lru_cache(maxsize=None)
def _aligned_function(major, minor, context, warps, split, pdl):
    binary, name, scratch_args = _compile_aligned(major * 10 + minor, warps, split, pdl)
    module = _checked(driver.cuModuleLoadData(binary))
    function = _checked(driver.cuModuleGetFunction(module, name.encode()))
    attrs = driver.CUfunction_attribute
    if split and not pdl:
        # All clustered split plans share this function and its limit.
        _checked(driver.cuFuncSetAttribute(
            function, attrs.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, _ROW_PLANS[64][2],
        ))
        _checked(driver.cuFuncSetAttribute(
            function, attrs.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100,
        ))
        _checked(driver.cuFuncSetAttribute(
            function, attrs.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1,
        ))
    return function, scratch_args


@lru_cache(maxsize=None)
def _aligned_launch_plan(major, minor, context, plan):
    warps, cluster, shared, split, pdl = plan
    function, scratch_args = _aligned_function(major, minor, context, warps, split, pdl)
    threads = warps * 32
    launch_attrs = _launch_attributes(cluster, pdl)
    if cluster > 8:
        config = _launch_config(cluster, threads, shared, 0, launch_attrs)
        if _checked(driver.cuOccupancyMaxPotentialClusterSize(function, config)) < cluster:
            launch_attrs = _launch_attributes(1, pdl)
    return function, threads, shared, split, launch_attrs, scratch_args


def _launch_aligned(x, w, y, rows, plan):
    device = y.device
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device).cuda_stream
        context = int(_checked(driver.cuCtxGetCurrent()))
        function, threads, shared, split, attrs, scratch_args = _aligned_launch_plan(
            *torch.cuda.get_device_capability(device), context, plan,
        )
        blocks = rows * 2 if split else rows
        args = (
            (x.data_ptr(), w.data_ptr(), y.data_ptr(), rows) + (0,) * scratch_args,
            (c_void_p, c_void_p, c_void_p, c_int) + (c_void_p,) * scratch_args,
        )
        if attrs:
            config = _launch_config(blocks, threads, shared, stream, attrs)
            _checked(driver.cuLaunchKernelEx(config, function, args, 0))
        else:
            _checked(driver.cuLaunchKernel(function, blocks, 1, 1, threads, 1, 1, shared, stream, args, 0))


def run(hidden_states, weight, output):
    x, w, y = hidden_states, weight, output
    rows = x.shape[0]
    if not rows:
        return
    if any(not t.is_contiguous() or t.data_ptr() % 16 for t in (x, w, y)):
        block, warps, stages = _STRIDED_ROW_KNOBS
        _strided_row[(rows,)](
            x, w, y, *x.stride(), w.stride(0), *y.stride(), block, num_warps=warps, num_stages=stages,
        )
    elif (
        x.shape == y.shape == (1, 1536)
        and w.shape == (1536,)
        and x.dtype == w.dtype == y.dtype == torch.bfloat16
    ):
        cols, warps, stages = _SINGLE_ROW_KNOBS[tuple(x.shape)]
        _standard_split_row[(2,)](
            x, w, y, rows, COLS=cols, num_warps=warps, num_stages=stages,
            num_ctas=1, launch_pdl=False,
        )
    elif (
        x.shape == y.shape and x.shape in _FULL_ROW_KNOBS
        and w.shape == (1536,)
        and x.dtype == w.dtype == y.dtype == torch.bfloat16
    ):
        cols, warps, stages = _FULL_ROW_KNOBS[tuple(x.shape)]
        _standard_full_row[(rows,)](
            x, w, y, rows, ROWS=1, COLS=cols, num_warps=warps, num_stages=stages,
            num_ctas=1, launch_pdl=False,
        )
    elif rows <= 1024:
        default_plan = _SPLIT_PLAN if rows <= 128 else _FULL_ROW_PLAN
        _launch_aligned(x, w, y, rows, _ROW_PLANS.get(rows, default_plan))
    else:
        block, warps, stages = _PAIRED_ROW_KNOBS
        _exact_rows[(triton.cdiv(rows, 2),)](
            x, w, y, rows, block, num_warps=warps, num_stages=stages,
            num_ctas=1, launch_pdl=False,
        )
