"""DeepSeek grouped FP8 MoE, with destination passing and FP32 accumulation.

The indirect GEMM and block-scale promotion follow the RSI-Kernel-Tune
ako4x fused_routing_v2 reference. The three-term FP8 SwiGLU expansion and
expert tile scheduling draw on QianQu/CompoundingKernel-Explorer, FlashInfer 020.
"""

import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


# Projection row tile, projection pipeline stages, warps, SwiGLU row tile.
_SHAPE_KNOBS = {
    "sparse": (16, 1, 4, 4),
    "direct": (32, 3, 4, 4),
    "persistent": (32, 3, 4, 8),
}


@triton.jit
def _clear(Counts, Acc, SIZE, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(Counts + tl.arange(0, 32), 0)
    offset = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(Acc + offset, 0, offset < SIZE)


@triton.jit
def _take_k(scores, K: tl.constexpr):
    values = tl.topk(scores, K)
    threshold = tl.min(values, 0)
    higher = scores > threshold
    tied = scores == threshold
    slots = K - tl.sum(higher.to(tl.int32), 0)
    return higher | (tied & (tl.cumsum(tied.to(tl.int32), 0) <= slots))


@triton.jit
def _route(Logits, Bias, Counts, Tokens, Mixture, T, LocalStart, RoutingScale):
    token = tl.program_id(0)
    experts = tl.arange(0, 256)
    logits = tl.load(Logits + token * 256 + experts)
    scores = tl.div_rn(1.0, 1.0 + libdevice.exp(-logits))
    biased = scores + tl.load(Bias + experts).to(tl.float32)
    top2 = tl.topk(tl.reshape(biased, (8, 32)), 2)
    groups = _take_k(tl.sum(top2, 1), 4)
    kept = tl.reshape(tl.broadcast_to(groups[:, None], (8, 32)), (256,))
    selected = _take_k(tl.where(kept, biased, float("-inf")), 8)
    normalizer = tl.sum(tl.where(selected, scores, 0.0), 0) + 1.0e-20
    local_experts = experts - LocalStart
    valid = selected & (local_experts >= 0) & (local_experts < 32)
    slot = tl.atomic_add(Counts + local_experts, 1, valid, sem="relaxed")
    index = local_experts * T + slot
    tl.store(Tokens + index, token, valid)
    tl.store(Mixture + index, (scores / normalizer) * RoutingScale, valid)


@triton.jit
def _plan(Counts, Plan, Tiles, M: tl.constexpr, PER_EXPERT: tl.constexpr):
    expert = tl.program_id(0)
    e = tl.arange(0, 32)
    counts = tl.load(Counts + e)
    blocks = tl.cdiv(counts, M)
    tiles = tl.sum(blocks, 0)
    if expert == 0:
        tl.store(Plan + 64, tiles)
        tl.store(Plan + 65, tl.sum(counts, 0))
    row_start = tl.sum(tl.where(e < expert, counts, 0), 0)
    tile_start = tl.sum(tl.where(e < expert, blocks, 0), 0)
    block_count = tl.sum(tl.where(e == expert, blocks, 0), 0)
    tl.store(Plan + expert, row_start)
    tl.store(Plan + 32 + expert, tile_start)
    lane = tl.arange(0, PER_EXPERT)
    tl.store(Tiles + tile_start + lane, expert, lane < block_count)


# D0.2 grouped GEMM schedule, checked with notes/m0_gemm_schedule.py.
# Both orientations resolve the expert and routed rows before operand loads.
# The FP32 running sum stays live through the loop. Only the current block's
# partial reaches scale promotion, then the partial and its scales expire.
#
# Sparse tiles stage the current FP8 operands with no future block in flight.
# Gate/up commits one tensor-memory MMA chain per block. Down commits three,
# waiting for the preceding term of the same block at each of the two
# intermediate readbacks. The transfer fragment dies after reseeding tensor
# memory, and completion of that store precedes the next term's MMA. The
# final chain and readback finish before FP32 promotion and the next block.
#
# Standard tiles prefetch two blocks into two shared slots. Each block
# commits weight, weight scale, activation term(s), then row scale, for four
# copy groups in gate/up and six in down. The consumer waits at depth four
# or six, keeping one younger block outstanding. Current packed operands die
# after unpacking to FP16 warp-MMA fragments. Once the slot's final shared
# reads finish, it is refilled with block i+2 during MMA and promotion. The
# copy queue drains to zero before output. Persistent SwiGLU uses these
# same standard projections.
#
# Live GPRs/thread and uniform words/warp from compiled instruction liveness.
# Issue and promotion omit only the running sum (16 sparse, 32 standard).
#                    entry    issue/wait  promote/refill  drain/write
# Sparse gate/up     89/32    110/30      107/22           63/32
# Sparse down        81/48     99/57      110/48           63/32
# Standard gate/up   82/10     95/13      131/12           50/3
# Standard down     115/21    118/19      220/18           64/8
#
# The drain leaves the final sum, output addresses and masks, and down's
# route weights for the epilogue. In the order above, allocated registers
# per thread are 128/128/168/255, shared bytes are 18440/22536/41224/57608,
# and tensor-memory columns are 32/64/0/0. The B200 resource limits allow
# 4/4/3/2 resident projection CTAs, respectively.
#
# Locked GB300 probe tensor activity (%) for gate/up and down, respectively:
# wl0 1.55 and 4.59-4.68, wl4 65.11-65.45 and 75.99-76.20,
# wl8 68.38-68.43 and 75.86-75.88. All sampled projections had zero local
# load/store sectors. On wl0, long-scoreboard ratios were 9.96-10.03 and
# 7.97-8.35. The probe launched all seven stages on each of these workloads.
@triton.jit
def _gemm(A, AS, B, BS, Counts, Plan, Tiles, Tokens, Mixture, Out,
          T, CAP, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          DOWN: tl.constexpr, STAGES: tl.constexpr, SWAP: tl.constexpr):
    flat = tl.program_id(0)
    tile = flat // (N // 128)
    if tile >= tl.load(Plan + 64):
        return
    col_tile = flat % (N // 128)
    expert = tl.load(Tiles + tile)
    tile_start = tl.load(Plan + 32 + expert)
    count = tl.load(Counts + expert)
    row_start = tl.load(Plan + expert)
    local_row = (tile - tile_start) * M + tl.arange(0, M)
    valid = local_row < count
    row = row_start + local_row
    route_slot = expert * T + local_row
    token = tl.load(Tokens + route_slot, valid, 0)
    col = col_tile * 128 + tl.arange(0, 128)
    k = tl.arange(0, 128)
    weight = B + (expert * N + col[:, None]) * K + k[None, :]
    weight_scale = BS + (expert * (N // 128) + col_tile) * (K // 128)
    acc = tl.zeros((M, 128), tl.float32)

    for block in tl.range(K // 128, num_stages=STAGES):
        w = tl.load(weight + block * 128)
        ws = tl.load(weight_scale + block)
        if DOWN:
            a = A + row[:, None] * (3 * K) + block * 384 + k[None, :]
            a0 = tl.load(a, valid[:, None], 0.0)
            a1 = tl.load(a + 128, valid[:, None], 0.0)
            a2 = tl.load(a + 256, valid[:, None], 0.0)
            if SWAP:
                product = tl.dot(w, tl.trans(a0))
                product = tl.dot(w, tl.trans(a1), product)
                partial = tl.trans(tl.dot(w, tl.trans(a2), product))
            else:
                partial = tl.dot(a0, tl.trans(w))
                partial = tl.dot(a1, tl.trans(w), partial)
                partial = tl.dot(a2, tl.trans(w), partial)
            a_scale = tl.load(AS + block * CAP + row, valid, 0.0)
        else:
            a0 = tl.load(A + token[:, None] * K + block * 128 + k[None, :],
                         valid[:, None], 0.0)
            if SWAP:
                partial = tl.trans(tl.dot(w, tl.trans(a0)))
            else:
                partial = tl.dot(a0, tl.trans(w))
            a_scale = tl.load(AS + block * T + token, valid, 0.0)
        acc += partial * (a_scale[:, None] * ws)

    if DOWN:
        mixture = tl.load(Mixture + route_slot, valid, 0.0)
        tl.atomic_add(Out + token[:, None] * N + col[None, :],
                      acc * mixture[:, None], valid[:, None], sem="relaxed")
    else:
        tl.store(Out + row[:, None] * N + col[None, :], acc, valid[:, None])


@triton.jit
def _quantize_e4m3(value):
    # In biased FP32 exponent units, 121 is 2**-6, the first normal
    # E4M3 bin. Clamping the exponent there gives the subnormal step 2**-9.
    bits = value.to(tl.uint32, bitcast=True)
    magnitude = tl.minimum(tl.abs(value), 448.0)
    exponent = tl.maximum(magnitude.to(tl.uint32, bitcast=True) >> 23, 121)
    inverse_step = ((257 - exponent) << 23).to(tl.float32, bitcast=True)
    rounded = tl.inline_asm_elementwise(
        "cvt.rni.s32.f32 $0, $1;", constraints="=r,f",
        args=[magnitude * inverse_step], dtype=tl.int32, is_pure=True, pack=1)
    encoding = (exponent - 121) * 8 + rounded
    sign = (bits >> 24) & 128
    packed = (encoding | sign).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
    step = ((exponent - 3) << 23).to(tl.float32, bitcast=True)
    unpacked = tl.where(sign != 0, -rounded.to(tl.float32), rounded.to(tl.float32)) * step
    return packed, unpacked


@triton.jit
def _swiglu_tile(GateUp, Activation, Scale, CAP, count, first, block,
                 ROWS: tl.constexpr):
    row = first + tl.arange(0, ROWS)
    lane = tl.arange(0, 128)
    col = block * 128 + lane
    x1 = tl.load(GateUp + row[:, None] * 4096 + col[None, :],
                 row[:, None] < count, 0.0)
    x2 = tl.load(GateUp + row[:, None] * 4096 + col[None, :] + 2048,
                 row[:, None] < count, 0.0)
    # Evaluate the logistic with an exponent in [0, 1] even for large
    # negative projections.
    exp_neg_abs = tl.exp(-tl.abs(x2))
    sigmoid = tl.div_rn(tl.where(x2 >= 0, 1.0, exp_neg_abs), 1.0 + exp_neg_abs)
    value = x1 * (x2 * sigmoid)
    scale = tl.maximum(tl.max(tl.abs(value), 1) * (1.0 / 448.0), 1.0e-30)
    scaled = value * tl.div_rn(1.0, scale[:, None])
    # Construct the residuals from the rounded values directly. This also
    # avoids a packed FP8-to-FP16 conversion in the residual chain.
    first_fp8, first_value = _quantize_e4m3(scaled)
    rest = scaled - first_value
    second_fp8, second_value = _quantize_e4m3(rest)
    third_fp8, _ = _quantize_e4m3(rest - second_value)
    destination = Activation + row[:, None] * 6144 + block * 384 + lane[None, :]
    tl.store(destination, first_fp8, row[:, None] < count)
    tl.store(destination + 128, second_fp8, row[:, None] < count)
    tl.store(destination + 256, third_fp8, row[:, None] < count)
    tl.store(Scale + block * CAP + row, scale, row < count)


@triton.jit
def _swiglu(GateUp, Activation, Scale, Plan, CAP, ROWS: tl.constexpr,
            PERSISTENT: tl.constexpr):
    count = tl.load(Plan + 65)
    if PERSISTENT:
        jobs = tl.cdiv(count, ROWS) * 16
        for task in range(tl.program_id(0), jobs, tl.num_programs(0)):
            _swiglu_tile(GateUp, Activation, Scale, CAP, count,
                         task // 16 * ROWS, task % 16, ROWS)
    else:
        first = tl.program_id(0) * ROWS
        if first < count:
            _swiglu_tile(GateUp, Activation, Scale, CAP, count,
                         first, tl.program_id(1), ROWS)


@triton.jit
def _finish(Acc, Output, SIZE, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(Acc + idx, idx < SIZE, 0.0)
    tl.store(Output + idx, value, idx < SIZE)


def run(routing_logits, routing_bias, hidden_states, hidden_states_scale,
        gemm1_weights, gemm1_weights_scale, gemm2_weights, gemm2_weights_scale,
        local_expert_offset, routed_scaling_factor, output):
    t = routing_logits.shape[0]
    if t == 0:
        return
    device = hidden_states.device
    capacity = 8 * t
    # Long sequences use persistent SwiGLU over the actual routed rows.
    # Short sequences keep the sparse expert tiles in a direct grid.
    sparse = t <= 80
    long_sequence = t >= 2048
    regime = "sparse" if sparse else "persistent" if long_sequence else "direct"
    block_m, stages, warps, gate_rows = _SHAPE_KNOBS[regime]
    if long_sequence:
        device_sms = torch.cuda.get_device_properties(device).multi_processor_count
        target_sms = int(os.environ.get("FK_TARGET_SMS") or device_sms)
        effective_sms = max(1, min(device_sms, target_sms))
        gate_grid = (8 * effective_sms,)
    else:
        gate_grid = (triton.cdiv(capacity, gate_rows), 16)
    tile_capacity = triton.cdiv(capacity, block_m) + 32
    counts = torch.empty((32,), device=device, dtype=torch.int32)
    plan = torch.empty((66,), device=device, dtype=torch.int32)
    tiles = torch.empty((tile_capacity,), device=device, dtype=torch.int32)
    tokens = torch.empty((32, t), device=device, dtype=torch.int32)
    mixture = torch.empty((32, t), device=device, dtype=torch.float32)
    gate_up = torch.empty((capacity, 4096), device=device, dtype=torch.float32)
    activation = torch.empty((capacity, 6144), device=device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((16, capacity), device=device, dtype=torch.float32)
    acc = torch.empty((t, 7168), device=device, dtype=torch.float32)

    flat_size = t * 7168
    output_grid = (triton.cdiv(flat_size, 2048),)
    _clear[output_grid](counts, acc, flat_size, 2048, num_warps=warps)
    _route[(t,)](routing_logits, routing_bias, counts, tokens, mixture, t,
                 int(local_expert_offset), float(routed_scaling_factor), num_warps=warps)
    _plan[(32,)](counts, plan, tiles, block_m,
                 triton.next_power_of_2(triton.cdiv(t, block_m)), num_warps=1)
    _gemm[(tile_capacity * 32,)](
        hidden_states, hidden_states_scale, gemm1_weights, gemm1_weights_scale,
        counts, plan, tiles, tokens, mixture, gate_up, t, capacity,
        block_m, 4096, 7168, False, stages, sparse, num_warps=warps)
    _swiglu[gate_grid](
        gate_up, activation, scale, plan, capacity, gate_rows,
        long_sequence, num_warps=warps)
    _gemm[(tile_capacity * 56,)](
        activation, scale, gemm2_weights, gemm2_weights_scale,
        counts, plan, tiles, tokens, mixture, acc, t, capacity,
        block_m, 7168, 2048, True, stages, sparse, num_warps=warps)
    _finish[output_grid](acc, output, flat_size, 2048, num_warps=warps)
