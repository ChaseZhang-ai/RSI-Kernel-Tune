"""Destination-passing entry and scratch ABI for grouped FP8 MoE."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl


_LOCAL_EXPERTS = tl.constexpr(32)
_ROUTES_PER_TOKEN = 8
_SCALE_BLOCK = 128
_ACTIVATION_COMPONENTS = 3

# One INT32 bank per expert for counts, packed-row offsets and tile offsets.
# The active totals precede the expert owner of each populated tile.
_COUNTS = tl.constexpr(0)
_ROW_OFFSETS = tl.constexpr(32)
_TILE_OFFSETS = tl.constexpr(64)
_ACTIVE_ROWS = tl.constexpr(96)
_ACTIVE_TILES = tl.constexpr(97)
_TILE_OWNERS = tl.constexpr(128)

_OUTPUT_BLOCK = 2048
# The short and regular projection regimes determine tile-owner capacity.
_SHAPE_KNOBS = {
    "short": (16, 4),
    "regular": (32, 4),
}


class _Scratch(NamedTuple):
    metadata: torch.Tensor
    route_tokens: torch.Tensor
    route_weights: torch.Tensor
    first_projection: torch.Tensor
    activation: torch.Tensor
    activation_scale: torch.Tensor
    output_sum: torch.Tensor


def _allocate_scratch(tokens, hidden, intermediate, tile_rows, device):
    rows = _ROUTES_PER_TOKEN * tokens
    experts = _LOCAL_EXPERTS.value
    tile_capacity = triton.cdiv(rows, tile_rows) + experts
    return _Scratch(
        metadata=torch.empty(
            (_TILE_OWNERS.value + tile_capacity,), dtype=torch.int32, device=device
        ),
        route_tokens=torch.empty((experts, tokens), dtype=torch.int32, device=device),
        route_weights=torch.empty((experts, tokens), dtype=torch.float32, device=device),
        first_projection=torch.empty(
            (rows, 2 * intermediate), dtype=torch.float32, device=device
        ),
        # Each reduction block holds three consecutive component vectors.
        activation=torch.empty(
            (rows, _ACTIVATION_COMPONENTS * intermediate),
            dtype=torch.float8_e4m3fn,
            device=device,
        ),
        activation_scale=torch.empty(
            (intermediate // _SCALE_BLOCK, rows), dtype=torch.float32, device=device
        ),
        output_sum=torch.empty((tokens, hidden), dtype=torch.float32, device=device),
    )


@triton.jit
def _clear(metadata, output_sum, elements, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    output_offsets = tile * BLOCK + lanes
    tl.store(output_sum + output_offsets, 0.0, output_offsets < elements)

    if tile == 0:
        experts = tl.arange(0, _LOCAL_EXPERTS)
        tl.store(metadata + _COUNTS + experts, 0)


def run(routing_logits, routing_bias, hidden_states, hidden_states_scale,
        gemm1_weights, gemm1_weights_scale, gemm2_weights, gemm2_weights_scale,
        local_expert_offset, routed_scaling_factor, output):
    tokens, hidden = output.shape
    if tokens == 0:
        return

    tile_rows, warps = _SHAPE_KNOBS["short" if tokens <= 80 else "regular"]
    device = output.device
    elements = tokens * hidden
    grid = (triton.cdiv(elements, _OUTPUT_BLOCK),)
    with torch.cuda.device(device):
        scratch = _allocate_scratch(
            tokens, hidden, gemm2_weights.shape[-1], tile_rows, device
        )
        # Invocation-local buffers are published on this device's current stream.
        _clear[grid](
            scratch.metadata, scratch.output_sum, elements,
            BLOCK=_OUTPUT_BLOCK, num_warps=warps,
        )
