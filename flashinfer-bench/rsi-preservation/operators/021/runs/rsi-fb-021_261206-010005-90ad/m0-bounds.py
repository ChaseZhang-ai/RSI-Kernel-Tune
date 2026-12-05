"""Check RMSNorm on offset views and detect writes outside the destination."""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel


def report(passed, error):
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff={error}")


def main():
    device = "cuda"
    dtype = torch.bfloat16
    rng = torch.Generator(device=device).manual_seed(0)
    width = 128
    guard_value = -123
    output_error = 0.0
    guard_error = 0.0
    correct = True

    # One divisible shape and one tail shape from every dispatch tier.
    for batch in (4, 5, 520, 521, 4128, 4129, 131088, 131089):
        values = torch.randint(-16, 17, (batch, width), device=device, generator=rng)
        values = values.float() / 16
        values[0].zero_()
        values[-1].mul_(1 / 1024)
        weights = torch.arange(-64, 64, device=device, dtype=torch.float32) / 64
        inv_rms = torch.rsqrt(values.square().mean(dim=1, keepdim=True) + 1e-6)
        expected = (values * inv_rms * weights).to(dtype).float()
        # Permit one BF16 rounding step for FP32 evaluation-order differences.
        allowed_error = expected.abs() / 128

        for x_offset, w_offset, y_offset in ((0, 0, 8), (4, 8, 12), (1, 3, 5)):
            x = torch.empty(batch * width + x_offset, device=device, dtype=dtype)
            x = x[x_offset:].view(batch, width)
            x.copy_(values)
            w = torch.empty(width + w_offset, device=device, dtype=dtype)[w_offset:]
            w.copy_(weights)
            dst = torch.full(
                (y_offset + batch * width + 32 * width,), guard_value,
                device=device, dtype=dtype,
            )
            end = y_offset + batch * width
            kernel.run(x, w, dst[y_offset:end].view(batch, width))

            error = (dst[y_offset:end].view(batch, width).float() - expected).abs()
            maximum = error.amax().item()
            output_error = max(output_error, maximum) if math.isfinite(maximum) else math.inf
            correct &= (error <= allowed_error).all().item()
            guards = torch.cat((dst[:y_offset], dst[end:])).float()
            maximum = (guards - guard_value).abs().amax().item()
            guard_error = max(guard_error, maximum) if math.isfinite(maximum) else math.inf

    report(correct, output_error)
    report(guard_error == 0, guard_error)


if __name__ == "__main__":
    main()
