"""Launch the checked-in destination-passing entry on every card shape."""

from hashlib import sha256
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SEED_SHA256 = "7670abf8fd6c7ef726b8d2782c0b11c4e13f4862d1ca576a7f0396a65dcb5f51"
ROWS = (1, 32, 80, 901, 16, 15, 14, 4, 14104, 11948, 63, 58, 57, 56, 55, 54, 53)


def main():
    digest = sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    print(f"seed_sha256={digest}", flush=True)
    if digest != SEED_SHA256:
        print("PROBE FAIL max_diff=n/a", flush=True)
        return

    sys.path.insert(0, str(ROOT))
    import torch
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile
    from kernel import run

    device = torch.device("cuda")
    tensor_options = {"device": device, "dtype": torch.float16}
    print(f"device={torch.cuda.get_device_name(device)}", flush=True)

    def check(name, m, a, b, c):
        print(f"launch workload={name} M={m}", flush=True)
        run(a, b, c)
        torch.cuda.synchronize(device)

        # Capture exactly one warmed invocation, with no allocation in the window.
        with profile(activities=[ProfilerActivity.CUDA]) as trace:
            run(a, b, c)
            torch.cuda.synchronize(device)
        kernels = [
            event.name
            for event in trace.events()
            if event.device_type == DeviceType.CUDA
            and not event.name.startswith(("Memcpy", "Memset"))
        ]
        print(
            f"smoke workload={name} M={m} synchronized=yes "
            f"captured_calls=1 device_kernels={len(kernels)} names={kernels}",
            flush=True,
        )

    for i, m in enumerate(ROWS):
        check(
            f"wl{i}", m,
            torch.randn((m, 7168), **tensor_options),
            torch.randn((256, 7168), **tensor_options),
            torch.empty((m, 256), **tensor_options),
        )

    m = ROWS[7]
    a = torch.randn((m, 2 * 7168 + 1), **tensor_options)[:, 1::2]
    b = torch.randn((256, 2 * 7168 + 1), **tensor_options)[:, 1::2]
    c = torch.empty((m, 2 * 256 + 1), **tensor_options)[:, 1::2]
    check("wl7_strided_unaligned", m, a, b, c)
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
