"""Replay the student split ABI probe in the Triton 3.5 CPU interpreter."""

import argparse
from functools import wraps
import importlib.util
from pathlib import Path
import runpy
import sys

import numpy as np
import torch
import triton.language as tl
from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

original_dot = InterpreterBuilder.create_dot

def decode(handle):
    if handle.dtype == tl.bfloat16:
        bf16_bits = (handle.data.astype(np.uint32) << 16).view(np.float32)
        return TensorHandle(bf16_bits, tl.float32)
    return handle

def cpu_dot(builder, left, right, *args):
    return original_dot(builder, decode(left), decode(right), *args)

def cpu_device(factory):
    @wraps(factory)
    def use_cpu(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return factory(*args, **kwargs)
    return use_cpu

original_cast = InterpreterBuilder.cast_impl

def rounded_cast(builder, source, destination):
    if source.dtype.scalar == tl.float32 and destination.scalar == tl.bfloat16:
        values = torch.from_numpy(np.array(source.data, copy=True))
        rounded = values.to(torch.bfloat16).view(torch.uint16).numpy()
        return TensorHandle(rounded, tl.bfloat16)
    return original_cast(builder, source, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--leave-store-truncation", action="store_true")
    args = parser.parse_args()

    InterpreterBuilder.create_dot = cpu_dot
    if not args.leave_store_truncation:
        InterpreterBuilder.cast_impl = rounded_cast
    for name in ("empty", "ones", "tensor", "zeros"):
        setattr(torch, name, cpu_device(getattr(torch, name)))

    spec = importlib.util.spec_from_file_location("kernel", args.kernel)
    module = importlib.util.module_from_spec(spec)
    sys.modules["kernel"] = module
    spec.loader.exec_module(module)
    runpy.run_path(str(args.probe), run_name="__main__")


if __name__ == "__main__":
    main()
