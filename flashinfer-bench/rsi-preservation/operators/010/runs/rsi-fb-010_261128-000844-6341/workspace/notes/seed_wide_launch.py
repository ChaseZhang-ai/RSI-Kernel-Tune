"""Reproduce the official seed's wide launch and compare its small-row controls."""

import ctypes
import hashlib
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from unittest.mock import patch

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas_version
from triton.compiler import make_backend
from triton.experimental.gluon._runtime import GluonASTSource
from triton.runtime.jit import create_function_from_signature

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel
from eval import leaderboard as card

SEED_SHA256 = "a891e687e61ed84a46b7bb0f5f6d96278ad5dad800c8dc78143d487b7103740b"
WIDE_UUID = "33a78bbf-0071-43b4-874b-60aee52b5f08"
CONTROL_UUIDS = (
    "342e6dfa-076a-499f-8921-054f503100b7",
    "70741a6a-fb7f-4a85-95e3-f53a23877d6a",
    "8c2d42fd-2a7f-46f9-b1f5-9bcb9197486d",
    "b0931dc6-2aed-46aa-9199-afbfbc630edf",
    "0fa99f0b-1334-417d-b5a9-087806b5b511",
)
B200_SMS = 148
B200_TARGET = GPUTarget("cuda", 100, 32)


def fact(message):
    print(f"FACT {message}", flush=True)


def tensor_metadata(tensors):
    return [(tuple(t.shape), str(t.dtype), t.stride(), t.data_ptr() % 256)
            for t in tensors]


def configure_launch(m, workers):
    tm, tn, tk, stages, swap, acc_stages, warps = kernel._persistent_config(m)
    return (tm, tn, tk, stages, workers, swap, acc_stages), {"num_warps": warps}


def cross_compile(args, options):
    jit = kernel._matmul
    backend = make_backend(B200_TARGET)
    bind = create_function_from_signature(jit.signature, jit.params, backend)
    bound, specialization, kwargs = bind(*args, **options)
    opts, signature, constants, attrs = jit._pack_args(backend, kwargs, bound, specialization, None)
    src = GluonASTSource(jit, signature, constants, attrs)
    compiled = triton.compile(src, target=B200_TARGET, options=vars(opts))
    md = compiled.metadata
    assert md.shared <= 227 * 1024 and md.tmem_size <= 512 and md.num_warps * 32 <= 1024
    cubin = next(path for name, path in compiled.metadata_group.items() if name.endswith(".cubin"))
    registers = "unavailable"
    if cuobjdump := shutil.which("cuobjdump"):
        usage = subprocess.check_output([cuobjdump, "--dump-resource-usage", cubin], text=True)
        if match := re.search(r"\bREG:(\d+)", usage):
            registers = int(match[1])
            assert registers <= 255 and registers * md.num_warps * 32 <= 65536
    ptx = compiled.asm["ptx"].splitlines()
    mma = next(line.strip() for line in ptx if "tcgen05.mma" in line)
    alloc = next(line.strip() for line in ptx if "tcgen05.alloc" in line)
    fact(f"B200 shared_bytes={md.shared} tmem_columns={md.tmem_size} "
         f"warps={md.num_warps} registers={registers} allocation={alloc} mma={mma}")


def compile_seed(m, definition):
    axes = card.resolved_axes(definition, {"M": m})
    specs = definition["inputs"] | definition["outputs"]
    shapes = card.tensor_shapes(specs, axes)
    buffers = [torch.empty(shapes[name], dtype=card.torch_dtype(spec["dtype"]), device="meta")
               for name, spec in specs.items()]
    tm, tn, *_ = kernel._persistent_config(m)
    workers = min(triton.cdiv(m, tm) * (axes["N"] // tn), B200_SMS)
    config, options = configure_launch(m, workers)
    tm, tn, tk, *_ = config
    a, b, c = buffers
    descriptors = kernel._desc(a, tm, tk), kernel._desc(b, tn, tk), kernel._desc(c, tm, tn)
    cross_compile((*descriptors, *config), options)


def check_launch(view, device):
    name = view["_wl_name"]
    uuid = view["workload"]["uuid"]
    stage = "input allocation"
    try:
        random.seed(card.SOL_SEED)
        torch.manual_seed(card.SOL_SEED)
        torch.cuda.manual_seed_all(card.SOL_SEED)
        launch = kernel._matmul.run
        compile_kernel = kernel._matmul._do_compile

        def record_compile(*args, **kwargs):
            nonlocal stage
            stage = "compile"
            compiled = compile_kernel(*args, **kwargs)
            stage = "binary load / launch"
            return compiled

        def record_launch(a, b, c, tm, tn, tk, stages, workers, swap, acc_stages, *, grid, **kwargs):
            nonlocal stage
            stage = "binary load / launch"
            tiles = triton.cdiv(a.shape[0], tm) * (c.shape[1] // tn)
            fact(f"{name} dispatch=persistent grid={grid} tiles={tiles} "
                 f"peak_tiles_per_worker={triton.cdiv(tiles, workers)} operand_slots={stages} "
                 f"swap={swap} accumulator_slots={acc_stages} "
                 f"descriptor_blocks={[tuple(d.block_shape) for d in (a, b, c)]}")
            compiled = launch(a, b, c, tm, tn, tk, stages, workers, swap, acc_stages,
                              grid=grid, **kwargs)
            md = compiled.metadata
            fact(f"{name} local shared_bytes={md.shared} tmem_columns={md.tmem_size} "
                 f"warps={md.num_warps} registers={compiled.n_regs} spills={compiled.n_spills}")
            stage = "synchronize"
            return compiled

        inputs = card.gen_inputs(view, device)
        outputs = card.allocate_outputs(view, device)
        torch.cuda.synchronize(device)
        fact(f"{name} uuid={uuid} stream={torch.cuda.current_stream(device).cuda_stream} "
             f"args(shape,dtype,stride,ptr_mod_256)={tensor_metadata(inputs + outputs)}")
        stage = "entry dispatch / descriptors"
        with patch.object(kernel._matmul, "run", record_launch), patch.object(
            kernel._matmul, "_do_compile", record_compile
        ):
            kernel.run(*inputs, *outputs)
        assert stage == "synchronize", f"{name} did not select the persistent route"
        torch.cuda.synchronize(device)
        if uuid == WIDE_UUID:
            for _ in range(1, card.SOL_ROUNDS):
                stage = "subsequent synchronized correctness-call launch"
                inputs = card.gen_inputs(view, device)
                card.call_impl(view, kernel.run, inputs, True, device, no_grad=False)
        stage = "shifted-buffer setup"
        shifted = card._Shifted(inputs + outputs, 2, card.SOL_SEED)
        shifted.next()
        args = shifted.next()
        fact(f"{name} shifted args(shape,dtype,stride,ptr_mod_256)={tensor_metadata(args)}")
        stage = "shifted-buffer launch"
        kernel.run(*args)
        stage = "shifted-buffer synchronize"
        torch.cuda.synchronize(device)
        if uuid == WIDE_UUID:
            stage = "card timing"
            timer, _ = card.choose_timer(view["suite"])
            fact(f"{name} timer={timer} warmup={card.SOL_WARMUP} calls={card.SOL_ITERS}")
            card._time_once(view["suite"], timer, kernel.run, inputs, outputs, device,
                            warmup=card.SOL_WARMUP, iters=card.SOL_ITERS, seed=card.SOL_SEED)
    except Exception as exc:
        fact(f"{name} uuid={uuid} first_failure={stage}: {type(exc).__name__}: {exc}")
        return False
    return True


def main():
    source_hash = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    assert source_hash == SEED_SHA256, f"Unexpected seed source: {source_hash}"
    fact(f"official_seed=107431 score=0.396165 coverage=42/43 source_sha256={source_hash}")
    problem = card.load_problem()
    views = {v["workload"]["uuid"]: v for v in card.workload_views(problem)}
    compile_seed(views[WIDE_UUID]["workload"]["axes"]["M"], problem["definition"])
    if sys.argv[1:] == ["--compile-only"]:
        return

    os.environ.setdefault("FK_TARGET_SMS", str(B200_SMS))
    card._apply_b200_memory_cap()
    device = torch.device("cuda", torch.cuda.current_device())
    driver_version = ctypes.c_int()
    if ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(driver_version)) != 0:
        driver_version.value = -1
    capability = torch.cuda.get_device_capability(device)
    properties = torch.cuda.get_device_properties(device)
    fact(f"device={properties.name} cc={capability} actual_sms={properties.multi_processor_count} "
         f"grid_cap={os.environ['FK_TARGET_SMS']} driver_cuda={driver_version.value} "
         f"torch_cuda={torch.version.cuda} triton={triton.__version__} "
         f"ptxas={get_ptxas_version(capability[0] * 10 + capability[1]).splitlines()[-2].strip()}")
    # Stop at the first fault so a poisoned context cannot obscure the original error.
    passed = all(check_launch(views[uuid], device) for uuid in (WIDE_UUID, *CONTROL_UUIDS))
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
