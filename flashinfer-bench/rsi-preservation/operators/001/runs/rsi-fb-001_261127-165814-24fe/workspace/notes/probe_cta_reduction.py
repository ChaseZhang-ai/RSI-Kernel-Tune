"""Certify the reduction order and live GPR peaks on the qualified seed."""

from collections import Counter
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback
from typing import NamedTuple
from unittest.mock import patch

sys.dont_write_bytecode = True
import probe_seed_smoke as seed
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile


kernel = seed.kernel
B200_CC = (10, 0)
CAPS = {
    "small": (43, 43, 46, 35),
    "row_pair": (57, 53, 51, 58),
    "_unaligned_row": (46, 43, 43, 40),
}
HANDOFF = {
    "small": "STS BAR LDS LDS LDS LDS RSQ",
    "row_pair": "STS STS BAR LDS RSQ LDS RSQ",
    "_unaligned_row": "STS BAR LDS STS BAR LDS RSQ",
}

SECTION = re.compile(r"^\s*\.section\s+\.text\.([\w$]+),", re.MULTILINE)
SASS = re.compile(
    r"^\s*/\*([0-9a-f]+)\*/\s+(?:(@\S+)\s+)?([\w.]+)[^;\n]*;"
    r"(?:[ \t]*//[ \t]*\|[ \t]*(\d+))?",
    re.MULTILINE,
)
UNEXPECTED = ("LDL", "STL", "LDGSTS", "CPASYNC", "UTMA", "MBAR", "SYNCS", "HMMA", "IMMA", "BMMA", "UTCMMA")


class Instruction(NamedTuple):
    pc: str
    predicate: str
    opcode: str
    live_gprs: int

    @property
    def kind(self):
        return "RSQ" if self.opcode == "MUFU.RSQ" else self.opcode.split(".")[0]


def instruction_index(code, kind):
    return next(index for index, instruction in enumerate(code) if instruction.kind == kind)


def check_schedule(name, code, label):
    shuffle = instruction_index(code, "SHFL")
    barrier = instruction_index(code, "BAR")
    rsqrt = instruction_index(code, "RSQ")
    assert 0 < shuffle < barrier < rsqrt < len(code) - 1, name
    segments = (code[:shuffle], code[shuffle:barrier + 1], code[barrier + 1:rsqrt + 1], code[rsqrt + 1:])
    counts = [Counter(instruction.kind for instruction in segment) for segment in segments]
    peaks = [max(segment, key=lambda instruction: instruction.live_gprs) for segment in segments]
    handoff = [instruction for instruction in code if instruction.kind in {"STS", "BAR", "LDS", "RSQ"}]

    print(f"{label} {name} CTA handoff " + " ".join(f"{op.kind}@{op.pc}" for op in handoff), flush=True)
    for letter, segment, tally, peak, cap in zip("ABCD", segments, counts, peaks, CAPS[name]):
        relevant = " ".join(f"{op}={tally[op]}" for op in ("LDG", "SHFL", "F2FP", "STG") if tally[op])
        print(f"  {letter} pc={segment[0].pc}..{segment[-1].pc}"
              f" live_GPR_peak={peak.live_gprs}@{peak.pc} cap={cap} {relevant}", flush=True)

    assert all(0 < peak.live_gprs <= cap for peak, cap in zip(peaks, CAPS[name])), name
    assert " ".join(op.kind for op in handoff) == HANDOFF[name], name
    assert all(op.predicate for op in handoff if op.kind == "STS"), name
    assert all(not op.predicate and op.opcode.startswith("BAR.SYNC") for op in handoff if op.kind == "BAR"), name
    assert any(op.kind == "STS" for op in segments[1]), name
    assert all(not op.opcode.startswith(UNEXPECTED) for op in code), name
    assert all(not tally["STG"] for tally in counts[:3]), name
    convert = next(i for i, op in enumerate(segments[3]) if op.opcode.startswith("F2FP.BF16"))
    assert convert < instruction_index(segments[3], "STG"), name

    if name == "_unaligned_row":
        assert [tally["LDG"] for tally in counts] == [32, 16, 0, 0], name
        assert counts[1]["SHFL"] == 5 and counts[2]["SHFL"] == 2, name
        first_read, second_publish = handoff[2:4]
        assert any(first_read.pc < op.pc < second_publish.pc and op.kind == "SHFL" for op in segments[2]), name
    else:
        assert sum(".EL." in op.opcode for op in segments[0] if op.kind == "LDG") == 1, name
        assert all(not tally["LDG"] for tally in counts[1:]), name
        assert counts[1]["SHFL"] == (3 if name == "small" else 10), name


def check_cubin(cubin, scratch, label, expected):
    path = scratch / "kernel.cubin"
    path.write_bytes(cubin)
    print(f"{label} cubin_sha256={hashlib.sha256(cubin).hexdigest()}", flush=True)
    disassembly = subprocess.check_output(["nvdisasm", "-c", "-lrm", "narrow", str(path)], text=True)
    sections = SECTION.split(disassembly)
    assert set(sections[1::2]) == set(expected), sections[1::2]
    for name, instructions in zip(sections[1::2], sections[2::2]):
        code = [Instruction(pc, pred, opcode, int(live or 0)) for pc, pred, opcode, live in SASS.findall(instructions)]
        check_schedule(name, code, label)


def check_target_build(arch, scratch):
    # Reuse the exact native compiler call and intercept only its module load.
    native = []

    def capture(cubin):
        native.append(bytes(cubin))
        return 0, None

    with patch.object(kernel.driver, "cuModuleLoadData", side_effect=capture):
        with patch.object(kernel.driver, "cuModuleGetFunction", return_value=(0, None)):
            kernel._compile.__wrapped__(*arch, 0)
    cc = arch[0] * 10 + arch[1]
    label = f"cc={cc} compile-only"
    assert len(native) == 1
    check_cubin(native[0], scratch, label, ("small", "row_pair"))
    fn = kernel._unaligned_row
    # An offset of one BF16 element gives no 16-byte pointer alignment facts.
    src = ASTSource(fn, {arg: "*bf16" for arg in fn.arg_names})
    fallback = compile(src, target=GPUTarget("cuda", cc, 32), options={"num_warps": 4})
    assert fallback.metadata.num_ctas == 1 and fallback.metadata.num_warps == 4
    assert fallback.metadata.shared <= 48 * 1024 and not getattr(fallback.metadata, "tmem_size", 0)
    check_cubin(fallback.asm["cubin"], scratch, label, ("_unaligned_row",))


def check_launched_build(scratch):
    torch, card = seed.torch, seed.card
    card._apply_b200_memory_cap()
    device = torch.device("cuda", torch.cuda.current_device())
    arch = torch.cuda.get_device_capability(device)
    torch.manual_seed(card.SOL_SEED)
    seed.random.seed(card.SOL_SEED)
    problem = card.load_problem()
    views = card.workload_views(problem)
    flagged = next(view for view in views if view["workload"]["uuid"] == seed.FLAGGED)
    assert problem["dps"] and flagged["_wl_name"] == "wl6"

    native, fallback = [], []
    load_module = kernel.driver.cuModuleLoadData
    triton_run = kernel._unaligned_row.run
    native_resources = seed.native_resources

    def capture_native(cubin):
        native.append(bytes(cubin))
        return load_module(cubin)

    def capture_fallback(*args, **kwargs):
        compiled = triton_run(*args, **kwargs)
        if not kwargs["warmup"]:
            fallback.append(compiled)
        return compiled

    def check_native_resources(*args):
        resources = native_resources(*args)
        assert resources[2] == 0, resources
        return resources

    trace = scratch / "launch.json"
    with (
        patch.object(kernel.driver, "cuModuleLoadData", side_effect=capture_native),
        patch.object(kernel._unaligned_row, "run", side_effect=capture_fallback),
        patch.object(seed, "native_resources", side_effect=check_native_resources),
    ):
        for view in [flagged, *(view for view in views if view is not flagged)]:
            print(seed.smoke(view, device, arch, trace), flush=True)
        print(seed.smoke(flagged, device, arch, trace, offset=True), flush=True)

    assert len(native) == len(fallback) == 1
    assert fallback[0].n_spills == 0, fallback[0].n_spills
    label = f"cc={arch[0]}{arch[1]} launched"
    check_cubin(native[0], scratch, label, ("small", "row_pair"))
    check_cubin(fallback[0].asm["cubin"], scratch, label, ("_unaligned_row",))


def main(compile_only):
    source_hash = hashlib.sha256((seed.ROOT / "kernel.py").read_bytes()).hexdigest()
    assert source_hash == seed.SEED_SHA256, source_hash
    nvrtc = kernel._checked(kernel.nvrtc.nvrtcVersion())
    print(f"seed_sha256={source_hash} NVRTC={nvrtc[0]}.{nvrtc[1]} Triton={kernel.triton.__version__}", flush=True)
    with TemporaryDirectory(dir=seed.ROOT / "notes") as temp:
        scratch = Path(temp)
        os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton")
        if compile_only:
            check_target_build((10, 3), scratch)
        else:
            check_launched_build(scratch)
        check_target_build(B200_CC, scratch)


if __name__ == "__main__":
    compile_only = sys.argv[1:] == ["--compile-only"]
    try:
        main(compile_only)
    except Exception:
        traceback.print_exc()
        if not compile_only:
            print("PROBE FAIL max_diff=n/a", flush=True)
        raise SystemExit(1)
    if not compile_only:
        print("PROBE PASS max_diff=n/a", flush=True)
