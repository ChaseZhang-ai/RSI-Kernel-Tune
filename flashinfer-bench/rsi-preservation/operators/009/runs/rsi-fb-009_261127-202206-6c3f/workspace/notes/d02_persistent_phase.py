"""Check the exported persistent schedule and exercise its buffer generations."""

import csv
import hashlib
import importlib.util
import io
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource
from triton.runtime.jit import mangle_type


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel


EXPORT = "170a65f1f596a815b008fe4f3ef46fe2c9fa3424918cafb19c878e3087ddeb9d"
SEED = "5114cf13bae2cb134b23b96ad7f9c86b54c218033fedf608f41d3917a71ebdbe"
# Workload, M, N tile, operand stages, output strip, segment limits, tensor floor.
SCOPES = (
    (14, 289, 128, 5, 64, (32, 48, 32, 96, 24), 20.0),
    (18, 492, 256, 4, 128, (32, 48, 32, 160, 24), 21.0),
    (23, 8828, 256, 4, 32, (32, 48, 32, 64, 24), 75.0),
)
TENSOR = "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
BARRIER = "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"
SPILLS = tuple(f"l1tex__t_sectors_pipe_lsu_mem_local_op_{op}.sum" for op in ("ld", "st"))


def load_seed():
    path = ROOT / "prior" / "submission.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SEED
    assert hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest() == EXPORT
    spec = importlib.util.spec_from_file_location("seed_control", path)
    seed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seed)
    return seed


def elf_section(data, name):
    assert data[:6] == b"\x7fELF\x02\x01"
    table, = struct.unpack_from("<Q", data, 40)
    entry_size, count, name_index = struct.unpack_from("<HHH", data, 58)
    names, = struct.unpack_from("<Q", data, table + entry_size * name_index + 24)
    for index in range(count):
        section = table + index * entry_size
        name_offset, = struct.unpack_from("<I", data, section)
        start = names + name_offset
        if data[start:data.index(0, start)].decode() == name:
            return struct.unpack_from("<QQ", data, section + 24)
    raise KeyError(name)


def instructions(cubin):
    offset, size = elf_section(cubin, ".text._persistent_tcgen")
    return cubin[offset:offset + size]


def register_peaks(cubin, directory, strips):
    # nvdisasm's liveness printer rejects the full 255-register metadata value.
    # Edit only the analysis copy, keeping every instruction byte identical.
    data = bytearray(cubin)
    for name in (".nv.info", ".nv.merc.nv.info"):
        try:
            offset, size = elf_section(cubin, name)
        except KeyError:
            if name == ".nv.info":
                raise
            continue
        for pos in range(offset, offset + size, 12):
            if data[pos:pos + 4] == b"\x04\x2f\x08\x00":
                reg_count, = struct.unpack_from("<I", data, pos + 8)
                if reg_count == 255:
                    struct.pack_into("<I", data, pos + 8, 254)
    assert instructions(data) == instructions(cubin)
    scratch = directory / "liveness.cubin"
    scratch.write_bytes(data)
    listing = subprocess.check_output(["nvdisasm", "-c", "-lrm", "count", str(scratch)], text=True)
    (directory / "liveness.sass").write_text(listing)
    rows = re.findall(r"/\*([0-9a-f]+)\*/\s*(.+?)\s*;.*?// \|\s*(\d*)\s*\|\s*\d*\s*\|\s*(\d*)\s*\|", listing)
    words = [int(gpr or 0) + int(ugpr or 0) for _, _, gpr, ugpr in rows]

    def positions(op):
        return [i for i, (_, instruction, _, _) in enumerate(rows) if op in instruction]

    wait = positions("SYNCS.PHASECHK.TRANS64.TRYWAIT")
    loads = positions("UTMALDG.2D")
    mma = positions("UTCHMMA")
    commit = positions("UTCBAR")
    read = positions("LDTM.")
    store = positions("UTMASTG.2D")
    consume = positions("DEPBAR.LE SB0, 0x0")
    release = positions("SYNCS.ARRIVE.TRANS64.A1T0")
    assert len(wait) == 8 and len(mma) == 4 and len(commit) == 2 and len(release) == 1
    assert len(read) == len(store) == strips and len(consume) == strips + 1
    assert wait[0] < loads[0] < loads[1] < wait[1] < wait[2] < mma[0] < mma[-1] < commit[0] < commit[1]
    assert wait[3] < read[0] < consume[0] < store[0]
    assert all(read[j + 1] < store[j] < consume[j + 1] < store[j + 1] for j in range(strips - 1))
    assert store[-1] < release[0] < consume[-1]
    ranges = ((0, wait[1]), (wait[1], commit[1] + 1), (wait[3], read[0]),
              (read[0], store[-1] + 1), (store[-1] + 1, consume[-1] + 1))
    peaks = [max(words[start:end]) for start, end in ranges]
    for pos, segment in zip(wait[4:], (0, 1, 1, 2)):
        peaks[segment] = max(peaks[segment], *words[pos:pos + 3])
    landmarks = "/".join(rows[pos][0] for pos in (*wait[:4], *commit, read[0], store[-1], release[0], consume[-1]))
    return tuple(peaks), landmarks


def compile_scope(module, m, bn, stages, part, capability):
    signature = {}
    for name, rows, cols, tile in (("A", m, 2048, [128, 64]), ("B", 5120, 2048, [bn, 64]),
                                    ("C", m, 5120, [128, part])):
        tensor = torch.empty((rows, cols), dtype=torch.float16, device="meta")
        layout = module.gl.NVMMASharedLayout.get_default_for(tile, module.gl.float16)
        signature[name] = mangle_type(module.GluonDescriptor.from_tensor(tensor, tile, layout))
    constants = {"GROUP": 4, "BN": bn, "STAGES": stages}
    signature.update(dict.fromkeys(constants, "constexpr"))
    source = GluonASTSource(module._persistent_tcgen, signature, constants)
    return triton.compile(source, target=GPUTarget("cuda", capability, 32), options={"num_warps": 4})


def audit_compilation(seed, directory, local_capability):
    for wl, m, bn, stages, part, caps, _ in SCOPES:
        for capability in (100, local_capability):
            candidate = compile_scope(kernel, m, bn, stages, part, capability)
            control = compile_scope(seed, m, bn, stages, part, capability)
            compiled, original = candidate.asm["cubin"], control.asm["cubin"]
            assert instructions(compiled) == instructions(original), (wl, capability)
            meta = candidate.metadata
            assert meta.shared == control.metadata.shared and meta.shared + 1024 <= 227 * 1024
            assert meta.tmem_size == control.metadata.tmem_size == 2 * bn <= 512
            assert meta.num_warps == 8 and meta.num_ctas == 1 and meta.global_scratch_size == 0
            scope = directory / f"wl{wl}_{capability}"
            scope.mkdir()
            (scope / "export.cubin").write_bytes(compiled)
            (scope / "export.ptx").write_text(candidate.asm["ptx"])
            peaks, landmarks = register_peaks(compiled, scope, bn // part)
            assert all(peak <= cap for peak, cap in zip(peaks, caps)), (wl, capability, peaks, caps)
            digest = hashlib.sha256(instructions(compiled)).hexdigest()[:12]
            print(f"FACT wl{wl} cc={capability} seed_SASS_match shared={meta.shared} "
                  f"TMEM={meta.tmem_size} live={peaks} text={digest} pc={landmarks}", flush=True)


def phase_values(m):
    # Two planted values per beat give every stage a distinct contribution. The
    # closed-form sums keep the test independent of a GEMM implementation.
    beat = torch.arange(32, device="cuda", dtype=torch.float32)
    row = torch.arange(m, device="cuda")
    col = torch.arange(5120, device="cuda")
    a, b = (torch.zeros((size, 2048), device="cuda", dtype=torch.float16) for size in (m, 5120))
    tags = ((row % 53 - 26, col % 61 - 30, beat - 16, 15 - beat),
            (row // 128 - 31, col // 32 - 79, beat % 7 - 3, 2 - beat % 5))
    for tap, (x, y, p, q) in enumerate(tags):
        a[:, tap::64] = (x[:, None] + p) / 16
        b[:, tap::64] = (y[:, None] + q) / 16
    c = torch.full((m, 5120), float("nan"), device="cuda", dtype=torch.float16)
    kernel.run(a, b, c)
    torch.cuda.synchronize()

    errors = []
    for start in range(0, m, 256):
        expected = 0
        for x, y, p, q in tags:
            x = x[start:start + 256, None].float()
            y = y[None, :].float()
            expected = expected + 32 * x * y + q.sum() * x + p.sum() * y + (p * q).sum()
        error = (c[start:start + 256].float() - (expected / 256).half().float()).abs()
        errors.append(torch.nan_to_num(error, nan=float("inf"), posinf=float("inf")).amax())
    return torch.stack(errors).amax().item()


def profile_child(wl):
    _, m, bn, stages, part, _, _ = next(scope for scope in SCOPES if scope[0] == wl)
    seed = load_seed()
    a = torch.randn((m, 2048), device="cuda", dtype=torch.float16)
    b = torch.randn((5120, 2048), device="cuda", dtype=torch.float16)
    c = torch.empty((m, 5120), device="cuda", dtype=torch.float16)
    real_sms = torch.cuda.get_device_properties(a.device).multi_processor_count
    grid = (min(real_sms, int(os.environ["FK_TARGET_SMS"]), triton.cdiv(m, 128) * (5120 // bn)),)

    def launch_seed():
        descriptors = []
        for tensor, tile in ((a, [128, 64]), (b, [bn, 64]), (c, [128, part])):
            layout = seed.gl.NVMMASharedLayout.get_default_for(tile, seed.gl.float16)
            descriptors.append(seed.GluonDescriptor.from_tensor(tensor, tile, layout))
        seed._persistent_tcgen[grid](*descriptors, 4, bn, stages, num_warps=4)

    launch_seed()
    kernel.run(a, b, c)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for _ in range(3):
        launch_seed()
    for _ in range(3):
        kernel.run(a, b, c)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def profile(wl, floor):
    command = ["ncu", "--csv", "--page", "raw", "--print-units", "base", "--clock-control", "none",
               "--profile-from-start", "off", "--kernel-name-base", "function",
               "--kernel-name", "_persistent_tcgen", "--launch-count", "6",
               "--metrics", ",".join((TENSOR, BARRIER, *SPILLS)), sys.executable, "-B", __file__, "--profile", str(wl)]
    run = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=100)
    lines = [line for line in run.stdout.splitlines() if line.startswith('"')]
    try:
        rows = [row for row in csv.DictReader(io.StringIO("\n".join(lines))) if row["ID"].isdigit()]
        assert run.returncode == 0 and len(rows) == 6
        tensor = [float(row[TENSOR]) for row in rows]
        barrier = [float(row[BARRIER]) for row in rows]
        spill = [tuple(float(row[metric]) for metric in SPILLS) for row in rows]
        print(f"FACT wl{wl} seed/export tensor_pct={tensor[:3]}/{tensor[3:]} "
              f"stall_barrier={barrier[:3]}/{barrier[3:]} max_spill={max(spill)}", flush=True)
        return min(tensor) >= floor and all(pair == (0, 0) for pair in spill)
    except (AssertionError, KeyError, ValueError):
        print(run.stdout[-1500:], flush=True)
        return False


def main():
    compile_only = sys.argv[1:] == ["--compile-only"]
    os.environ.setdefault("FK_TARGET_SMS", "148")
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".d02-phase-") as scratch:
        directory = Path(scratch)
        os.environ["TRITON_CACHE_DIR"] = str(directory / "cache")
        os.environ["TMPDIR"] = scratch
        tempfile.tempdir = scratch
        major, minor = (10, 3) if compile_only else torch.cuda.get_device_capability()
        print("FACT pc order is stage reuse, slot reuse, stage ready, slot ready, beat commit, "
              "tile commit, first readback, final store, slot release, drain", flush=True)
        audit_compilation(load_seed(), directory, 10 * major + minor)
        if compile_only:
            return

        assert os.environ.get("LB_CLOCK_STATE", "").startswith("locked "), "need the locked card runner"
        print(f"FACT export={EXPORT} seed={SEED}", flush=True)
        verdicts = []
        for wl, m, _, stages, part, _, floor in SCOPES:
            print(f"FACT wl{wl} checking M={m} ring={stages} slots=2 strip={part}", flush=True)
            error = phase_values(m)
            print(f"FACT wl{wl} observed_max_diff={error}", flush=True)
            verdicts.append((error == 0, error if math.isfinite(error) else "n/a"))
            if error != 0:
                break
            verdicts.append((profile(wl, floor), "n/a"))
        for passed, error in verdicts:
            print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff={error}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--profile"]:
        profile_child(int(sys.argv[2]))
    else:
        main()
