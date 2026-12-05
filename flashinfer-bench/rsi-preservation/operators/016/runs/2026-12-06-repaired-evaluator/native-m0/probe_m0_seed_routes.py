"""Capture native lowering for the digest-matched D0.1 dispatch routes."""

import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import torch
import triton

from sass_tools import parse_sass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel as seed

SEED_SHA = "95c7a7a14bd1c4f931cac037d1e8443544bb48459df20d0b9ed590b9dfde4c55"
SYMBOLS = ("_one_key", "_tiny", "_single_sequence", "_packed", "_gluon_long")
ATOMS = {"HMMA", "UTCHMMA", "LDTM", "STTM", "STS", "LDS", "STSM", "LDSM",
         "LDGSTS", "UTMALDG"}
IR_PATHS = re.compile(r"ttg\.(local_|convert_layout)|ttng\.(tc_gen5_mma|tmem_|async_tma_)|tt\.dot")
LINE_INFO = re.compile(r'File "([^"]+)", line (\d+)')
ROUTES = (
    # name, total queries, total keys, requests, use strided offsets
    ("empty_q", 0, 1, 1, False),
    ("one_key", 1, 1, 1, False),
    ("tiny", 6, 6, 1, False),
    ("short16", 16, 16, 1, False),
    ("short32", 32, 32, 1, False),
    ("short16_32_64", 34, 34, 1, False),
    ("short32_64", 34, 48, 1, False),
    ("short64", 16, 64, 1, False),
    ("packed_hmma_b1", 65, 65, 1, False),
    ("packed_hmma", 172, 172, 3, False),
    ("mid_card", 969, 969, 15, False),
    ("large_card", 16294, 16294, 33, False),
    ("large_card_b27", 12251, 12251, 27, False),
    ("packed_mid", 969, 969, 15, True),
    ("packed_large", 16294, 16294, 33, True),
)


def offsets(count, batch, strided):
    step = 2 if strided else 1
    values = [0] * ((batch + 1) * step)
    values[::step] = [count * i // batch for i in range(batch + 1)]
    return torch.tensor(values, dtype=torch.int32, device="cuda")[::step]


def capture_dispatch(launches):
    class Capture:
        def __init__(self, symbol, jit):
            self.symbol = symbol
            self.jit = jit

        def __getitem__(self, grid):
            real_launch = self.jit[grid]

            def launch(*args, **kwargs):
                compiled = real_launch(*args, **kwargs)
                launches.append((self.symbol, grid, compiled))
                return compiled

            return launch

    for symbol in SYMBOLS:
        setattr(seed, symbol, Capture(symbol, getattr(seed, symbol)))


def collect_binary(compiled, archive):
    cubin = compiled.asm["cubin"]
    identity = hashlib.sha256(cubin).hexdigest()
    path = archive / f"{identity}.cubin"
    path.write_bytes(cubin)
    for ir in ("ttgir", "ptx"):
        path.with_suffix(f".{ir}").write_text(compiled.asm[ir])
    sass = subprocess.check_output(["cuobjdump", "--dump-sass", str(path)], text=True)
    path.with_suffix(".sass").write_text(sass)
    # Source-line annotations complement TTGIR's SSA def-use chains and the
    # raw register, shared-address, and descriptor operands in the SASS.
    annotated = subprocess.check_output(["nvdisasm", "-g", "-ndf", str(path)], text=True)
    path.with_suffix(".annotated.sass").write_text(annotated)
    instructions = parse_sass(sass).instructions
    assert instructions, f"no native instructions decoded for {identity}"

    atoms = defaultdict(list)
    for instruction in instructions:
        if instruction.opcode.split(".")[0] in ATOMS:
            atoms[instruction.opcode].append(int(instruction.addr, 16))
    ranges = {op: [len(pcs), hex(min(pcs)), hex(max(pcs))] for op, pcs in atoms.items()}
    print(f"operand paths for {identity}", flush=True)
    for line in compiled.asm["ttgir"].splitlines():
        if IR_PATHS.search(line):
            print(line.strip())
    source_line = None
    seen = set()
    for line in annotated.splitlines():
        loc = LINE_INFO.search(line)
        if loc:
            source_line = (Path(loc[1]).name, int(loc[2]))
        for instruction in parse_sass(line).instructions:
            atom = instruction.opcode
            if atom.split(".")[0] not in ATOMS:
                continue
            key = (source_line, atom)
            if key not in seen:
                seen.add(key)
                print(f"{source_line} {instruction.addr} {atom} {instruction.operands}")
    return identity, atoms, ranges


def main():
    digest = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    assert digest == SEED_SHA, f"seed digest mismatch: {digest}"
    props = torch.cuda.get_device_properties(0)
    assert (props.major, props.minor) == (10, 0), props.name
    archive = ROOT / "notes" / "m0_seed_evidence" / triton.__version__
    archive.mkdir(parents=True, exist_ok=True)
    launches = []
    capture_dispatch(launches)
    descriptor_capable = False
    manifest = []
    summaries = []
    print(f"seed={digest} gpu={props.name} triton={triton.__version__}")
    for name, nq, nk, batch, strided in ROUTES:
        q = torch.zeros((nq, 32, 128), dtype=torch.bfloat16, device="cuda")
        k = torch.zeros((nk, 4, 128), dtype=q.dtype, device=q.device)
        v = torch.zeros_like(k)
        out = torch.empty_like(q)
        lse = torch.empty((nq, 32), dtype=torch.float32, device=q.device)
        qo = offsets(nq, batch, strided)
        ko = offsets(nk, batch, strided)
        eligible = nq >= 512 and seed._descriptor_eligible(q, k, v, qo, ko, out, lse)
        if name == "mid_card":
            descriptor_capable = eligible
        before = len(launches)
        print(f"launch {name} nq={nq} nk={nk} batch={batch} descriptor={eligible}", flush=True)
        seed.run(q, k, v, qo, ko, 128 ** -0.5, out, lse)
        torch.cuda.synchronize()
        if nq == 0:
            assert len(launches) == before
            summaries.append(f"{name}=host")
            continue
        assert len(launches) == before + 1
        symbol, grid, compiled = launches[-1]
        identity, atoms, ranges = collect_binary(compiled, archive)
        mma = {op.split(".")[0] for op in atoms} & {"HMMA", "UTCHMMA"}
        if symbol in ("_one_key", "_tiny"):
            assert not mma, (name, mma)
        else:
            assert mma, (name, symbol, ranges)
        assert (symbol == "_gluon_long") == eligible, (name, symbol, eligible)
        entry = dict(case=name, nq=nq, nk=nk, batch=batch, offset_stride=qo.stride(0),
                     symbol=symbol, grid=grid, num_warps=compiled.metadata.num_warps,
                     shared=compiled.metadata.shared, cubin=identity, native_atoms=ranges)
        print(json.dumps(entry))
        manifest.append(entry)
        facts = ",".join(
            f"{op}:{hex(min(pcs))[2:]}-{hex(max(pcs))[2:]}"
            for op, pcs in atoms.items() if op.split(".")[0] in {"HMMA", "UTCHMMA", "UTMALDG"}
        )
        summaries.append(f"{name} {symbol} {identity[:12]} {facts or 'no MMA'}")

    (archive / "manifest.json").write_text(json.dumps({
        "seed": digest, "compiler": triton.__version__, "device": props.name,
        "empty_q": "no launch", "descriptor_capable": descriptor_capable, "routes": manifest,
    }, indent=2))
    print(f"seed={digest} B200 Triton={triton.__version__} "
          f"descriptor={'enabled' if descriptor_capable else 'N/A'} archive={archive.relative_to(ROOT)}")
    for summary in summaries:
        print(summary)
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
