"""Compile real run() launch signatures without querying or initializing CUDA."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.compiler import make_backend
from triton.experimental.gluon._runtime import GluonASTSource
from triton.runtime.jit import create_function_from_signature

TARGET = GPUTarget("cuda", 100, 32)
BACKEND = make_backend(TARGET)
CUOBJDUMP = os.environ.get("CUOBJDUMP", "/usr/local/cuda-13.3/bin/cuobjdump")
NAMES = ("_one_key", "_tiny", "_single_sequence", "_packed", "_gluon_long")
HERE = Path(__file__).resolve().parent
CARD = "tasks/rsi-fb-016/leaderboard/card/eval/leaderboard/problem.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tool(*args):
    return subprocess.check_output(args, text=True)


def grep_counts(text, patterns):
    return {name: len(re.findall(pattern, text, re.M)) for name, pattern in patterns.items()}


IR_PATTERNS = {
    "loops": r"\bscf\.for\b",
    "async_copy": r"\bttg\.async_copy_global_to_local\b",
    "commit": r"\bttg\.async_commit_group\b",
    "wait": r"\bttg\.async_wait\b",
    "tcgen05": r"\bttng\.tc_gen5_mma\b",
    "dot": r"\bttg\.dot\b|\btt\.dot\b",
}
PTX_PATTERNS = {
    "async_copy": r"\bcp\.async\.(?:ca|cg)\.",
    "commit": r"\bcp\.async\.commit_group\b",
    "wait": r"\bcp\.async\.wait_group\b",
    "tcgen05": r"\btcgen05\.mma\.",
    "local_load": r"\bld\.local\b",
    "local_store": r"\bst\.local\b",
}


def ir_summary(ir):
    regions = []
    for line in ir.splitlines():
        if re.search(r"\bscf\.for\b", line):
            regions.append(("loop", len(line) - len(line.lstrip()), []))
        for kind, pattern in IR_PATTERNS.items():
            if kind == "loops" or not re.search(pattern, line):
                continue
            indent = len(line) - len(line.lstrip())
            if not regions or regions[-1][0] != "loop" or indent <= regions[-1][1]:
                if not regions or regions[-1][0] != "outside":
                    regions.append(("outside", 0, []))
            if kind == "wait":
                kind += "(" + re.search(r"num = (\d+)", line)[1] + ")"
            regions[-1][2].append(kind)
    patterns = (r"\bttg.local_alloc\b", r"\bttg.memdesc_(?:index|subslice)\b",
                r"\bttng.tc_gen5_mma\b", r"\bttng.tmem_alloc\b")
    operands = []
    for line in ir.splitlines():
        if any(re.search(p, line) for p in patterns):
            compact = re.sub(r" loc\(.*\)$", "", line.strip())
            if "memdesc_index" not in compact or re.search(r"2x64x128|2x128x64", compact):
                operands.append(compact)
    return dict(counts=grep_counts(ir, IR_PATTERNS),
                regions=[(kind, ops) for kind, _, ops in regions], operands=operands)


def sass_summary(sass):
    atoms = ("UTCHMMA", "HMMA", "LDGSTS", "LDGDEPBAR", "DEPBAR", "LDTM", "STTM",
             "LDG", "STS", "LDS", "LDSM", "STSM", "LDL", "STL", "USETMAXREG")
    sites = {name: [] for name in atoms}
    branches = []
    for addr, op, operands in re.findall(
            r"^\s*/\*([0-9a-f]+)\*/\s+(?:@!?\w+\s+)?([\w.]+)\s*([^;]*);",
            sass, re.M):
        root = op.split(".")[0]
        if root in sites:
            sites[root].append(addr)
        if root == "BRA":
            dest = re.findall(r"0x([0-9a-f]+)", operands)
            if dest and int(dest[-1], 16) < int(addr, 16):
                branches.append([dest[-1], addr])
    return dict(atoms={k: [len(v), *([v[0], v[-1]] if v else [])] for k, v in sites.items()},
                backward_branches=branches,
                mma_backedges=[dict(target=lo, branch=hi, **{
                    op: sum(int(lo, 16) <= int(pc, 16) <= int(hi, 16) for pc in sites[op])
                    for op in ("UTCHMMA", "HMMA", "LDGSTS", "LDGDEPBAR", "DEPBAR", "LDG", "STS")
                }) for lo, hi in branches
                    if any(int(lo, 16) <= int(pc, 16) <= int(hi, 16)
                           for op in ("UTCHMMA", "HMMA") for pc in sites[op])])


class CompileLaunch:
    def __init__(self, fn, records, binaries, scratch):
        self.fn, self.records, self.binaries, self.scratch = fn, records, binaries, scratch
        self.bind = create_function_from_signature(fn.signature, fn.params, BACKEND)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            bound, spec, options = self.bind(*args, **kwargs)
            _, signature, constants, attrs = self.fn._pack_args(
                BACKEND, kwargs, bound, spec, options)
            source_class = GluonASTSource if self.fn.is_gluon() else ASTSource
            source = source_class(self.fn, signature, constants, attrs)
            key = (source.hash(), tuple(sorted(options.items())))
            if key not in self.binaries:
                log = io.StringIO()
                with contextlib.redirect_stdout(log):
                    binary = triton.compile(source, target=TARGET, options=options)
                asm = binary.asm
                cubin = asm["cubin"]
                ident = str(len(self.binaries))
                path = self.scratch / f"{triton.__version__}-{ident}.cubin"
                path.write_bytes(cubin)
                sass = tool(CUOBJDUMP, "--dump-sass", path)
                usage = tool(CUOBJDUMP, "--dump-resource-usage", path)
                resources = dict((name, int(value)) for name, value in
                                 re.findall(r"\b(REG|STACK|SHARED|LOCAL):(\d+)", usage))
                assert len(resources) == 4, usage
                spills = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log.getvalue())
                assert spills is not None, log.getvalue()
                self.binaries[key] = dict(
                    id=ident, cubin_sha256=sha(cubin), cubin_bytes=len(cubin),
                    ttgir_sha256=sha(asm["ttgir"].encode()), ptx_sha256=sha(asm["ptx"].encode()),
                    shared_bytes=binary.metadata.shared,
                    tmem_alloc_ptx=re.findall(r"^\s*(.*tcgen05\.(?:alloc|dealloc)\..*;)", asm["ptx"], re.M),
                    tmem_columns=getattr(binary.metadata, "tmem_size", None),
                    registers=resources, ptxas_spill_store_load=list(map(int, spills.groups())),
                    ttgir=ir_summary(asm["ttgir"]), ptx=grep_counts(asm["ptx"], PTX_PATTERNS),
                    sass=sass_summary(sass))
            self.records.append(dict(
                kernel=self.fn.__name__, grid=grid, binary=self.binaries[key]["id"],
                signature=signature, constants={self.fn.arg_names[k[0]]: v
                                                for k, v in constants.items()},
                attrs={self.fn.arg_names[k[0]]: v for k, v in attrs.items()}, options=options))
        return launch


def args_for(workload, layout):
    nq, nk, ni = (workload["axes"][k] for k in ("total_q", "total_kv", "len_indptr"))
    shapes = [(nq, 32, 128), (nk, 4, 128), (nk, 4, 128), (ni,), (ni,),
              (nq, 32, 128), (nq, 32)]
    dtypes = [torch.bfloat16] * 3 + [torch.int32] * 2 + [torch.bfloat16, torch.float32]
    # CPU allocations supply real pointer alignment to the stock binder. The card's
    # aligned 256-byte shifts have the same specialization attributes.
    args = [torch.empty(shape, dtype=dtype, device="cpu")
            for shape, dtype in zip(shapes, dtypes)]
    if layout == "strided_q":
        args[0] = torch.empty((nq, 32, 256), dtype=dtypes[0], device="cpu")[..., ::2]
    if layout == "unaligned_contiguous_q":
        args[0] = torch.empty(args[0].numel() + 1, dtype=dtypes[0], device="cpu")[1:].view(shapes[0])
    if layout == "independent_views":
        strides = [(8523, 261, 2), (1589, 391, 3), (1135, 277, 2),
                   (2,), (3,), (16931, 521, 4), (109, 3)]
        for i, (shape, stride) in enumerate(zip(shapes, strides)):
            size = 1 + sum((n - 1) * s for n, s in zip(shape, stride))
            args[i] = torch.empty(size + i + 1, dtype=dtypes[i], device="cpu").as_strided(
                shape, stride, storage_offset=i + 1)
    return (*args[:5], workload["inputs"]["sm_scale"]["value"], *args[5:])


def main(root, scratch):
    problem = (root / CARD).read_bytes()
    workloads = json.loads(problem)["group"]
    records, binaries = [], {}
    hw = SimpleNamespace(major=10, minor=0, shared_memory_per_block_optin=227 * 1024)
    sources = (HERE / "baseline.py", HERE / "kernel.py")
    for source in sources:
        spec = importlib.util.spec_from_file_location(source.stem, source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in NAMES:
            setattr(module, name, CompileLaunch(getattr(module, name), records, binaries, scratch))
        with patch.object(torch.cuda, "get_device_properties", return_value=hw):
            for row in workloads:
                i = row["index"]
                layouts = ("card", "strided_q", "unaligned_contiguous_q", "independent_views") \
                    if i in (4, 5) else ("card", "strided_q") if i == 14 else ("card",)
                for layout in layouts:
                    before = len(records)
                    args = args_for(row["workload"], layout)
                    module.run(*args)
                    assert len(records) == before + 1, (i, layout)
                    records[-1].update(source=source.name, workload=i, layout=layout,
                                       axes=row["workload"]["axes"])
                    del args
    compiler = triton.backends.nvidia.compiler
    ptxas = compiler.get_ptxas(100) if triton.__version__.startswith("3.6.") else compiler.get_ptxas()
    print_evidence(dict(triton=triton.__version__, target="sm100",
                          ptxas=tool(ptxas.path, "--version").strip().splitlines()[-2:],
                          cuobjdump=tool(CUOBJDUMP, "--version").strip().splitlines()[-2:],
                          source_sha256={path.name: sha(path.read_bytes()) for path in sources},
                          card_sha256=sha(problem), dispatch=records,
                          binaries=list(binaries.values())))


def print_evidence(evidence):
    print("{")
    items = []
    for key, value in evidence.items():
        if key in ("dispatch", "binaries"):
            rows = ",\n".join("    " + json.dumps(row, separators=(",", ":")) for row in value)
            items.append(f'  "{key}": [\n{rows}\n  ]')
        else:
            items.append(f'  "{key}": {json.dumps(value)}')
    print(",\n".join(items))
    print("}")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
