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


def sass_counts(sass):
    atoms = ("UTCHMMA", "HMMA", "LDGSTS", "LDGDEPBAR", "DEPBAR", "LDTM", "STTM",
             "LDG", "STS", "LDS", "LDSM", "STSM", "LDL", "STL", "USETMAXREG")
    counts = dict.fromkeys(atoms, 0)
    for op in re.findall(r"^\s*/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([\w.]+)", sass, re.M):
        root = op.split(".")[0]
        if root in counts:
            counts[root] += 1
    return counts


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
                    ttgir=grep_counts(asm["ttgir"], IR_PATTERNS),
                    ptx=grep_counts(asm["ptx"], PTX_PATTERNS),
                    sass=sass_counts(sass))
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
    packed = [(4096, 128, 1), (512, 128, 1), (512, 128, 1), (1,), (1,),
              (4096, 128, 1), (32, 1)]
    names = ("q", "k", "v", "qo", "ko", "o", "lse")
    independent = [(8523, 261, 2), (1589, 391, 3), (1135, 277, 2),
                   (2,), (3,), (16931, 521, 4), (109, 3)]
    tensors = []
    for i, (name, shape, dtype, stride) in enumerate(zip(names, shapes, dtypes, packed, strict=True)):
        width = torch.empty(0, dtype=dtype, device="meta").element_size()
        # Frozen card shifts each allocation by multiples of 256 bytes.
        offset = 256 // width
        if layout == "independent":
            stride, offset = independent[i], offset + i + 1
        if layout == f"offset_{name}":
            offset += 1
        if layout == f"stride_{name}":
            stride = (stride[0] + 1, *stride[1:])
        span = 1 + sum(max(0, n - 1) * s for n, s in zip(shape, stride))
        t = torch.empty(offset + span, dtype=dtype, device="meta").as_strided(
            shape, stride, storage_offset=offset)
        # Same effective alignment as an aligned allocation plus the view offset.
        t.data_ptr = lambda t=t: 0x100000 + t.storage_offset() * t.element_size()
        tensors.append(t)
    return (*tensors[:5], workload["inputs"]["sm_scale"]["value"], *tensors[5:])


def exercise(module, records, workload, *, case, layout="card", arch=(10, 0), shared=227):
    hw = SimpleNamespace(major=arch[0], minor=arch[1], shared_memory_per_block_optin=shared * 1024)
    before = len(records)
    with patch.object(torch.cuda, "get_device_properties", return_value=hw):
        module.run(*args_for(workload, layout))
    axes = workload["axes"]
    assert len(records) == before + bool(axes["total_q"]), (case, layout)
    observed = records[-1] if len(records) > before else dict(kernel=None)
    observed.update(case=case, layout=layout, arch=arch, shared_kib=shared, axes=axes)
    return observed


def synthetic(batch, nq=4096, nk=4097):
    return dict(axes=dict(total_q=nq, total_kv=nk, len_indptr=batch + 1),
                inputs=dict(sm_scale=dict(value=0.0883883461356163)))


class BindLaunch(CompileLaunch):
    """Capture ordinary launch specialization without invoking the compiler."""
    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            bound, spec, options = self.bind(*args, **kwargs)
            _, signature, constants, attrs = self.fn._pack_args(
                BACKEND, kwargs, bound, spec, options)
            self.records.append(dict(
                kernel=self.fn.__name__, grid=grid, signature=signature,
                mt=bound.get("MT"), attrs={self.fn.arg_names[k[0]]: v for k, v in attrs.items()},
                constants={self.fn.arg_names[k[0]]: v for k, v in constants.items()},
                options=options))
        return launch


def normal_property_dispatch(root):
    rows = json.loads((root / CARD).read_text())["group"]
    out = []
    for filename in ("baseline.py", "kernel.py"):
        spec = importlib.util.spec_from_file_location(Path(filename).stem, HERE / filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        records = []
        for name in NAMES:
            setattr(module, name, BindLaunch(getattr(module, name), records, None, None))
        for row in rows:
            i, w = row["index"], row["workload"]
            exercise(module, records, w, case=f"card_{i}")
            if i not in (4, 5):
                continue
            for name in ("q", "k", "v", "qo", "ko", "o", "lse"):
                for prefix in ("offset", "stride"):
                    layout = f"{prefix}_{name}"
                    exercise(module, records, w, case=f"{i}_{layout}", layout=layout)
            exercise(module, records, w, case=f"{i}_independent", layout="independent")
            for major, minor in ((9, 0), (10, 1), (10, 3), (12, 0)):
                exercise(module, records, w, case=f"{i}_sm{major}{minor}", arch=(major, minor))
        out.append(records)
    pairs = []
    for a, b in zip(*out, strict=True):
        if a["case"] in ("card_4", "card_5") and triton.__version__.startswith("3.5."):
            assert a["kernel"] == b["kernel"] == "_packed"
            assert a["mt"] == 16 and b["mt"] == 8
        else:
            assert a == b, (a, b)
        pairs.append((b["case"], b["kernel"], a["mt"], b["mt"]))
    print(json.dumps(dict(triton=triton.__version__, matched_cases=len(pairs),
                          fields=["case", "kernel", "seed_mt", "guarded_mt"],
                          dispatch=pairs), indent=2))


def main(root, scratch):
    problem = (root / CARD).read_bytes()
    workloads = json.loads(problem)["group"]
    binaries = {}
    sources = (HERE / "baseline.py", HERE / "kernel.py")
    evidence = {}
    for source in sources:
        records = []
        spec = importlib.util.spec_from_file_location(source.stem, source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        descriptor = module._HAS_TMEM_COL_STRIDE
        assert descriptor == triton.__version__.startswith("3.6.")
        for name in NAMES:
            setattr(module, name, CompileLaunch(getattr(module, name), records, binaries, scratch))
        result = {}
        for row in workloads:
            i, w = row["index"], row["workload"]
            case = f"card_{i}"
            result[case] = exercise(module, records, w, case=case)
            if i in (4, 5):
                for layout in ("offset", "stride"):
                    for view in ("q", "k", "v", "qo", "ko", "o", "lse"):
                        case = f"{i}_{layout}_{view}"
                        # Suppress the descriptor here so each guard miss is observed
                        # on the packed path, including O/LSE and both offset arrays.
                        result[case] = exercise(module, records, w, case=case,
                                                layout=f"{layout}_{view}", shared=160)
                case = f"{i}_packed"
                result[case] = exercise(module, records, w, case=case, shared=160)
        for batch in (1, 2, 3, 7, 15, 16, 17, 27, 31, 32, 33, 34, 63, 64, 65,
                      127, 128, 129, 255, 256, 257):
            case = f"batch_{batch}"
            result[case] = exercise(module, records, synthetic(batch), case=case, shared=160)
        for arch in ((9, 0), (10, 1), (10, 3), (12, 0)):
            case = f"arch_{arch[0]}_{arch[1]}"
            result[case] = exercise(module, records, synthetic(27), case=case, arch=arch, shared=160)
        for case, nq, nk in (("q_below", 4095, 4097), ("empty_kv", 4096, 0), ("empty_q", 0, 4097)):
            result[case] = exercise(module, records, synthetic(27, nq, nk), case=case, shared=160)
        evidence[source.name] = result

    seed, candidate = (evidence[path.name] for path in sources)
    by_id = {v["id"]: v for v in binaries.values()}
    findings = []
    for case, a in seed.items():
        b = candidate[case]
        changed = (case.endswith("_packed") or case.startswith("batch_")
                   or not descriptor and case in ("card_4", "card_5"))
        if changed:
            assert a["kernel"] == b["kernel"] == "_packed", case
            assert a["constants"]["MT"] == 16 and b["constants"]["MT"] == 8, case
            assert {**a["constants"], "MT": 8} == b["constants"], case
            assert a["attrs"] == b["attrs"] and len(b["attrs"]) == 7, case
            assert a["options"] == b["options"] == dict(num_warps=4, num_stages=2), case
            assert b["grid"] == ((b["axes"]["total_q"] + 7 * b["constants"]["BATCH"]) // 8, 4)
            old, new = (by_id[r["binary"]] for r in (a, b))
            if any(y > x for x, y in zip(old["ptxas_spill_store_load"], new["ptxas_spill_store_load"])):
                findings.append(case)
        else:
            assert a == b, (case, a, b)
    for i in range(15):
        expected = ("_tiny", "_one_key", "_single_sequence", "_packed", "_gluon_long",
                    "_gluon_long", "_tiny", "_one_key", "_single_sequence", "_single_sequence",
                    "_tiny", "_one_key", "_single_sequence", "_single_sequence", "_gluon_long")[i]
        if not descriptor and expected == "_gluon_long":
            expected = "_packed"
        assert candidate[f"card_{i}"]["kernel"] == expected, i

    compiler = triton.backends.nvidia.compiler
    ptxas = compiler.get_ptxas(100) if triton.__version__.startswith("3.6.") else compiler.get_ptxas()
    print_evidence(dict(triton=triton.__version__, target="sm100",
                          ptxas=tool(ptxas.path, "--version").strip().splitlines()[-2:],
                          cuobjdump=tool(CUOBJDUMP, "--version").strip().splitlines()[-2:],
                          source_sha256={path.name: sha(path.read_bytes()) for path in sources},
                          card_sha256=sha(problem), added_spills=findings, dispatch=evidence,
                          binaries=list(binaries.values())))


def print_evidence(evidence):
    print("{")
    items = []
    for key, value in evidence.items():
        if key == "binaries":
            rows = ",\n".join("    " + json.dumps(row, separators=(",", ":")) for row in value)
            items.append(f'  "{key}": [\n{rows}\n  ]')
        else:
            items.append(f'  "{key}": {json.dumps(value)}')
    print(",\n".join(items))
    print("}")


if __name__ == "__main__":
    if sys.argv[1] == "--dispatch-only":
        normal_property_dispatch(Path(sys.argv[2]))
    else:
        main(*map(Path, sys.argv[1:]))
