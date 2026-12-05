"""Compile the dispatched short route for SM100 without initializing CUDA."""
import argparse
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".tool-cache" / "compile"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TRITON_ALWAYS_COMPILE"] = "1"
os.environ["TRITON_DUMP_PTXAS_LOG"] = "1"
os.environ["TMPDIR"] = str(ROOT / ".tool-cache" / "tmp")
Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)

import triton
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas
from triton.experimental.gluon._runtime import GluonASTSource

import kernel


REPRESENTATIVE = (13, 16, 23, 32, 33, 34, 48, 56, 64)
FORCED_STRIDED = ((16, 13, 16), (23, 23, 32), (34, 34, 64), (64, 34, 64), (16, 64, 64))
STRIDES = {
    "contiguous": (4096, 128, 1, 512, 128, 1, 512, 128, 1, 4096, 128, 1, 32, 1),
    "strided": (12419, 385, 3, 1079, 265, 2, 1627, 399, 3, 16711, 521, 4, 1, 71),
}
SEED_HASH = "95c7a7a14bd1c4f931cac037d1e8443544bb48459df20d0b9ed590b9dfde4c55"


def run_tool(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT)


def sanitize(content, tmp):
    content = content.replace(str(tmp), "<temporary>").replace(str(ROOT), "<experiment>")
    content = content.replace(str(Path(triton.__file__).resolve().parent), "<triton>")
    return re.sub(r'(?m)^\s*\.file\s+(\d+)\s+".*?([^/"]+)"[^\n]*$', r'.file \1 "\2"', content)


def count(pattern, content):
    return len(re.findall(pattern, content, re.MULTILINE))


def compile_case(out, cuobjdump, nq, nk, width, variant, *, retain):
    tag = f"q{nq}_kv{nk}_tile{width}_{variant}"
    signature = dict(zip(kernel._short_warp.arg_names,
                         ("*bf16", "*bf16", "*bf16", "*bf16", "*fp32", "fp32",
                          "constexpr", "constexpr", "constexpr", "constexpr", "constexpr"),
                         strict=True))
    constants = dict(S=STRIDES[variant], NQ=nq, NK=nk, M=16, N=width)
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(5)} if variant == "contiguous" else {}
    source = GluonASTSource(kernel._short_warp, signature, constants, attrs)
    ptxas_log = StringIO()
    with redirect_stdout(ptxas_log):
        binary = triton.compile(source, target=GPUTarget("cuda", 100, 32),
                                options={"num_warps": 1, "num_stages": 1})
    shared = binary.metadata.shared
    ptx = binary.asm["ptx"]
    ttgir = binary.asm["ttgir"]
    with TemporaryDirectory(dir=out) as directory:
        tmp = Path(directory)
        cubin = tmp / "kernel.cubin"
        cubin.write_bytes(binary.asm["cubin"])
        resources = run_tool(cuobjdump, "--dump-resource-usage", str(cubin))
        sass = run_tool(cuobjdump, "--dump-sass", str(cubin))
        if retain:
            (out / f"{tag}.ptx").write_text(sanitize(ptx, tmp))
            (out / f"{tag}.ttgir").write_text(sanitize(ttgir, tmp))
            (out / f"{tag}.sass").write_text(sanitize(sass, tmp))
            (out / f"{tag}.resources.txt").write_text(sanitize(resources, tmp))
            (out / f"{tag}.ptxas.txt").write_text(sanitize(ptxas_log.getvalue(), tmp).strip() + "\n")

    spill = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", ptxas_log.getvalue())
    if spill is None:
        raise RuntimeError("ptxas spill byte report unavailable")
    probability_handoffs = count(
        r"ttg.convert_layout .*? : tensor<16x(?:16|32|64)xbf16, #mma> -> tensor<"
        r"16x(?:16|32|64)xbf16, #ttg.dot_op<\{opIdx = 0", ttgir
    )
    dots = count(r"\btt.dot\b", ttgir)
    register_a_dots = count(r"\btt\.dot\s+%[\w.]+,.*?\bdot_op<\{opIdx = 0", ttgir)

    # Whole-kernel counts are stronger than a score/probability window when zero.
    stats = {
        "case": tag,
        "artifacts_saved": retain,
        "ttgir_bf16_probability_handoffs": probability_handoffs,
        "ttgir_dots": dots,
        "ttgir_mma_a_reg": register_a_dots,
        "ptx_bf16_mma": count(r"\bmma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.bf16\.bf16\.f32\b", ptx),
        "ptx_exp2": count(r"\bex2\.", ptx),
        "ptx_shuffle": count(r"\bshfl\.", ptx),
        "ptx_shared_access": count(r"(?m)^\s*(?:@!?%\w+\s+)?(?:ld|st|atom|red|cp|ldmatrix|stmatrix)\.[^\s;]*\bshared\b", ptx),
        "ptx_local_access": count(r"\b(?:ld|st)\.local\b", ptx),
        "ptx_cta_barriers": count(r"\b(?:bar\.|barrier\.|mbarrier\.)", ptx),
        "sass_hmma": count(r"\bHMMA\.", sass),
        "sass_shuffle": count(r"\bSHFL\b", sass),
        "sass_shared_store": count(r"\b(?:STS|STSM)\b", sass),
        "sass_shared_load": count(r"\b(?:LDS|LDSM|LDGSTS)\b", sass),
        "sass_local_store": count(r"\bSTL\b", sass),
        "sass_local_load": count(r"\bLDL\b", sass),
        "registers_per_thread": int(re.search(r"\bREG:(\d+)", resources)[1]),
        "static_shared_bytes": int(re.search(r"\bSHARED:(\d+)", resources)[1]),
        "dynamic_shared_bytes": shared,
        "ptxas_spill_store_bytes": int(spill[1]),
        "ptxas_spill_load_bytes": int(spill[2]),
        "stack_bytes": int(re.search(r"\bSTACK:(\d+)", resources)[1]),
        "local_bytes": int(re.search(r"\bLOCAL:(\d+)", resources)[1]),
    }
    stats["status"] = (
        "PASS" if stats["ptx_bf16_mma"] and stats["sass_hmma"]
        and stats["ptx_exp2"] and stats["sass_shuffle"]
        and ".target sm_100a" in ptx and ".reqntid 32" in ptx
        and binary.metadata.num_warps == 1
        and probability_handoffs and dots == register_a_dots == 2 * probability_handoffs
        and not any(value for name, value in stats.items()
                    if any(term in name for term in ("shared", "local", "stack", "spill", "barrier")))
        else "FAIL"
    )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuobjdump", default="/usr/local/cuda/bin/cuobjdump")
    args = parser.parse_args()
    assert hashlib.sha256((ROOT / "baseline.py").read_bytes()).hexdigest() == SEED_HASH
    assert STRIDES["contiguous"] == kernel._SHORT_WARP_STRIDES
    out = ROOT / "evidence" / f"triton-{triton.__version__}"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    cases = [(n, n, next(w for w in (16, 32, 64) if n <= w), "contiguous", n in REPRESENTATIVE)
             for n in range(9, 65)]
    cases += [(nq, nk, width, "strided", True) for nq, nk, width in FORCED_STRIDED]
    for nq, nk, width, variant, retain in cases:
        guarded = variant == "contiguous" and nq <= 48
        route = "guarded_warp" if guarded else "forced_offline_seed_fallback"
        try:
            result = compile_case(out, args.cuobjdump, nq, nk, width, variant, retain=retain)
            if not guarded:
                result["status"] = ("FORCED_SPILLS" if result["ptxas_spill_store_bytes"]
                                    or result["ptxas_spill_load_bytes"]
                                    else "FORCED_CLEAN" if result["status"] == "PASS" else "FAIL")
        except Exception as error:
            result = {
                "case": f"q{nq}_kv{nk}_tile{width}_{variant}",
                "status": "UNAVAILABLE",
                "error": sanitize(str(error), out),
            }
        result["route"] = route
        records.append(result)
        print(json.dumps(result), flush=True)
    summary = {
        "target": "sm_100a",
        "triton": triton.__version__,
        "ptxas": run_tool(get_ptxas(100).path if triton.__version__.startswith("3.6") else get_ptxas().path,
                           "--version").strip(),
        "cuobjdump": run_tool(args.cuobjdump, "--version").strip(),
        "source_sha256": hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest(),
        "cases": records,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    raise SystemExit(any(record["status"] not in ("PASS", "FORCED_SPILLS", "FORCED_CLEAN")
                         for record in records))


if __name__ == "__main__":
    main()
