"""Certify the B200 lowering of D1.1's isolated down-projection stage change."""

from contextlib import redirect_stdout
import hashlib
import inspect
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SEED_SHA = "74989d7b871da2f56140eefa81153d42f9c1f3ee01f9316dfca995ebcc244231"
LONG_WORKLOADS = (("wl8", 14107), ("wl9", 11948))
DOWN_POINTERS = (
    "*fp8e4nv", "*fp32", "*fp8e4nv", "*fp32", "*i32",
    "*i32", "*i32", "*i32", "*fp32", "*fp32",
)


def compile_down(tokens, stages):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from kernel import _SHAPE_KNOBS, _gemm

    rows, _, warps, _ = _SHAPE_KNOBS["persistent"]
    constants = dict(M=rows, N=7168, K=2048, DOWN=True, STAGES=stages, SWAP=False)
    types = DOWN_POINTERS + ("i32", "i32") + ("constexpr",) * len(constants)
    signature = dict(zip(_gemm.arg_names, types, strict=True))
    aligned_args = list(range(len(DOWN_POINTERS)))
    for name, value in (("T", tokens), ("CAP", 8 * tokens)):
        if value % 16 == 0:
            aligned_args.append(_gemm.arg_names.index(name))
    attrs = {(i,): [["tt.divisibility", 16]] for i in aligned_args}
    source = ASTSource(_gemm, signature, constants, attrs)
    with redirect_stdout(io.StringIO()) as compiler_output:
        kernel = triton.compile(source, target=GPUTarget("cuda", 100, 32),
                                options={"num_warps": warps})
    return kernel, compiler_output.getvalue()


def verify_pipeline(kernel, slots):
    ptx = kernel.asm["ptx"]
    assert re.search(r"^\s*\.target\s+sm_100a\b", ptx, re.M), "B200 target missing"
    assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in ptx, "MMA path changed"
    waits = [int(value) for value in re.findall(r"cp\.async\.wait_group\s+(\d+);", ptx)]
    assert waits == [6 * (slots - 1), 0], f"unexpected PTX waits {waits}"

    ttgir = kernel.asm["ttgir"]
    prefill, loop_and_drain = ttgir.split(" = scf.for ", 1)
    loop, drain = loop_and_drain.split("scf.yield ", 1)
    allocations = re.findall(r"ttg\.local_alloc .*?!ttg\.memdesc<([^,]+),", prefill)
    operand_shapes = ("128x128xf8E4M3FN", "1xf32", *("32x128xf8E4M3FN",) * 3, "32xf32")
    assert sorted(allocations) == sorted(f"{slots}x{shape}" for shape in operand_shapes), (
        f"unexpected shared ring allocations {allocations}"
    )
    prefill_groups = prefill.count("ttg.async_commit_group ")
    assert prefill_groups == 6 * slots, f"unexpected prefill groups {prefill_groups}"
    assert loop.count("ttg.async_commit_group ") == 6, "refill is not a complete block"
    wait = re.search(r"(%[\w.]+) = ttg\.async_wait ([^{]+)\{num = (\d+) : i32\}", loop)
    assert wait and len(wait[2].split(",")) == 6 and int(wait[3]) == waits[0], (
        "consumer wait does not cover six copy groups"
    )
    assert len(re.findall(rf"ttg\.local_load \S+ token {re.escape(wait[1])}\b", loop)) == 6, (
        "consumer does not read all six operands from the waited block"
    )
    assert re.search(r"ttg\.async_wait \{num = 0 : i32\}", drain), "final drain missing"
    dots = re.findall(r"(%[\w.]+) = tt\.dot %[^,]+, (%[^,]+), (%[^,]+), ", loop)
    assert len(dots) == 3 and all(
        current[1] == previous[1] and current[2] == previous[0]
        for previous, current in zip(dots, dots[1:])
    ), "three activation terms do not share one weight and accumulation chain"
    return f"slots={slots} prefill_blocks={prefill_groups // 6} wait_groups={waits}"


def report_resources(kernel, compiler_output, cubin_path):
    cubin_path.write_bytes(kernel.asm["cubin"])
    resource_text = subprocess.check_output(
        ["cuobjdump", "--dump-resource-usage", str(cubin_path)], text=True
    )
    resources = dict((key, int(value)) for key, value in
                     re.findall(r"(REG|STACK|SHARED|LOCAL):(\d+)", resource_text))
    registers, stack, elf_shared, local = (resources[key] for key in
                                           ("REG", "STACK", "SHARED", "LOCAL"))
    spills = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", compiler_output)
    assert spills, "ptxas spill report missing"
    spill_stores, spill_loads = map(int, spills.groups())
    metadata = kernel.metadata
    threads = metadata.num_warps * metadata.warp_size
    assert (metadata.num_warps, threads, metadata.num_ctas) == (4, 128, 1)
    assert 0 < registers <= 255 and metadata.tmem_size == 0
    assert metadata.shared <= 227 * 1024

    # NVIDIA Nsight Compute's B200 allocation units are 256 words per warp
    # and 128 shared bytes. The ELF shared count includes the driver reserve.
    registers_cta = ((registers * 32 + 255) // 256) * 256 * metadata.num_warps
    shared_cta = ((metadata.shared + elf_shared + 127) // 128) * 128
    limits = {
        "registers": 65536 // registers_cta,
        "shared": (228 * 1024) // shared_cta,
        "warps": 64 // metadata.num_warps,
        "threads": 2048 // threads,
        "blocks": 32,
    }
    resident = min(limits.values())
    limiters = ",".join(name for name, bound in limits.items() if bound == resident)
    print(f"warps={metadata.num_warps} threads={threads} registers_per_thread={registers} "
          f"allocated_register_words_per_cta={registers_cta} "
          f"dynamic_shared_bytes={metadata.shared} elf_shared_bytes={elf_shared} "
          f"allocated_shared_bytes_per_cta={shared_cta} tmem_columns={metadata.tmem_size} "
          f"stack_bytes={stack} local_bytes={local} ptxas_spill_store_bytes={spill_stores} "
          f"ptxas_spill_load_bytes={spill_loads} b200_cta_limit={resident} "
          f"b200_cta_limiters={limiters} shared_cta_limit={limits['shared']}")
    return resident


def main():
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    digest = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    assert digest == SEED_SHA, f"unexpected seed source SHA-256 {digest}"
    print(f"B200 control=106686 SOL=0.932883 latest=107613 SOL=0.931619 "
          f"target=sm_100a seed_sha256={digest}")
    with tempfile.TemporaryDirectory(prefix=".down-depth-", dir=ROOT) as directory:
        work = Path(directory)
        tempfile.tempdir = directory
        os.environ["TRITON_CACHE_DIR"] = str(work / "cache")
        os.environ["TRITON_ALWAYS_COMPILE"] = "1"
        os.environ["TRITON_DUMP_PTXAS_LOG"] = "1"

        import triton.language as tl

        api = inspect.signature(tl.range)
        assert "num_stages" in api.parameters
        for name, tokens in LONG_WORKLOADS:
            residency = []
            for stages in (3, 2):
                print(f"{name} T={tokens} API=triton.language.range{api} "
                      f"loop_num_stages={stages}")
                kernel, compiler_output = compile_down(tokens, stages)
                print(verify_pipeline(kernel, slots=stages - 1))
                residency.append(report_resources(kernel, compiler_output, work / "down.cubin"))
            print(f"{name} B200 candidate minus control CTA bound={residency[1] - residency[0]}")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, KeyError, ValueError) as error:
        print(f"Pipeline contract failed: {error}")
        print("PROBE FAIL max_diff=n/a")
