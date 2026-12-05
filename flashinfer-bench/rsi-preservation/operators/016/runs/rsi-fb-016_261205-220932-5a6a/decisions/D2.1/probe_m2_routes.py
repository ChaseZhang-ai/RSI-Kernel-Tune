"""Measure the retained dispatch at both stage depths and inspect its launch artifacts."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import statistics
from tempfile import TemporaryDirectory

from probe_m1_stages import smoke
from probe_m0_routes import ROOT, disassemble
from sass_tools import parse_sass

import torch
import triton

import kernel
from leaderboard import (
    SUITE_SOL, _Shifted, _flush_buffer, _protocol, _reset_persisting_l2,
    allocate_outputs, clock_state, gen_inputs, load_problem, time_cupti_spans,
    workload_views,
)

CONTROL = "d1659b8fe9791e9fdc7e01d370b895a53db65be2"
RETAINED = "e85a74fc5fbaab104bc9ab08f3a6aafda8a86260"
RETAINED_SOURCE = "ccc682421c001ef3180e2a9c5ac3f7654eba9088e80dd4770a09cea2e14b746e"
BUCKET = 4096


def synthetic(q_lengths, k_lengths, device):
    def offsets(lengths):
        values = [0]
        for length in lengths:
            values.append(values[-1] + length)
        return torch.tensor(values, dtype=torch.int32, device=device)

    nq, nk = sum(q_lengths), sum(k_lengths)
    q = torch.randn((nq, 32, 128), device=device, dtype=torch.bfloat16)
    k = torch.randn((nk, 4, 128), device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    args = [q, k, v, offsets(q_lengths), offsets(k_lengths), 128 ** -0.5]
    args.extend((torch.empty_like(q), torch.empty((nq, 32), device=device, dtype=torch.float32)))
    return args


def timed_spans(launch, args, device, protocol, flush_buffer):
    pool = _Shifted(args, protocol["warmup"] + protocol["iters"] + 1, protocol["seed"])

    def flush():
        _reset_persisting_l2()
        flush_buffer.zero_()

    values = time_cupti_spans(
        lambda args: launch(*args), pool.next, flush, warmup=protocol["warmup"],
        iters=protocol["iters"], include_memory=True,
    )
    assert len(values) == protocol["iters"] and all(math.isfinite(x) and x > 0 for x in values)
    return [round(x * 1e6) for x in values]


def route(args):
    q, k, v, qo, ko, _, o, lse = args
    nq, nk, batch = q.shape[0], k.shape[0], qo.numel() - 1
    eligible = nq >= 512 and nk > 0 and kernel._descriptor_eligible(q, k, v, qo, ko, o, lse)
    bucket = BUCKET if nq >= BUCKET else 512 if nq >= 512 else 0
    if eligible:
        return "_gluon_long", "UTCHMMA", bucket
    if nq == nk == batch == 1:
        return "_one_key", "none", None
    if batch == 1 and nq <= 64 and 0 < nk <= 8:
        return "_tiny", "none", kernel._TINY_KEY_TILE[nk]
    if batch == 1 and nq <= 64 and 0 < nk <= 64:
        return "_single_sequence", "HMMA", max(16, triton.next_power_of_2(nk))
    return "_packed", ("UTCHMMA" if bucket else "HMMA"), bucket


def inspect(compiled, scratch, digest):
    ops = Counter(inst.opcode for inst in parse_sass(disassemble(compiled, scratch)).instructions)
    assert ops, compiled.name
    groups = Counter()
    for op, count in ops.items():
        groups[op.split(".", 1)[0]] += count
    families = groups.keys() & {"HMMA", "HGMMA", "IMMA", "DMMA", "UTCHMMA"}
    assert len(families) <= 1, families
    family = next(iter(families), "none")
    if family == "HMMA":
        assert {"STS", "LDSM", "STSM", "LDS"} <= groups.keys(), groups
    elif family == "UTCHMMA":
        supply = "UTMALDG" if compiled.name == "_gluon_long" else "LDGSTS"
        assert {supply, "LDTM", "STTM"} <= groups.keys(), groups

    metrics = {op: count for op, count in ops.items() if op.split(".", 1)[0] in {
        "HMMA", "UTCHMMA", "STS", "LDSM", "STSM", "LDS", "LDGSTS", "UTMALDG",
        "LDTM", "STTM", "SHFL", "MUFU", "FFMA", "FMUL", "FADD",
    }}
    print(f"artifact {digest} {family} static_sass={json.dumps(metrics, separators=(',', ':'))}", flush=True)
    return family, ops


def measure_case(label, args, device, protocol, flush_buffer, scratch, binaries, config, strided=False):
    if strided:
        q = args[0]
        padded = torch.empty((q.shape[0], q.shape[1] + 1, q.shape[2]), device=device, dtype=q.dtype)
        padded[:, :-1].copy_(q)
        args[0] = padded

    def views(args):
        return [args[0][:, :-1], *args[1:]] if strided else args

    def launch(*args):
        kernel.run(*views(args))

    actual = views(args)
    q, k, _, qo, _, _, _, _ = actual
    nq, nk, batch = q.shape[0], k.shape[0], qo.numel() - 1
    expected, family, bucket = route(actual)
    seed_config = (*config[:2], 3, *config[3:])
    readings = {}
    for label_tree, tree, packed_config in (("M0", CONTROL, seed_config), ("M1", RETAINED, config)):
        kernel._PACKED_CONFIGS[BUCKET] = packed_config
        compiled, grid = smoke(actual)
        assert compiled.name == expected, (label, compiled.name, expected)
        metadata = compiled.metadata
        if expected == "_packed":
            assert metadata.num_stages == kernel._PACKED_CONFIGS[bucket][2], metadata
        digest = hashlib.sha256(compiled.asm["cubin"]).hexdigest()[:16]
        if digest not in binaries:
            binaries[digest] = inspect(compiled, scratch, digest)
        actual_family, ops = binaries[digest]
        assert actual_family == family, (label, actual_family, family)
        samples = timed_spans(launch, args, device, protocol, flush_buffer)
        readings[label_tree] = statistics.median(samples)
        print(f"{label} {label_tree} tree={tree[:12]} route={expected}/{family}/{bucket} "
              f"nq/nk/batch={nq}/{nk}/{batch} strided_q={strided} cubin={digest} "
              f"grid={grid} stages={metadata.num_stages} warps={metadata.num_warps} "
              f"regs={compiled.n_regs} shared_B={metadata.shared} "
              f"tmem_columns={getattr(metadata, 'tmem_size', None)} "
              f"median_ns={readings[label_tree]:g} samples_ns={','.join(map(str, samples))}", flush=True)
        if expected == "_tiny" and label_tree == "M1":
            visible = [max(0, min(nk, row + 1 + nk - nq)) for row in range(nq)]
            exp2 = ops["MUFU.EX2"]
            reciprocal = sum(count for op, count in ops.items() if op.startswith("MUFU.RCP"))
            print(f"tiny_work {label} cubin={digest} key_tile={bucket} visible={visible} "
                  f"singleton_ctas={32 * visible.count(1)} total_ctas={32 * nq} "
                  f"padded_dot_rows_per_head={nq * bucket - sum(visible)} "
                  f"static_exp2={exp2} static_rcp={reciprocal}", flush=True)
    return expected, readings


def main():
    device = torch.device("cuda")
    gpu, clocks = torch.cuda.get_device_name(device), clock_state()
    assert "B200" in gpu and clocks.startswith("locked sm=1500 mem=3996 (read "), (gpu, clocks)
    source = hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest()
    assert source == RETAINED_SOURCE, source
    cap = kernel._HAS_TMEM_COL_STRIDE
    props = torch.cuda.get_device_properties(device)
    print(f"host={socket.gethostname()} job={os.getenv('SLURM_JOB_ID', 'driver-probe')} "
          f"gpu={gpu} clocks={clocks} triton={triton.__version__} source_sha256={source} "
          f"col_stride={cap} shared_per_sm_B={getattr(props, 'shared_memory_per_multiprocessor', None)} "
          f"cupti_kernel_span M0=recreated_by_restoring_seed_stage", flush=True)
    if not cap:
        print("_gluon_long N/A: installed TensorMemoryLayout has no supported col_stride keyword", flush=True)
    assert smoke(synthetic((0,), (1,), device)) is None
    print("empty_q N/A: no kernel launch", flush=True)

    problem = load_problem()
    assert problem["suite"] == SUITE_SOL
    protocol = _protocol(problem)
    flush_buffer = _flush_buffer(device)
    card_cases = workload_views(problem)
    supplemental = (
        ("tiny-1", (2,), (1,)), ("tiny-2", (4,), (2,)), ("tiny-4", (7,), (3,)),
        ("tiny-8", (9,), (8,)), ("short-16", (13,), (11,)), ("short-32", (26,), (21,)),
        ("packed-low-single", (79,), (83,)),
        ("packed-middle-single", (523,), (541,)),
        ("packed-high-single", (4101,), (4179,)),
    )
    config = kernel._PACKED_CONFIGS[BUCKET]
    assert config[2] == 2
    binaries = {}
    card_readings = []
    with TemporaryDirectory(prefix=".m2-route-", dir=ROOT) as directory:
        common = (device, protocol, flush_buffer, Path(directory), binaries, config)
        try:
            for case in card_cases:
                args = [*gen_inputs(case, device), *allocate_outputs(case, device)]
                expected, readings = measure_case(case["_wl_name"], args, *common)
                card_readings.append((case["_wl_name"], expected, readings))
                if cap and args[0].shape[0] >= 512:
                    measure_case(case["_wl_name"] + "-packed-strided", args, *common, strided=True)
            for name, q_lengths, k_lengths in supplemental:
                args = synthetic(q_lengths, k_lengths, device)
                measure_case(name, args, *common, strided=cap and sum(q_lengths) >= 512)
        finally:
            kernel._PACKED_CONFIGS[BUCKET] = config

    for label, expected, readings in card_readings:
        print(f"card {label} {expected} M0_ns={readings['M0']:g} M1_ns={readings['M1']:g}")
    print("card_geomean_ns " + " ".join(
        f"{tree}={statistics.geometric_mean(row[2][tree] for row in card_readings):.2f}"
        for tree in ("M0", "M1")
    ))
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        print(f"M2 route baseline check failed: {error}")
        print("PROBE FAIL max_diff=n/a")
