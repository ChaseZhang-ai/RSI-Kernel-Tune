"""Measure the D1.1 baseline on the exact qualified M0 tree."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean, stdev
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from d01_smoke import ROOT, ROWS, SEED_SHA256
from d03_seed_capture import instruction_tables
from sass_tools import parse_sass
from stall_tools import _import_ncu_report, collect_per_pc, load_sass_map, short_stall


# CTA and cluster rendezvous offsets in the qualified B200 native image, from
# job 1796498434. The peers and the full-tile cases use the same specialization
# as their corresponding representative.
RENDEZVOUS = {
    1: (0x0AA0, 0x0AE0),
    2: (0x1930, 0x1A50),
    4: (0x08B0, 0x08E0),
    5: (0x08B0, 0x08E0),
    6: (0x08B0, 0x08E0),
    7: (0x0860, 0x0890),
    **dict.fromkeys(range(10, 17), (0x1180, 0x11E0)),
}
WAIT_REASONS = {"barrier", "membar", "wait", "long_scoreboard", "short_scoreboard",
                "sleeping", "branch_resolving"}
BODY = re.compile(r"^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s*;")


def capture(directory, workloads, repeats):
    sys.path.insert(0, str(ROOT))
    import torch
    import kernel

    device = torch.device("cuda")
    name = torch.cuda.get_device_name(device)
    if "B200" not in name:
        raise RuntimeError(f"D1.1 requires B200, found {name}")
    print(f"D11 device={name} capability={torch.cuda.get_device_capability(device)}",
          flush=True)
    options = {"device": device, "dtype": torch.float16}
    b = torch.randn((256, 7168), **options)
    cases = {
        i: (torch.randn((ROWS[i], 7168), **options), b, torch.empty((ROWS[i], 256), **options))
        for i in workloads
    }

    symbols = {}
    variants = {}
    lowered_name = kernel.nvrtc.nvrtcGetLoweredName
    get_cubin = kernel.nvrtc.nvrtcGetCUBIN
    launch = kernel._native

    def record_symbol(program, expression):
        result = lowered_name(program, expression)
        if int(result[0]) == 0:
            symbols[expression] = bytes(result[1]).rstrip(b"\0").decode()
        return result

    def record_image(program, buffer):
        result = get_cubin(program, buffer)
        if int(result[0]) == 0:
            (directory / "seed.cubin").write_bytes(buffer)
        return result

    def record_variant(a, b, c, variant, *args):
        launch(a, b, c, variant, *args)
        variants[a.shape[0]] = symbols[kernel._VARIANTS[variant].encode()]

    with (
        patch.object(kernel.nvrtc, "nvrtcGetLoweredName", record_symbol),
        patch.object(kernel.nvrtc, "nvrtcGetCUBIN", record_image),
        patch.object(kernel, "_native", record_variant),
    ):
        for case in cases.values():
            kernel.run(*case)
    torch.cuda.synchronize(device)
    (directory / "symbols.json").write_text(json.dumps(variants))

    torch.cuda.profiler.start()
    for i in workloads:
        for _ in range(repeats):
            kernel.run(*cases[i])
        torch.cuda.synchronize(device)
    torch.cuda.profiler.stop()


def instructions(table):
    return {int(match[1], 16): match[2] for line in table.splitlines()
            if (match := BODY.match(line))}


def address_base(code, source, samples):
    # CUPTI may report relocated PCs. Derive the relocation from Nsight's
    # source page and verify the opcode at every sampled address.
    if set(samples) <= code.keys():
        return 0
    local = {int(ins.addr, 16): ins.opcode for ins in parse_sass(
        "\n".join(f"/*{pc:04x}*/ {body}" for pc, body in code.items())).instructions}
    loaded = {int(ins.addr, 16): ins.opcode for ins in parse_sass(
        "\n".join(f"{pc:#x} {body}" for pc, body in source.items())).instructions}
    first = sorted(local)[:10]
    for base in sorted(loaded):
        if all(loaded.get(base + pc) == local[pc] for pc in first) and all(
            p in loaded and loaded[p] == local.get(p - base) for p in samples
        ):
            return base
    raise RuntimeError(f"could not join {len(samples)} sampled PCs to qualified SASS "
                       f"({len(loaded)} source instructions)")


def wait_groups(code, workload):
    cta, cluster = RENDEZVOUS[workload]
    if "BAR" not in code.get(cta, "") or not re.search(r"WAIT|BAR", code.get(cluster, "")):
        raise RuntimeError(f"wl{workload}: qualified rendezvous offsets did not match")

    phase_checks = [pc for pc, body in code.items() if "PHASECHK" in body]
    if not phase_checks:
        raise RuntimeError(f"wl{workload}: no receive phase checks in SASS")
    retry_branches = set()
    for pc in phase_checks:
        # The phase check writes a predicate. The dependent branch is part of
        # polling, including the branch into an out-of-line retry block.
        predicate = re.search(r"PHASECHK\S*\s+(U?P\d+),", code[pc])
        if predicate:
            for offset in (16, 32, 48):
                if re.match(rf"@!?{predicate[1]}\s+BRA\b", code.get(pc + offset, "")):
                    retry_branches.add(pc + offset)
                    break
    return {
        "cta_shared_partial_deposit": {cta},
        "cluster_rank_arrival": {cluster},
        "receive_expected_bytes": set(phase_checks) | retry_branches,
    }


def summarize(workload, actions, code, source):
    per_launch = [collect_per_pc(action) for action in actions]
    samples = set().union(*(set(launch) for launch in per_launch))
    base = address_base(code, source, samples)
    groups = wait_groups(code, workload)
    total = sum(sum(reasons.values()) for launch in per_launch for reasons in launch.values())
    print(f"D11-SCOPE wl{workload} M={ROWS[workload]} launches={len(actions)} "
          f"stall_samples={total} pc_base={base:#x}")

    rankings = []
    for dependency, pcs in groups.items():
        rates = [
            sum(value for pc in pcs for metric, value in launch.get(base + pc, {}).items()
                if short_stall(metric) in WAIT_REASONS)
            for launch in per_launch
        ]
        rankings.append((sum(rates), dependency, pcs, rates))
    for count, dependency, pcs, rates in sorted(rankings, reverse=True):
        print(f"D11-WAIT {dependency} samples={count} per_launch={mean(rates):.2f} "
              f"launch_sd={stdev(rates):.2f} "
              f"first_half={mean(rates[:len(rates)//2]):.2f} "
              f"second_half={mean(rates[len(rates)//2:]):.2f} "
              f"instructions={[f'{pc:04x}:{code[pc]}' for pc in sorted(pcs)]}")

    # Keep the leading PCs outside named rendezvous as well, so an operand
    # scoreboard dependency is visible and is not mistaken for a barrier.
    combined = defaultdict(Counter)
    for launch in per_launch:
        for pc, reasons in launch.items():
            combined[pc - base].update({short_stall(metric): value
                                        for metric, value in reasons.items()})
    for pc, reasons in sorted(combined.items(), key=lambda row: -row[1].total())[:8]:
        print(f"D11-PC {pc:04x} per_launch={reasons.total()/len(actions):.2f} "
              f"{dict(reasons)} {code[pc]}")
    return total, sum(row[0] for row in rankings)


def profile(directory, workloads, repeats):
    report_base = directory / "waits"
    result = subprocess.run(
        ["ncu", "--profile-from-start", "off", "--clock-control", "base",
         "--cache-control", "all", "--section", "SourceCounters",
         "--launch-count", str(len(workloads) * repeats), "-f", "-o", str(report_base),
         sys.executable, str(Path(__file__).resolve()), "--capture", str(directory),
         str(repeats), *map(str, workloads)],
        cwd=ROOT, capture_output=True, text=True,
    )
    if result.returncode:
        print(result.stdout[-3000:] + result.stderr[-3000:], flush=True)
        result.check_returncode()
    report_path = next(directory.glob("waits.ncu-rep*"))
    renderer = directory / "sass.csv"
    with renderer.open("w") as output:
        subprocess.run(
            ["ncu", "--import", str(report_path), "--page", "source",
             "--print-source", "sass", "--csv"], stdout=output, check=True,
        )
    source, error = load_sass_map(report_path, renderer)
    if error:
        print(f"D11 source_page={error}", flush=True)
    ncu_report = _import_ncu_report()
    if ncu_report is None:
        raise RuntimeError("Nsight Compute report reader is unavailable")
    report = ncu_report.load_report(str(report_path))
    scope = report.range_by_idx(0)
    if scope.num_actions() != len(workloads) * repeats:
        raise RuntimeError(f"unexpected NCU launch count {scope.num_actions()}")

    image = directory / "seed.cubin"
    binary = sha256(image.read_bytes()).hexdigest()
    symbols = json.loads((directory / "symbols.json").read_text())
    tables = instruction_tables(image)
    sparse = []
    observed_names = {}
    for group, i in enumerate(workloads):
        symbol = symbols[str(ROWS[i])]
        actions = [scope.action_by_idx(group * repeats + n) for n in range(repeats)]
        names = {action.name() for action in actions}
        if len(names) != 1 or not all("gemm_cluster" in name for name in names):
            raise RuntimeError(f"wl{i}: unexpected profiled symbols {names}")
        name = next(iter(names))
        if observed_names.setdefault(name, symbol) != symbol:
            raise RuntimeError(f"wl{i}: NCU symbol {name} maps to multiple variants")
        print(f"D11-BINARY wl{i} image={binary} symbol={symbol} ncu={name}")
        total, waits = summarize(i, actions, instructions(tables[symbol]), source)
        if total < 500 or waits < 30:
            sparse.append(i)
    return sparse


def main():
    if sha256((ROOT / "kernel.py").read_bytes()).hexdigest() != SEED_SHA256:
        raise RuntimeError("kernel.py differs from the M0 gate image source")
    if sys.argv[1:2] == ["--capture"]:
        capture(Path(sys.argv[2]), tuple(map(int, sys.argv[4:])), int(sys.argv[3]))
        return
    print(f"D11 source_sha256={SEED_SHA256}", flush=True)
    with TemporaryDirectory(prefix=".d11-", dir=ROOT) as directory:
        root = Path(directory)
        primary = root / "primary"
        primary.mkdir()
        sparse = profile(primary, tuple(RENDEZVOUS), 12)
        if sparse:
            retry = root / "retry"
            retry.mkdir()
            sparse = profile(retry, sparse, 24)
    if sparse:
        print(f"D11 wait sampling still sparse for {[f'wl{i}' for i in sparse]}", flush=True)
    print(f"PROBE {'FAIL' if sparse else 'PASS'} max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
