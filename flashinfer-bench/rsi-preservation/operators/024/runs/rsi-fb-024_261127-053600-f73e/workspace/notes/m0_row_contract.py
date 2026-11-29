"""Check D0.3 on the cubins launched through the public RMSNorm entry."""

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import torch

from kernel import _strided_row, run
from leaderboard import sol_error_stats, sol_tolerance


INSN = re.compile(r"/\*([0-9a-f]+)\*/\s*(?:@!?\w+\s+)?([A-Z][\w.]*)\s*([^;]*);")
LOCATION = re.compile(r'//## File "([^"]+)", line (\d+)')
CAPS = {"card": (26, 34, 35), "strided": (46, 53, 51)}
REDUCTION_OPS = (
    ("shfl", 16), ("shfl", 8), ("shfl", 4), ("shfl", 2), ("shfl", 1),
    "partial store", "barrier", "partial load", ("shfl", 2), ("shfl", 1),
    "sum store", "barrier", "sum load",
)


def disassemble(cubin, *options):
    return subprocess.run(
        ["nvdisasm", *options, str(cubin)], check=True, capture_output=True, text=True,
    ).stdout.splitlines()


def load_sources(cubin):
    # Match the original X/W load locations to the scheduled machine instructions.
    source = (ROOT / "kernel.py").read_text().splitlines()
    names = {
        i: operand
        for i, line in enumerate(source, 1)
        for operand, base in (("row", "X"), ("weight", "W"))
        if f"tl.load({base} +" in line
    }
    locations = {}
    location = None
    for line in disassemble(cubin, "-g"):
        match = LOCATION.search(line)
        if match:
            file, number = match.groups()
            location = names.get(int(number)) if Path(file).name == "kernel.py" else None
        insn = INSN.search(line)
        if insn and insn[2].startswith("LDG."):
            assert location, f"Unidentified global load at {insn[1]}"
            locations[int(insn[1], 16)] = location
    return locations


def instructions(cubin):
    columns = {}
    for line in disassemble(cubin, "-lrm", "wide"):
        if "// |" not in line:
            continue
        gpr = line.split("|")[1]
        if "#" in gpr:
            columns = {int(m[0]): m.end() - 1 for m in re.finditer(r"\d+", gpr)}
        insn = INSN.search(line)
        if insn:
            assert columns, "No GPR columns in nvdisasm output"
            live = {reg: gpr[col] for reg, col in columns.items() if gpr[col] in ":^vx"}
            assert len(live) == int(gpr[:min(columns.values())]), f"Invalid GPR count at {insn[1]}"
            yield int(insn[1], 16), insn[2], insn[3].strip().split(", "), live


def registers(operand, words=1):
    match = re.match(r"R(\d+)\b", operand)
    if not match:
        return ()
    start = int(match[1])
    return range(start, start + words)


def check_conversion_retirement(code, i, sources, overwritten, kind):
    for reg in set(sources) - overwritten:
        for pc, op, args, live in code[i + 1:]:
            flag = live.get(reg, " ")
            if flag in " ^":
                break
            if flag in "vx":
                # The scalar path can preserve unused high bits during an
                # in-place permutation before a low-half-only BF16 store.
                assert (
                    kind == "strided" and op == "PRMT" and args[2] == "0x7632"
                    and reg in registers(args[0]) and reg in registers(args[3])
                    and reg not in registers(args[1])
                ), f"FP32 result R{reg} used after narrowing at {pc:#x}"
                break


def verify_cubin(cubin, kind, hidden):
    locations = load_sources(cubin)
    code = list(instructions(cubin))

    def addresses(prefix):
        return [pc for pc, op, _, _ in code if op.startswith(prefix)]

    def span(pcs):
        return f"{pcs[0]:#x}–{pcs[-1]:#x} ({len(pcs)})"

    exchanges, inverse, stores = addresses("SHFL."), addresses("MUFU.RSQ"), addresses("STG.")
    row_loads = [pc for pc in sorted(locations) if locations[pc] == "row"]
    weight_loads = [pc for pc in sorted(locations) if locations[pc] == "weight"]
    rsq, = inverse
    first_exchange = exchanges[0]
    assert set(addresses("LDG.")) == locations.keys()
    assert row_loads[-1] < min(weight_loads[0], first_exchange)
    assert any(first_exchange < pc < exchanges[-1] for pc in weight_loads)
    assert weight_loads[-1] < rsq < stores[0]
    print(f"{kind} issue PCs: row={span(row_loads)}, weight={span(weight_loads)}, "
          f"shuffles={span(exchanges)}, rsqrt={rsq:#x}, stores={span(stores)}")

    slots = {}
    reduction_flow = {}
    expected_flow = shared_flow = squared = 0
    events = []
    peaks = [0, 0, 0]
    peak_sites = [None, None, None]
    statistic = []
    conversions = []
    converted = stored = 0
    lanes = hidden // 128
    other = "address/conversion"
    for i, (pc, op, args, live) in enumerate(code):
        if pc > stores[-1]:
            break
        base = op.split(".")[0]
        assert base not in {"BRA", "CALL", "LDL", "STL"}, f"Unexpected {op} at {pc:#x}"
        dst = {reg for reg, flag in live.items() if flag in "^x"}
        sources = [reg for arg in args[1:] for reg in registers(arg, 2 if ".F32x2" in arg else 1)]
        parents = {slots.get(reg, other) for reg in sources}
        role = other
        flow = 0
        if base == "LDG":
            role = locations[pc]
        elif base == "PRMT":
            # This selector moves the first source's high half to the low half.
            # The following BF16 widening or 16-bit store uses only that half.
            assert args[2] == "0x7632", (pc, args)
            role = slots.get(next(iter(registers(args[1]))), other)
        elif base in {"SHF", "MOV"} or (op == "IMAD.U32" and args[2:] == ["0x10000", "RZ"]):
            data = parents - {other}
            assert len(data) <= 1, f"Mixed data permutation at {pc:#x}"
            role = next(iter(data), other)
        elif base in {"FMUL", "FMUL2"}:
            if pc < first_exchange:
                assert parents == {"row"} and args[1].replace(".reuse", "") == args[2].replace(".reuse", "")
                role = "thread partial"
                squared += len(dst)
                flow = expected_flow + 1
                expected_flow |= flow
            elif pc < rsq:
                assert parents == {"CTA sum"} and math.isclose(float(args[-1]), 1 / hidden)
                assert reduction_flow[sources[0]] == expected_flow
                role = "mean"
            else:
                products = {
                    frozenset(("row", "inverse RMS")): "scaled FP32",
                    frozenset(("scaled FP32", "weight")): "weighted FP32",
                }
                role = products[frozenset(parents)]
        elif base in {"FADD", "FADD2"}:
            if parents == {"mean"}:
                assert math.isclose(float(args[-1]), 1e-6, rel_tol=1e-7)
                role = "mean plus epsilon"
            else:
                assert parents == {"thread partial"}
                role = "thread partial"
                for reg in sources:
                    flow |= reduction_flow[reg]
        elif base == "SHFL":
            src, = registers(args[2])
            assert slots[src] == "thread partial" and reduction_flow[src] == expected_flow
            if pc == first_exchange:
                assert squared == lanes, (squared, lanes)
            expected_flow |= expected_flow + 1
            flow = expected_flow
            events.append(("shfl", int(args[3], 0)))
            role = "thread partial"
        elif base == "STS":
            assert parents == {"thread partial"}
            shared_flow = reduction_flow[sources[0]]
            assert shared_flow == expected_flow
            events.append("partial store" if "partial store" not in events else "sum store")
        elif base == "BAR":
            events.append("barrier")
        elif base == "LDS":
            final_load = "sum store" in events
            role = "CTA sum" if final_load else "thread partial"
            flow = shared_flow
            events.append("sum load" if final_load else "partial load")
        elif op == "MUFU.RSQ":
            assert parents == {"mean plus epsilon"}
            role = "inverse RMS"
        elif op == "F2FP.BF16.F32.PACK_AB":
            assert parents == {"weighted FP32"} and len(sources) == 2
            check_conversion_retirement(code, i, sources, dst, kind)
            role = "packed BF16"
            converted += 2
            conversions.append(pc)
        elif base == "STG":
            assert op in {"STG.E.128", "STG.E.U16"}, (pc, op)
            words = 4 if ".128" in op else 1
            assert all(slots.get(reg) == "packed BF16" for reg in registers(args[1], words))
            stored += 2 * words if words > 1 else 1

        segment = 0 if pc < first_exchange else 1 if pc < rsq else 2
        if len(live) > peaks[segment]:
            peaks[segment] = len(live)
            fragments = {slots.get(reg, other) for reg, flag in live.items() if flag != "^"}
            if dst:
                fragments.add(role)
            peak_sites[segment] = (hex(pc), sorted(fragments))
        if dst:
            slots.update(dict.fromkeys(dst, role))
            reduction_flow.update(dict.fromkeys(dst, flow))
        if role in {"CTA sum", "mean", "mean plus epsilon", "inverse RMS"}:
            statistic.append(hex(pc))

    assert tuple(events) == REDUCTION_OPS, events
    assert converted == stored == lanes, (converted, stored, lanes)
    print(f"{kind} dependency: {squared} squares/thread, two shared exchanges, "
          f"sum/mean/epsilon/rsqrt={'/'.join(statistic)}, "
          f"{converted} weighted values/thread narrowed at {span(conversions)}")
    for label, peak, cap, (pc, fragments) in zip("ABC", peaks, CAPS[kind], peak_sites):
        print(f"{kind} segment {label}: peak live GPR={peak}/{cap} at {pc} fragments={fragments}")
    assert all(peak <= cap for peak, cap in zip(peaks, CAPS[kind])), (peaks, CAPS[kind])


@torch.no_grad()
def verify_launch(kind, batch, hidden, tolerance, scratch, rng):
    tensor = {"dtype": torch.bfloat16, "device": "cuda"}
    x_stride, w_stride, y_stride = (hidden, 1), (1,), (hidden, 1)
    if kind == "strided":
        x_stride, w_stride, y_stride = (2 * hidden + 1, 2), (2,), (3 * hidden + 1, 3)
    x = torch.empty_strided((batch, hidden), x_stride, **tensor)
    w = torch.empty_strided((hidden,), w_stride, **tensor)
    y = torch.empty_strided((batch, hidden), y_stride, **tensor)
    x.copy_(torch.randn(x.shape, device=x.device, generator=rng))
    w.copy_(torch.randn(w.shape, device=w.device, generator=rng))
    y.fill_(float("nan"))

    captures = []
    launch = _strided_row.run

    def capture(*args, **kwargs):
        result = launch(*args, **kwargs)
        captures.append((kwargs["grid"], result))
        return result

    with patch.object(_strided_row, "run", capture):
        run(x, w, y)
        torch.cuda.synchronize()
    (grid, compiled), = captures
    assert grid == (batch,), grid
    assert compiled.metadata.num_warps == 4 and compiled.metadata.num_ctas == 1
    assert compiled.metadata.shared == 16 and compiled.metadata.tmem_size == 0
    assert compiled.n_spills == 0 and 0 < compiled.n_regs <= 255
    print(f"{kind}: {batch=} {hidden=} {x_stride=} {w_stride=} {y_stride=} "
          f"registers={compiled.n_regs} shared={compiled.metadata.shared} spills={compiled.n_spills}")

    a = x.float()
    reference = ((a * torch.rsqrt(a.square().mean(dim=1, keepdim=True) + 1e-6)) * w.float()).bfloat16()
    stats, exceeds = sol_error_stats(y, reference, tolerance)
    assert not exceeds, stats
    print(f"{kind} max_abs={stats['max_abs']} matched={stats['matched_ratio']}")
    cubin = scratch / f"{kind}.cubin"
    cubin.write_bytes(compiled.asm["cubin"])
    verify_cubin(cubin, kind, hidden)
    return stats["max_abs"]


def main():
    problem = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    view = next(g for g in problem["group"] if g["name"] == "wl0")
    batch = view["workload"]["axes"]["batch_size"]
    tolerance = sol_tolerance(view)
    hidden = problem["definition"]["axes"]["hidden_size"]["value"]
    with TemporaryDirectory(dir=ROOT / "notes") as directory:
        scratch = Path(directory)
        with patch.dict(os.environ, {"TRITON_CACHE_DIR": str(scratch / "cache"), "TRITON_DISABLE_LINE_INFO": "0"}):
            rng = torch.Generator(device="cuda").manual_seed(24)
            return max(verify_launch(kind, batch, hidden, tolerance, scratch, rng) for kind in CAPS)


if __name__ == "__main__":
    try:
        difference = main()
    except (AssertionError, IndexError, KeyError, OSError, ValueError, subprocess.SubprocessError) as error:
        traceback.print_exc(file=sys.stdout)
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            print(error.stderr.strip())
        print("PROBE FAIL max_diff=n/a")
        raise SystemExit(1)
    print(f"PROBE PASS max_diff={difference}")
