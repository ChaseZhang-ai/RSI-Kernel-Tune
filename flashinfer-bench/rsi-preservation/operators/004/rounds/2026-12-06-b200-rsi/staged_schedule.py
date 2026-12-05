"""D0.7 replay of the unchanged staged GEMM and an instrumented lead diagnostic."""

import hashlib
import importlib.util
import inspect
import os
from pathlib import Path
import re
import sys
import tempfile

import torch
import triton

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel


def descriptor(tensor, block):
    layout = kernel.gl.NVMMASharedLayout.get_default_for(block, kernel.gl.float16)
    return kernel.GluonDescriptor.from_tensor(tensor, block, layout)


def inputs(m, bk, device):
    rows = torch.arange(m, device=device)
    cols = torch.arange(128, device=device)
    beats = torch.arange(2048 // bk, device=device)
    k = beats * bk + 3
    a_values = 1 + (rows[:, None] * (2 * beats[None, :] + 1) + rows[:, None] // 11 + beats) % 5
    b_values = 1 + (cols[:, None] * (beats[None, :] + 1) + beats) % 4
    a = torch.zeros((m, 2048), dtype=torch.float16, device=device)
    b = torch.zeros((128, 2048), dtype=torch.float16, device=device)
    a[:, k] = a_values.half()
    b[:, k] = b_values.half()
    # Compute the golden through the nonzero K positions using exact CPU integers.
    expected = a_values.cpu() @ b_values.cpu().T
    c = torch.empty((m + 2, 128), dtype=torch.float16, device=device)
    return a, b, c, expected


def error(c, expected):
    actual = c.cpu().float()
    output = (actual[1:-1] - expected).abs().max().item()
    canaries = (actual[[0, -1]] + 17).abs().max().item()
    if not torch.isfinite(actual).all():
        return float("inf")
    return max(output, canaries)


REGISTER = re.compile(r"%(?:rd|r|f|fd|rs|rh|h|p)\d+\b")
DESTINATION = re.compile(r"^(\{[^{}]+\}|%\w+)(?:\s*,|$)")
SIDE_EFFECTS = ("bra", "ret", "exit", "st.", "bar.", "barrier.", "fence.", "membar.",
                "cp.async", "mbarrier.", "tcgen05.")


def ptx_report(ptx):
    """Report role events and control/address liveness in PTX virtual words."""
    roles = {}
    for name in ("_load", "_multiply", "_store"):
        lines, start = inspect.getsourcelines(getattr(kernel, name).fn)
        roles[name] = range(start, start + len(lines))

    instructions = []
    labels = {}
    files = {int(index): Path(path).name for index, path in
             re.findall(r'^\s*\.file\s+(\d+)\s+"([^"]+)"', ptx, re.MULTILINE)}
    source = None
    payload = set()
    events = {name: [] for name in roles}
    for raw in ptx.splitlines():
        line = raw.split("//", 1)[0].strip()
        loc = re.match(r"\.loc\s+(\d+)\s+(\d+)", line)
        if loc:
            source = (int(loc[1]), int(loc[2]))
        if re.fullmatch(r"[\w$]+:", line):
            labels[line[:-1]] = len(instructions)
        match = re.fullmatch(r"(?:(@!?%?\w+)\s+)?([\w.:]+)(?:\s+(.+?))?;", line)
        if match is None or match[2].startswith("."):
            continue
        predicate, op, args = match.groups()
        args = args or ""
        uses = set(REGISTER.findall(args + " " + (predicate or "")))
        dest = DESTINATION.match(args)
        defines = set()
        if dest and (not op.startswith(SIDE_EFFECTS) or op.startswith("tcgen05.ld.")):
            defines = set(REGISTER.findall(dest[1]))
            uses = set(REGISTER.findall(args[dest.end():] + " " + (predicate or "")))
        kills = set() if predicate else defines
        if op.startswith("tcgen05.ld.") or (op.startswith(("cvt.", "mov.", "prmt.", "shfl."))
                                             and uses & payload):
            payload.update(defines)
        instructions.append((op, args, predicate, kills, uses, source))
        if source and files.get(source[0]) == "kernel.py":
            for name, span in roles.items():
                if source[1] in span and op.startswith(("mbarrier.", "cp.async.", "tcgen05.", "st.global")):
                    event = (source[1], op)
                    if event not in events[name]:
                        events[name].append(event)

    def successors(index, op, args, predicate):
        if op.startswith(("ret", "exit")) and not predicate:
            return []
        result = [index + 1]
        if op.startswith("bra.") or op == "bra":
            target = labels.get(args.split(",", 1)[0].strip())
            if target is not None:
                result = result + [target] if predicate else [target]
        elif op.startswith("brx.idx"):
            table = re.search(r"\.branchtargets\s+([^;]+);", ptx)
            if table:
                result += [labels[label.strip()] for label in table[1].split(",")
                           if label.strip() in labels]
        return result

    live = [set() for _ in range(len(instructions) + 1)]
    edges = [successors(i, op, args, predicate)
             for i, (op, args, predicate, _, _, _) in enumerate(instructions)]
    changed = True
    while changed:
        changed = False
        for i in reversed(range(len(instructions))):
            _, _, _, kills, uses, _ = instructions[i]
            current = uses | (set().union(*(live[j] for j in edges[i])) - kills)
            if current != live[i]:
                live[i] = current
                changed = True

    def words(registers):
        return sum(2 if reg.startswith(("%rd", "%fd")) else 1 for reg in registers)

    for name, span in roles.items():
        points = [(words(live[i] - payload), source[1], op)
                  for i, (op, _, _, _, _, source) in enumerate(instructions)
                  if source and files.get(source[0]) == "kernel.py" and source[1] in span]
        print(f"PTX {name} control_virtual_words_peak={max(points, default=None)} events={events[name]}")
    print("PTX data destinations tracked through TMEM loads, conversions and copies. "
          "Virtual liveness excludes local assembly temporaries and precedes physical allocation.")


def trace_entry(directory):
    """Derive diagnostic roles from the seed and add two CTA-zero timestamps."""
    def role_source(name):
        source = inspect.getsource(getattr(kernel, name).fn)
        if not source.startswith("@gluon.jit"):
            source = "@gluon.jit\n" + source
        unpack = "    a, b, c, sa, sb, filled, freed, acc, done, released, M = state"
        return source.replace(unpack, unpack + "\n    c, trace = c")

    def trace_role(name, anchor, index):
        source = role_source(name)
        indent = " " * (len(anchor) - len(anchor.lstrip()))
        timestamp = (
            f"{indent}if gl.program_id(0) == 0:\n"
            f'{indent}    stamp = gl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", '
            f'"=l", [], dtype=gl.int64, is_pure=False, pack=1)\n'
            f"{indent}    gl.store(trace + {index}, stamp)\n"
        )
        if source.count(anchor) != 1:
            raise RuntimeError(f"Trace anchor missing in {name}")
        return source.replace(anchor, timestamp + anchor)

    staged = role_source("_staged").replace(
        "M, STAGES: gl.constexpr", "M, trace, STAGES: gl.constexpr"
    ).replace("args = ((a, b, c,", "args = ((a, b, (c, trace),")
    source = (
        "from kernel import gluon, gl, bw, tma, mbarrier, _barriers, _LIST_WS, _STRIDED_TMEM\n\n"
        + trace_role("_load", "            sequence += 1", "2 * sequence")
        + "\n\n"
        + trace_role("_multiply", "            mbarrier.wait(filled.index(slot), phase)", "2 * sequence + 1")
        + "\n\n"
        + role_source("_store")
        + "\n\n" + staged
    )
    path = Path(directory) / "staged_lead.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("staged_lead", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module._staged


def main():
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    print(f"device={props.name} capability={props.major}.{props.minor} "
          f"triton={triton.__version__} sms={props.multi_processor_count} "
          f"job={os.getenv('SLURM_JOB_ID', 'driver-log')}")
    max_diff = 0.0
    with tempfile.TemporaryDirectory(dir=ROOT / "notes") as directory:
        diagnostic = trace_entry(directory)
        for m in (8828, 16294):
            bm, bk, stages, warps = kernel._STAGED_CONFIGS[m > 9216]
            print(f"seed schedule M={m} supply waits on prior epoch of beat%{stages}; "
                  "multiply waits on prior output-slot epoch, then current fill epoch, "
                  "commits slot release after each MMA, and commits output completion after last MMA; "
                  "store waits on current output epoch, narrows the readout, releases the slot, "
                  "and stores valid rows")
            a, b, c, expected = inputs(m, bk, device)
            args = (descriptor(a, [bm, bk]), descriptor(b, [128, bk]), c[1:-1], m)
            tiles = triton.cdiv(m, bm)
            sm_limit = min(props.multi_processor_count, int(os.getenv("FK_TARGET_SMS") or props.multi_processor_count))
            normal_grid = min(tiles, max(1, sm_limit))
            # CTA zero owns at least three output ordinals, so ordinal two reuses slot zero.
            reuse_grid = triton.cdiv(tiles, 3)
            for label, grid in (("card", normal_grid), ("reuse", reuse_grid)):
                c.fill_(-17)
                image = kernel._staged[(grid,)](*args, stages, num_warps=warps)
                torch.cuda.synchronize(device)
                diff = error(c, expected)
                max_diff = max(max_diff, diff)
                shared = image.metadata.shared
                ring = stages * 2 * bk * (bm + 128)
                stamp = hashlib.sha256(image.asm["cubin"]).hexdigest()[:16]
                print(f"seed M={m} BM={bm} BK={bk} stages={stages} grid={grid} mode={label} "
                      f"cubin={stamp} compiled_warps={image.metadata.num_warps} "
                      f"shared={shared} ring={ring} shared_overhead={shared - ring} "
                      f"registers={getattr(image, 'n_regs', None)} spills={getattr(image, 'n_spills', None)} "
                      f"fp32_readout={4 * bm * 128} fp16_write={2 * bm * 128} "
                      f"fp32_tmem={8 * bm * 128} max_diff={diff}")
                if label == "card":
                    ptx_report(image.asm["ptx"])

            count = triton.cdiv(tiles, reuse_grid) * (2048 // bk)
            trace = torch.zeros((count, 2), dtype=torch.int64, device=device)
            c.fill_(-17)
            diagnostic[(reuse_grid,)](*args, trace, stages, num_warps=warps)
            torch.cuda.synchronize(device)
            max_diff = max(max_diff, error(c, expected))
            issue, wait = trace.cpu().T.tolist()
            if not all(issue) or not all(wait):
                raise RuntimeError(f"Incomplete CTA-zero timestamp sampling for M={m}")
            # A pair counts as ahead only when its second TMA issue precedes wait entry.
            lead = [sum(t < arrival for t in issue[i:i + stages]) for i, arrival in enumerate(wait)]
            print(f"trace M={m} mode=instrumented_reuse ring_capacity={stages} "
                  f"issued_before_initial_wait={lead[0]} max_issued_before_wait={max(lead)} "
                  f"same_beat_issued_before_wait={sum(t < w for t, w in zip(issue, wait))}/{count} "
                  f"future_beat_issued_before_wait={sum(l > 1 for l in lead)}/{count}")
    print(f"PROBE {'PASS' if max_diff == 0.0 else 'FAIL'} max_diff={max_diff}", flush=True)


if __name__ == "__main__":
    main()
