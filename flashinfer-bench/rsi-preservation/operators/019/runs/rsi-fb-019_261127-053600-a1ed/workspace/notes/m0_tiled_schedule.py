"""Inspect the real-shape MLA launches and their compiled tile schedules."""

from contextlib import ExitStack
import inspect
import math
import os
import re
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ["TRITON_DISABLE_LINE_INFO"] = "0"

from m0_smoke import CASES, ROLE, ROOT, collect_launch, kernel, leaderboard, torch


# (query/head rows, keys), followed by the milestone's segment caps in bytes.
TILES = {
    "wl2": (16, 32, (57088, 58112, 54016)),
    "wl0": (16, 64, (94976, 97024, 88832)),
    "wl3": (16, 128, (170752, 174848, 158464)),
    "wl16": (16, 32, (57088, 58112, 54016)),
    "wl25": (32, 32, (76800, 82944, 111616, 39936)),
}
CASES = {**CASES, "wl2": ((17, 1, 19), ("_prefill",)), "wl3": ((52, 4, 67), ("_prefill",))}
SSA = r"%[\w.]+"
DEFINITION = re.compile(rf"^\s*({SSA})(?::\d+)? = (.*)")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def definitions(lines):
    return dict(match.groups() for line in lines if (match := DEFINITION.match(line)))


def uses(op):
    return re.findall(SSA, op.split(" loc(", 1)[0])


def ancestors(value, defs):
    found = set()
    pending = [value]
    while pending:
        item = pending.pop()
        if item not in found:
            found.add(item)
            pending.extend(uses(defs.get(item, "")))
    return found


def connected(value, defs, prefix):
    return {ref for ref in ancestors(value, defs) if defs.get(ref, "").startswith(prefix)}


def check_packed_ir(pre, header, body, after, defs, n):
    induction, stop, step = re.search(
        rf"scf.for ({SSA}) = {SSA} to ({SSA}) step ({SSA})", header
    ).groups()
    carried = re.findall(rf"({SSA}) = ({SSA})", header.split("iter_args(", 1)[1].split(")", 1)[0])
    yielded = uses(next(line for line in body if "scf.yield " in line).split(" : ", 1)[0])
    waits = [name for name, op in definitions(body).items() if op.startswith("ttg.async_wait ")]
    require(len(waits) == 1, "expected one tile-entry wait")
    wait = waits[0]
    tokens = uses(defs[wait])
    require(len(tokens) == 2 and "{num = 0 : i32}" in defs[wait], "tile-entry wait must drain both copy groups")
    end_waits = [line for line in after if "ttg.async_wait" in line]
    require(len(end_waits) == 1 and "ttg.async_wait {num = 0 : i32}" in end_waits[0],
            "expected a full post-loop drain")
    require(after.index(end_waits[0]) < next(i for i, line in enumerate(after) if "ttg.local_dealloc" in line),
            "drain must precede shared-slot release")
    before, loop = definitions(pre), definitions(body)
    seen_slots = {}
    for token, width in zip(tokens, (512, 64)):
        slot = []
        for defs_at_issue, group in (
            (before, dict(carried)[token]),
            (loop, yielded[[inner for inner, _ in carried].index(token)]),
        ):
            commit = defs_at_issue[group]
            require(commit.startswith("ttg.async_commit_group tokens "), f"missing commit for {token}")
            copy = defs_at_issue[uses(commit)[0]]
            require(copy.startswith("ttg.async_copy_global_to_local ") and " mask " in copy,
                    f"missing guarded copy for {group}")
            ptr, dst, mask, *_ = uses(copy)
            shared = uses(defs[dst])[0]
            slot.append(shared)
            require(f"memdesc<1x{n}x{width}xbf16," in defs[shared], f"unexpected slot for {group}")
            pages = connected(ptr, defs, "tt.load ")
            pages = {p for p in pages if "%Page" in ancestors(p, defs)}
            require(pages and pages <= defs_at_issue.keys(), f"copy {group} lacks same-stage page gather")
            prologue = defs_at_issue is before
            if not prologue:
                require(any(defs.get(ref, "").startswith(f"arith.addi {induction}, {step} ")
                            for ref in ancestors(ptr, defs)), f"{group} does not address the next tile")

            def guarded(op):
                if prologue:
                    return op.startswith(f"arith.cmpi sgt, {stop}, ")
                return op.startswith(f"arith.cmpi slt, {induction}, ") and defs.get(
                    uses(op)[1], "").startswith(f"arith.subi {stop}, {step} ")

            for predicate in [mask, *(uses(defs[page])[1] for page in pages)]:
                require(any(guarded(defs.get(ref, "")) for ref in ancestors(predicate, defs)),
                        f"missing trip guard for {group}")
        require(slot[0] == slot[1], f"prologue and back-edge groups use different slots for {token}")
        seen_slots[width] = slot[0]
    require(seen_slots[512] != seen_slots[64], "compressed and positional copies share the same slot")
    return wait, seen_slots


def check_ir(ir, m, n, packed):
    lines = ir.splitlines()
    loop_at = next(i for i, line in enumerate(lines) if " = scf.for " in line)
    indent = len(lines[loop_at]) - len(lines[loop_at].lstrip())
    end_at = next(i for i in range(loop_at + 1, len(lines))
                  if lines[i].startswith(" " * indent + "}"))
    pre, body, after = lines[:loop_at], lines[loop_at + 1:end_at], lines[end_at + 1:]
    defs, loop = definitions(lines), definitions(body)
    qk, qr, value = [name for name, op in loop.items() if op.startswith("tt.dot ")]
    q, ck = uses(loop[qk])[:2]
    r, kp = uses(loop[qr])[:2]
    prob, values, rescaled_acc = uses(loop[value])[:3]
    matrix = f"tensor<{m}x{n}x"
    for op, row, col in ((qk, m, n), (qr, m, n), (value, m, 512)):
        require(f"-> tensor<{row}x{col}xf32," in loop[op] and loop[op].count("xbf16,") == 2,
                f"{op} must be BF16 dot with FP32 result")
    require(qk in ancestors(qr, defs), "two score dots do not feed the same score chain")
    for operand, arg, width in ((q, "%Q", 512), (r, "%R", 64)):
        loads = connected(operand, defs, "tt.load ")
        require(any(load not in loop and arg in ancestors(load, defs)
                    and f"tensor<{m}x{width}x!tt.ptr<bf16>," in defs[load] for load in loads),
                f"missing resident query tile for {arg}")
    require(loop[rescaled_acc].startswith("arith.mulf ") and
            f"tensor<{m}x512xf32," in loop[rescaled_acc] and
            value in uses(next(line for line in body if "scf.yield " in line)),
            "FP32 value state must be rescaled and carried")
    conversions = connected(prob, defs, "arith.truncf ")
    require(len(conversions) == 1, "missing unique BF16 probability conversion")
    conversion = next(iter(conversions))
    p32 = uses(loop[conversion])[0]
    require(loop[p32].startswith("math.exp2 ") and qr in ancestors(p32, defs) and
            f"to {matrix}bf16," in loop[conversion], "probabilities must come from the current score")
    p_users = [op for op in loop.values() if p32 in uses(op)]
    require(len(p_users) == 2 and p_users[0].startswith('"tt.reduce"') and
            p_users[1] == loop[conversion], "FP32 probabilities must end at conversion after row reduction")
    for name, op in loop.items():
        if op.startswith("ttg.local_alloc ") and matrix + "bf16" in op:
            require(name in ancestors(prob, defs), "extra probability staging allocation")

    if packed:
        wait, slots = check_packed_ir(pre, lines[loop_at], body, after, defs, n)
        for operand, width in ((ck, 512), (kp, 64), (values, 512)):
            lineage = ancestors(operand, defs)
            require({wait, slots[width]} <= lineage, f"{operand} must read the waited {width}-wide slot")
        require(list(loop).index(wait) < list(loop).index(qk), "wait must precede score")
    else:
        require("ttg.async_" not in ir, "unexpected async copy in one-stage tiled path")
        gathered = {}
        for operand, cache, width in ((ck, "%C", 512), (kp, "%E", 64)):
            loads = connected(operand, defs, "tt.load ")
            cache_load = next(load for load in loads if f"tensor<{n}x{width}x!tt.ptr<bf16>," in defs[load])
            deps = ancestors(cache_load, defs)
            pages = {page for page in connected(cache_load, defs, "tt.load ") - {cache_load}
                     if "%Page" in ancestors(page, defs)}
            require(cache in deps and cache_load in loop and pages and pages <= loop.keys(),
                    f"{cache} gather must depend on this tile's page load")
            gathered[width] = cache_load
        require(gathered[512] in ancestors(values, defs), "value dot must reuse the compressed score tile")

    # Count materialized score-derived FP32 tiles, excluding the two dot outputs
    # and broadcasts of row/scalar state. Layout views alias their operand.
    fp32_live = []
    for i, (name, op) in enumerate(loop.items()):
        if (" " + matrix + "f32," not in op or op.startswith(
                ("tt.dot ", "tt.broadcast ", "tt.splat ", "arith.truncf ", "arith.cmp", '"tt.reduce"'))):
            continue
        last = max((j for j, user in enumerate(loop.values()) if name in uses(user)), default=i)
        if last > i:
            fp32_live.append((i, last))
    peak = max(sum(start <= i <= end for start, end in fp32_live) for i in range(len(loop)))
    require(0 < peak <= 2, f"expected at most two transient FP32 tiles, observed {peak}")
    return peak


def check_sass(sass, packed):
    source, first = inspect.getsourcelines(kernel._prefill.fn)
    source_lines = {
        label: next(i for i, line in enumerate(source, first) if fragment in line)
        for label, fragment in {
            "page": "page = tl.load", "content": "ck = tl.load", "position": "kp = tl.load",
            "qk": "qk = tl.dot", "qr": "qr = tl.dot", "value": "acc = tl.dot",
        }.items()
    }
    instructions, labels, pending = [], {}, []
    line_no = None
    for line in sass.splitlines():
        if match := re.search(r'File "[^"]*kernel.py", line (\d+)', line):
            line_no = int(match[1])
        elif match := re.fullmatch(r"(\.L_\w+):", line.strip()):
            pending.append(match[1])
        elif match := re.match(r"\s*/\*([0-9a-f]+)\*/\s+(?:@!?\w+\s+)?([A-Z][.A-Z0-9]*)\s*(.*)", line):
            pc, op, operands = match.groups()
            address = int(pc, 16)
            labels.update((label, address) for label in pending)
            pending.clear()
            instructions.append((address, op, operands, line_no))

    def addresses(op, label=None):
        return [pc for pc, mnemonic, _, src in instructions
                if mnemonic.split(".")[0] == op and (label is None or src == source_lines[label])]

    qk, qr, value = (addresses("HMMA", role) for role in ("qk", "qr", "value"))
    require(qk and qr and value and max(qk + qr) < min(value), "missing ordered score and value warp MMA")
    barriers = addresses("BAR")
    require(any(max(qk + qr) < addr < min(value) for addr in barriers),
            "missing CTA rendezvous before probability/value consumption")
    if not packed:
        page, ck, kp = (addresses("LDG", role) for role in ("page", "content", "position"))
        require(page and ck and kp and min(page) < min(ck + kp) and
                max(ck) < min(qk) and max(kp) < min(qr),
                "paged gathers must precede their consuming warp MMAs")
        require(not addresses("LDGSTS") and not addresses("DEPBAR"), "unexpected async supply")
        return "page(t) -> K/V(t) -> score(t) -> probability(t) -> value(t)"

    waits = [pc for pc, op, operands, _ in instructions
             if op == "DEPBAR.LE" and re.match(r"SB0,\s*0x0\b", operands)]
    require(len(waits) == 2, f"expected a depth-zero consumer wait and drain, observed {waits}")
    wait, drain = waits
    require(wait < min(qk + qr) and any(wait < addr < min(qk + qr) for addr in barriers),
            "consumer wait/rendezvous must precede score")
    commits = addresses("LDGDEPBAR")
    require(len(commits) == 4 and commits[1] < wait < commits[2] < commits[3] < max(value) < drain,
            "two prewarm and two overlapping next-tile commits required")
    copies = addresses("LDGSTS")
    for a, b in ((0, commits[0]), (commits[0], commits[1]), (wait, commits[2]), (commits[2], commits[3])):
        require(any(a < pc < b for pc in copies), "missing async copies before one of the commits")
    next_copies = [pc for pc in copies if pc > wait]
    slot_reads = [pc for pc in addresses("LDSM", "content") + addresses("LDSM", "position")
                  if wait < pc < max(value)]
    reuse_fences = [pc for pc in barriers if slot_reads and max(slot_reads) < pc < min(next_copies)]
    require(slot_reads and min(value) < min(next_copies) and reuse_fences,
            "next-tile overwrite must follow last current-slot read and its reuse fence")
    branches = [(pc, labels.get(match[1], -1)) for pc, op, args, _ in instructions
                if op.split(".")[0] == "BRA" and (match := re.search(r"\((\.L_\w+)\)", args))]
    require(any(max(value) < pc < drain and dst == wait for pc, dst in branches),
            "loop back-edge does not target the consumer wait")
    require(any(commits[1] < pc < wait and max(value) < dst <= drain for pc, dst in branches),
            "zero-trip branch does not reach the drain")
    return (f"commit(0)={commits[:2]} -> wait(t)={wait:#x} -> score(t); "
            f"value(t)=[{min(value):#x},{max(value):#x}], last slot read={max(slot_reads):#x}, "
            f"reuse fence={reuse_fences[-1]:#x}, first copy(t+1)={min(next_copies):#x}, "
            f"commits(t+1)={commits[2:]}, drain={drain:#x}")


def check_resources(workload, compiled, cubin):
    meta = compiled.metadata
    registers, spills = compiled.n_regs, compiled.n_spills
    columns = getattr(meta, "tmem_size", 0) or 0
    usage = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(cubin)], text=True)
    static = max(map(int, re.findall(r"\bSHARED:(\d+)", usage)), default=0)
    shared = meta.shared + static
    threads = 32 * meta.num_warps
    aligned_regs = math.ceil(registers / 8) * 8 * threads
    occupancy = min(32, 64 // meta.num_warps, 2048 // threads,
                    65536 // max(aligned_regs, 1), 228 * 1024 // max(shared, 1),
                    512 // max(columns, 1))
    print(f"{workload} {compiled.name} smem_dynamic_B={meta.shared} smem_static_B={static} "
          f"regs/thread={registers} spills={spills} tmem_cols={columns} warps={meta.num_warps} "
          f"resident_CTA_upper_bound={occupancy}", flush=True)
    require(meta.num_warps == 4 and shared <= 227 * 1024 and registers <= 255 and
            0 <= columns <= 512 and occupancy > 0, "compiled resource bounds exceeded")


def check_tile(workload, ir, sass):
    m, n, caps = TILES[workload]
    packed = workload == "wl25"
    peak = check_ir(ir, m, n, packed)
    print(f"{workload} tile=({m},{n}) static_issue {check_sass(sass, packed)}", flush=True)
    q, kv, v = 2 * m * (512 + 64), 2 * n * (512 + 64), 2 * n * 512
    indexes = 4 * (12 * m + 4 * n) + m * n
    segments = [
        ("supply", "query,compressed_KV,positional_K,row/index", q + kv + indexes),
        ("conversion", f"query,compressed_KV,row/index,{peak}xFP32_tile,BF16_probability",
         q + v + indexes + (4 * peak + 2) * m * n),
        ("value", "query,compressed_KV,row/index,BF16_probability", q + v + indexes + 2 * m * n),
    ]
    if packed:
        stage, families, size = segments[-1]
        segments[-1] = stage, families + ",pending_KV", size + kv
        segments.append(("drain", "pending_KV,row/index", kv + indexes))
    for (stage, families, size), cap in zip(segments, caps):
        print(f"{workload} {stage} logical_B={size} cap_B={cap} fragments={families}", flush=True)
        require(size <= cap, f"{stage} fragment cap exceeded")


def launch_case(workload, view, expected_shape, expected_roles, scratch):
    axes = view["workload"]["axes"]
    shape = axes["total_q"], axes["len_indptr"] - 1, axes["num_kv_indices"]
    require(shape == expected_shape, f"card shape {shape} != {expected_shape}")
    args = (*leaderboard.gen_inputs(view, "cuda"), *leaderboard.allocate_outputs(view, "cuda"))
    launches = []
    with ExitStack() as stack:
        for name in ("_direct", "_prefill", "_merge"):
            jit = getattr(kernel, name)
            stack.enter_context(patch.object(jit, "run", collect_launch(jit.run, launches)))
        kernel.run(*args)
        torch.cuda.synchronize()
    events = leaderboard._profile(lambda: kernel.run(*args))
    roles = tuple(match.group() if (match := ROLE.search(name)) else name for name, _, _ in events)
    print(f"{workload} launches={len(roles)} roles={roles} expected={expected_roles}", flush=True)
    require(roles == expected_roles and tuple(k.name for k in launches) == expected_roles,
            "ordered launch roles differ")
    for compiled in launches:
        cubin = scratch / f"{workload}{compiled.name}.cubin"
        cubin.write_bytes(compiled.asm["cubin"])
        check_resources(workload, compiled, cubin)
        if compiled.name == "_prefill":
            sass = subprocess.check_output(["nvdisasm", "-c", "-g", str(cubin)], text=True)
            check_tile(workload, compiled.asm["ttgir"], sass)


def main():
    leaderboard._apply_b200_memory_cap()
    views = {v["_wl_name"]: v for v in leaderboard.workload_views(leaderboard.load_problem())}
    with TemporaryDirectory(prefix=".m0-tiled-", dir=ROOT) as directory:
        for workload, (shape, roles) in CASES.items():
            try:
                launch_case(workload, views[workload], shape, roles, ROOT / directory)
            except (ValueError, KeyError, IndexError, AttributeError, OSError,
                    StopIteration, subprocess.CalledProcessError) as exc:
                print(f"{workload} {type(exc).__name__}: {exc}", flush=True)
                print(f"PROBE FAIL max_diff=n/a workload={workload}", flush=True)
            else:
                print(f"PROBE PASS max_diff=n/a workload={workload}", flush=True)


if __name__ == "__main__":
    main()
