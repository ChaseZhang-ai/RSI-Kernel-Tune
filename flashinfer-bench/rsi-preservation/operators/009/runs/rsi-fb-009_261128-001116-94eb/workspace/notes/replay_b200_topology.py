"""D0.2: source-matched B200 artifacts and synchronized local replay."""

from collections import Counter
import functools
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
from replay_b200_failures import BOARD_CC, ROOT, SEED, SPOOL, descriptor_info, tensor_info


TRIALS = (
    ("107791", "wl10", "c7b9632f-de06-427b-b979-9ada3a011fa0",
     "902d4962b9aa758b93494e3637106b048c2c516c01f4ef63cb060776289b00ec"),
    ("107737", "wl3", "7b579664-05e4-4b3d-8a3c-9512309ed30a",
     "4378a1000501eda1c1a8a21974268bf5c81d2c09173cfbb78f1ec206f4c528b5"),
    ("107737", "wl8", "451a49fc-9c9d-4ecb-a0a0-f41406df708f",
     "4378a1000501eda1c1a8a21974268bf5c81d2c09173cfbb78f1ec206f4c528b5"),
    ("107737", "wl11", "02922cc8-6ba6-4653-b56b-b82c6fac3859",
     "4378a1000501eda1c1a8a21974268bf5c81d2c09173cfbb78f1ec206f4c528b5"),
    ("107737", "wl13", "a31da9a2-850c-4c98-a13a-a7fab92bc21b",
     "4378a1000501eda1c1a8a21974268bf5c81d2c09173cfbb78f1ec206f4c528b5"),
    ("107737", "wl23", "046247e6-9df1-4575-88f9-52948a88bdbd",
     "4378a1000501eda1c1a8a21974268bf5c81d2c09173cfbb78f1ec206f4c528b5"),
    ("107417", "wl9", "1d7f3a89-3639-413c-b8e6-4007c90b320c",
     "ec3b9268e2affbdd9b09eb7d937ba636e2ed7a2af15849d2d1218c5af426b964"),
)
CANDIDATE = TRIALS[0][3]
SMOKE = -2
RESULT = "TOPOLOGY_RESULT "
INSN = re.compile(r"^\s*/\*([0-9a-f]+)\*/\s+(?:@!?\w+\s+)?([A-Z][\w.]+)\s+([^;]*);")
EVENT = re.compile(
    r"^(?:UTMALDG|UTMASTG|SYNCS\.(?:PHASECHK|ARRIVE)|UTCBAR|UTCHMMA|"
    r"LDTM|STTM|[HS]MMA|LDGSTS|LDGDEPBAR|DEPBAR|LDSM|STSM|LDS\b|STS\b|"
    r"MEMBAR|BAR\.|F2FP|STG|USETMAXREG)"
)
IR_EVENT = re.compile(
    r"ttg\.(?:local_(?:alloc|store|load|dealloc)|memdesc_(?:index|trans|subslice)|async_\w+|warp_specialize)"
    r"|ttng\.(?:async_\w+|\w*barrier\w*|tc_gen5_\w+|tmem_\w+|fence_async_shared)"
    r"|tt\.dot\b|arith\.(?:truncf|constant|addi|andi|xori|cmpi|select|divsi|remsi)\b"
    r"|scf\.(?:for|yield)"
)


def emit(kind, value):
    print(kind, json.dumps(value, separators=(",", ":")), flush=True)


def source_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_source(role, archive_digest):
    if role == "seed":
        path, expected = ROOT / "prior/submission.py", SEED
    elif role == "candidate":
        path, expected = ROOT / "kernel.py", CANDIDATE
    else:
        path, expected = SPOOL / archive_digest / "submission.py", archive_digest
    digest = source_digest(path)
    if digest != expected:
        raise ValueError(f"{role} hash mismatch {digest} != {expected}")
    name = f"topology_{role}_{digest[:12]}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module, digest


def tool(command):
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def board_resources(binary):
    meta = binary.metadata
    cubin = next(path for path in binary.metadata_group.values() if path.endswith(".cubin"))
    resource_text = tool(["cuobjdump", "--dump-resource-usage", cubin])
    registers, static, stack, local = (
        int(re.search(rf"\b{key}\s*:\s*(\d+)", resource_text)[1])
        for key in ("REG", "SHARED", "STACK", "LOCAL")
    )
    dynamic, tmem = meta.shared, getattr(meta, "tmem_size", 0) or 0
    warps = meta.num_warps
    shared = static + dynamic
    allocated_registers = math.ceil(registers / 8) * 8 * warps * 32
    limits = {"regs": 65536 // max(1, allocated_registers),
              "shared": (228 * 1024) // max(1, shared),
              "tmem": 512 // max(1, tmem), "warps": 64 // warps, "blocks": 32}
    ctas = min(limits.values())
    scratch = (getattr(meta, "global_scratch_size", 0) or 0) + (getattr(meta, "profile_scratch_size", 0) or 0)
    valid = (0 < ctas and registers <= 255 and shared <= 227 * 1024 and tmem <= 512
             and warps <= 32 and meta.num_ctas == 1 and scratch == 0 and local == 0)
    return cubin, {"r": registers, "static": static, "dynamic": dynamic, "tmem": tmem,
                   "warps": warps, "cluster": meta.num_ctas, "ctas_per_sm": ctas,
                   "limits": limits, "allocated_regs": allocated_registers,
                   "stack": stack, "local": local, "scratch": scratch, "valid": valid}


def in_order(haystack, *patterns):
    end = 0
    for pattern in patterns:
        match = re.search(pattern, haystack[end:])
        if not match:
            return False
        end += match.end()
    return True


def conversion_last_use(ir):
    lines = ir.splitlines()
    casts = []
    for i, line in enumerate(lines):
        cast = re.search(r"arith\.truncf (%\w+(?:#\d+)?) : .*f32.* to .*f16", line)
        if cast:
            operand = re.compile(rf"{cast[1]}(?![\w#])")
            indent = len(line) - len(line.lstrip())
            following = []
            for body in lines[i + 1:]:
                if body.startswith(" " * (indent - 1) + "}"):
                    break
                following.append(body)
            casts.append(not any(operand.search(body) for body in following))
    return bool(casts) and all(casts)


def instruction_rows(sass):
    for line in sass.splitlines():
        match = INSN.match(line)
        if match:
            _, _, ranges = line.partition("// |")
            yield match[1], match[2], match[3].strip(), ranges.split("|") if ranges else []


def inspect_board(binary, cubin, key, allocated_gprs):
    ir, ptx = binary.asm["ttgir"], binary.asm["ptx"]
    disassembler = shutil.which("nvdisasm")
    if not disassembler:
        raise RuntimeError("nvdisasm is unavailable")
    live_gap = None
    try:
        sass = tool([disassembler, "-c", "-lrm", "narrow", cubin])
    except subprocess.CalledProcessError as exc:
        live_gap = exc.stderr.strip()
        sass = tool([disassembler, "-c", cubin])
    rows = list(instruction_rows(sass))
    if not rows:
        raise ValueError("nvdisasm produced no decoded instructions")

    ops = Counter(op for _, op, _, _ in rows)
    code = "\n".join(op for _, op, _, _ in rows)
    tcgen = "UTCHMMA" in ops
    phases = any(op.startswith("SYNCS.PHASECHK") for op in ops)
    tmem_load = any(op.startswith("LDTM.") for op in ops)
    mma_load = any(op.startswith("LDSM.") for op in ops)
    tensor = tcgen or any(op.startswith("HMMA.") for op in ops)
    precision = ("f16/f16→f32 TMEM" if tcgen else
                 "f16/f16→f32 GPR" if tensor else "f16→f32 SIMT")
    if tcgen:
        exact_precision = ("tcgen05.mma.cta_group::1.kind::f16" in ptx
                           and bool(re.search(r"!ttg.memdesc<[^>]*xf32, #tmem", ir))
                           and bool(re.search(r"tc_gen5_mma[^\n]+xf16[^\n]+xf16", ir)))
    elif tensor:
        exact_precision = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in ptx
    else:
        exact_precision = "cvt.f32.f16" in ptx and bool(re.search(r"(?:fma|mul)\.rn\.f32", ptx))
    converting = bool(re.search(r"cvt\.rn\.f16(?:x2)?\.f32", ptx) and
                      ("F2FP.F16.F32.PACK_AB" in ops or any(op.startswith("F2F.") for op in ops)))
    exchange = {}
    schedule = {}
    if "UTMALDG.2D" in ops:
        read = "UTCHMMA" if tcgen else "LDSM"
        exchange["A/B"] = ["UTMALDG.2D", read]
        schedule["input_ready"] = in_order(
            ir, r"async_tma_copy_global_to_local", r"wait_barrier",
            r"tc_gen5_mma" if tcgen else r"local_load",
        ) and phases and in_order(code, r"UTMALDG", r"SYNCS\.PHASECHK", read)
        prefix = ir.split("ttng.wait_barrier", 1)[0]
        schedule["preissue_copies_in_ir"] = prefix.count("async_tma_copy_global_to_local")
    elif any(op.startswith("LDGSTS.") for op in ops):
        exchange["A/B"] = ["LDGSTS", "LDSM"]
        schedule["input_ready"] = (mma_load and in_order(
            ir, r"async_copy_global_to_local", r"async_commit_group", r"async_wait", r"local_load", r"tt\.dot",
        ) and in_order(code, r"LDGSTS", r"LDGDEPBAR", r"DEPBAR", r"LDSM", r"HMMA"))
        schedule["preissue_copies_in_ir"] = ir.split("scf.for", 1)[0].count("async_copy_global_to_local")
        schedule["drain"] = bool(re.search(r"async_wait \{num = 0 : i32\}", ir))
    if tcgen:
        exchange["FP32 accumulator"] = ["UTCHMMA", "LDTM"]
        schedule["accumulator_ready"] = (
            "UTCBAR" in ops and tmem_load and "tcgen05.wait::ld.sync.aligned" in ptx
            and bool(re.search(r"arith\.truncf[^\n]*xf32[^\n]*xf16", ir))
        )
        if "ttg.warp_specialize" in ir:
            schedule["ring_release"] = in_order(ir, r"wait_barrier", r"barrier_expect",
                                                r"async_tma_copy_global_to_local")
            schedule["store_reuse"] = (
                ir.count("async_tma_store_wait") == ir.count("async_tma_copy_local_to_global") + 1
                and in_order(ir, r"tmem_load", r"arith\.truncf", r"async_tma_store_wait",
                             r"local_store", r"fence_async_shared", r"async_tma_copy_local_to_global",
                             r"arrive_barrier", r"async_tma_store_wait")
            )
        else:
            schedule["ring_release"] = in_order(ir, r"tc_gen5_mma", r"wait_barrier[^\n]*deps",
                                                r"async_tma_copy_global_to_local")
            schedule["drain"] = in_order(ir, r"wait_barrier[^\n]*deps", r"local_dealloc", r"tmem_load")
    if "UTMASTG.2D" in ops:
        exchange["output"] = [sorted(op for op in ops if op.split(".")[0] in ("STSM", "STS")), "UTMASTG.2D"]
    elif any(op.startswith("STSM.") for op in ops):
        exchange["FP16 layout"] = [sorted(op for op in ops if op.startswith("STSM.")),
                                    sorted(op for op in ops if op.split(".")[0] in ("LDS", "LDSM"))]
    elif not tensor and any(op.startswith("STS") for op in ops):
        exchange["cross-warp reduction/layout"] = [["STS"], ["LDS"]]
    gprs = {}
    event_gprs = {}
    for _, op, _, live in rows:
        if live and (count := re.match(r"\s*(\d+)", live[0])):
            family = op.split(".")[0]
            gprs[family] = max(gprs.get(family, 0), int(count[1]))
            if EVENT.match(op):
                event_gprs[op] = max(event_gprs.get(op, 0), int(count[1]))
    measured_peak = max(gprs.values(), default=None)
    compact = {
        "key": key, "precision": precision,
        "precision_ok": exact_precision and converting, "atoms": exchange, "schedule": schedule,
        "conversion_last_use_ir": conversion_last_use(ir),
        "gpr_peaks_at_events": event_gprs, "gpr_peak": measured_peak,
        # This ceiling includes acc GPRs while resident, so it is also a valid upper bound
        # for the non-accumulator subset. Keep the allocation-only fallback identifiable.
        "nonacc_gpr_upper_bound": measured_peak if measured_peak is not None else allocated_gprs,
        "liveness_gap": live_gap,
        "setmaxnreg": sorted(set(re.findall(r"setmaxnreg\.[^;]+", ptx))),
        "spills_sass": sum(n for op, n in ops.items() if op.startswith(("LDL", "STL"))),
    }
    emit("B200_TOPOLOGY", compact)
    if "ttg.warp_specialize" in ir:
        for line in ir.splitlines():
            if "ttg.warp_specialize" in line:
                emit("EXPR", {"A": ["gl.warp_specialize", line.strip().split(" : ", 1)[0]],
                              "B": ["SYNCS.PHASECHK.TRANS64.TRYWAIT", "UTCBAR"],
                              "C": "-"})
    for line in ir.splitlines():
        if IR_EVENT.search(line):
            emit("B200_IR", [key, line.strip().split(" loc(", 1)[0]])
    for addr, op, args, live in rows:
        if EVENT.match(op):
            emit("B200_SASS", [key, addr, op, args, [part.rstrip() for part in live[:4]]])
    compact["valid"] = (compact["precision_ok"] and compact["spills_sass"] == 0
                        and all(v for v in schedule.values() if isinstance(v, bool))
                        and all(all(pair) for pair in exchange.values())
                        and compact["conversion_last_use_ir"])
    return compact


def worker(role, case_index, view_filter):
    import random

    import torch
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import get_ptxas
    from triton.runtime import driver
    from triton.runtime.jit import JITFunction, create_function_from_signature
    from triton.compiler import make_backend

    sys.path.insert(0, str(ROOT / "eval"))
    import leaderboard as card

    if case_index >= 0:
        official, workload, uuid, digest = TRIALS[case_index]
    elif case_index == SMOKE:
        official, workload, uuid, digest = ("107791", "full", None, CANDIDATE)
    else:
        official, workload, uuid, digest = ("107791", "wl12", None, CANDIDATE)
    reading = {"role": role, "official": official, "workload": workload, "stage": "source_import"}
    try:
        module, source_hash = load_source(role, digest)
        reading["source"] = source_hash
        reading["stage"] = "card_setup"
        problem = card.load_problem(ROOT / "eval/leaderboard/problem.json")
        views = card.workload_views(problem)
        smoke = view_filter == "full"
        if not smoke:
            views = [v for v in views if v["_wl_name"] == workload]
            assert len(views) == 1 and (uuid is None or views[0]["workload"]["uuid"] == uuid)

        target = driver.active.get_current_target()
        board_target = GPUTarget("cuda", BOARD_CC, target.warp_size)
        backend = make_backend(board_target)
        emit("REPLAY_TOOLCHAIN", {"role": role, "torch": str(torch.__version__),
              "torch_cuda": torch.version.cuda, "triton": triton.__version__,
              "local": str(target), "local_ptxas": get_ptxas(target.arch).version,
              "board": str(board_target), "board_ptxas": get_ptxas(BOARD_CC).version,
              "gpu": torch.cuda.get_device_name(), "nvdisasm": tool(["nvdisasm", "--version"]).splitlines()[-2]})
        resources_cache = {}
        topology_cache = {}

        def trace(jit, original, binder, *args, grid, warmup, **launch_options):
            row["launches"] += 1
            row["stage"] = "bind"
            row["route"] = jit.__name__.lstrip("_")
            bound, specialization, _ = binder(*args, **launch_options)
            options, signature, constants, attrs = jit._pack_args(
                backend, launch_options, bound, specialization, None
            )
            row["grid"] = tuple(grid(bound) if callable(grid) else grid)
            row["opts"] = [options.num_warps, options.num_stages, options.num_ctas]
            if source_hash == CANDIDATE and row["route"] == "persistent_tcgen":
                sms = torch.cuda.get_device_properties(args[0].base.device).multi_processor_count
                cap = min(sms, max(1, int(os.getenv("FK_TARGET_SMS") or sms)))
                assert 0 < row["grid"][0] <= cap, (row["grid"], cap)
            source_class = jit.ASTSource
            spec = source_class(jit, signature, constants, attrs)
            spec_key = spec.hash(), tuple(row["opts"])
            if not smoke:
                emit("REPLAY_B200_BIND", [row["case"], source_hash, row["route"], signature,
                                         str(constants), str(attrs), descriptor_info(bound)])
            row["stage"] = "B200_compile"
            if spec_key not in resources_cache:
                board = triton.compile(spec, target=board_target, options=launch_options)
                cubin, resources = board_resources(board)
                resources_cache[spec_key] = board, cubin, resources
            board, cubin, row["board"] = resources_cache[spec_key]
            assert row["board"]["valid"], row["board"]
            row["artifact"] = hashlib.sha256(board.asm["cubin"]).hexdigest()
            row["stage"] = "local_compile"
            compiled = original(*args, grid=grid, warmup=True, **launch_options)
            row["stage"] = "local_module_load"
            compiled._init_handles()
            row["local"] = {"shared": compiled.metadata.shared, "warps": compiled.metadata.num_warps,
                            "regs": compiled.n_regs, "spills": compiled.n_spills,
                            "tmem": getattr(compiled.metadata, "tmem_size", 0)}
            row["stage"] = "launch_submit"
            launched = original(*args, grid=grid, warmup=warmup, **launch_options)
            row["stage"] = "launch_sync"
            torch.cuda.synchronize()
            row["stage"] = "synchronized"
            if not smoke:
                row["stage"] = "B200_artifact_inspection"
                key = row["artifact"]
                if key not in topology_cache:
                    topology_cache[key] = inspect_board(board, cubin, key, row["board"]["r"])
                row["topology"] = topology_cache[key]
                assert row["topology"]["valid"], row["topology"]
                row["stage"] = "synchronized"
            return launched

        for jit in vars(module).values():
            if isinstance(jit, JITFunction):
                # Initialize ASTSource and GluonASTSource through the installed runtime.
                jit.device_caches[driver.active.get_current_device()]
                binder = create_function_from_signature(jit.signature, jit.params, backend)
                jit.run = functools.partial(trace, jit, jit.run, binder)

        rows = []
        reading["rows"] = rows
        for view in views:
            random.seed(card.SOL_SEED)
            torch.manual_seed(card.SOL_SEED)
            ref, custom = card.reference_callables(view)
            base = (card.gen_inputs(view, "cuda", custom_inputs_fn=custom)
                    + card.allocate_outputs(view, "cuda"))
            pool = None if smoke else card._Shifted(base, card.SOL_WARMUP + 2, card.SOL_SEED)
            if pool is not None:
                # Use the actual first timing offset after the card's warmup calls.
                for _ in range(card.SOL_WARMUP + 1):
                    shifted = pool.next()
            inputs = (("original", base),) if smoke else (("original", base), ("shifted", shifted))
            for mode, args in inputs:
                if view_filter not in ("full", "both", mode):
                    continue
                row = {"case": [view["_wl_name"], mode], "uuid": view["workload"]["uuid"],
                       "route": None, "launches": 0, "stage": "host_dispatch_or_descriptor"}
                rows.append(row)
                if not smoke:
                    emit("REPLAY_INPUT", [row["case"], row["uuid"], source_hash,
                                          dict(zip(("A", "B", "C"), map(tensor_info, args)))])
                try:
                    module.run(*args)
                    assert row["launches"] == 1 and row["stage"] == "synchronized"
                    if not smoke:
                        row["stage"] = "numerical_judge"
                        reference, = card.call_impl(view, ref, args[:2], False, "cuda", no_grad=True)
                        stats, exceeds = card.sol_error_stats(args[2], reference, card.sol_tolerance(view))
                        row["max_abs"] = stats["max_abs"]
                        row["matched"] = stats["matched_ratio"]
                        if exceeds:
                            raise ValueError(f"card judge: {stats}")
                    row["stage"] = "accepted"
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    if row["stage"] in ("launch_sync", "launch_submit"):
                        break
            if smoke and rows[-1]["stage"] != "accepted":
                break
        reading["stage"] = "complete"
    except Exception as exc:
        reading["error"] = f"{type(exc).__name__}: {exc}"
    emit(RESULT.strip(), reading)


def run_worker(env, role, index, view="both"):
    command = [sys.executable, str(Path(__file__).resolve()), role, str(index), view]
    child = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    print(child.stdout, end="", flush=True)
    if child.stderr:
        print(child.stderr, end="", flush=True)
    line = next((line for line in reversed(child.stdout.splitlines()) if line.startswith(RESULT)), None)
    return json.loads(line[len(RESULT):]) if line and child.returncode == 0 else {
        "stage": "worker_exit", "error": f"exit={child.returncode}", "rows": [],
    }


def replay_pair(env, role, index):
    result = run_worker(env, role, index)
    rows = result.get("rows", [])
    if len(rows) == 1 and rows[0]["stage"] in ("launch_submit", "launch_sync"):
        retry = run_worker(env, role, index, "shifted")
        rows.extend(retry.get("rows", []))
    return result


def compact_role(result):
    rows = result.get("rows", [])
    if result["stage"] != "complete":
        return "!" + result["stage"]
    if len(rows) != 2:
        return "!missing_view"
    labels = []
    for row in rows:
        if row["stage"] == "accepted":
            r = row["board"]
            peak = row["topology"]["gpr_peak"]
            labels.append(f"{row['route'].replace('_gemm', '').replace('persistent_tcgen', 'tcgen')}"
                          f"/{r['dynamic']}/{r['tmem']}/{peak if peak is not None else 'R'+str(r['r'])}"
                          f"@{row['artifact'][:5]}")
        else:
            labels.append("!" + row["stage"])
    return labels[0] + ("=both" if labels[0] == labels[1] else "~" + labels[1])


def accepted_pair(rows):
    fields = ("route", "grid", "opts", "artifact")
    return (len(rows) == 2 and all(row["stage"] == "accepted" for row in rows)
            and all(rows[0][field] == rows[1][field] for field in fields))


def main():
    summaries = []
    candidate_errors = []
    required_ok = True
    control_ok = False
    with TemporaryDirectory(dir=ROOT, prefix=".topology-cache-") as cache:
        env = dict(os.environ, TRITON_CACHE_DIR=cache, TMPDIR=cache,
                   TRITON_DISABLE_LINE_INFO="0", PYTHONDONTWRITEBYTECODE="1")
        env.setdefault("FK_TARGET_SMS", "148")
        for index in (*range(len(TRIALS)), -1):
            title = f"{TRIALS[index][0]}/{TRIALS[index][1]}" if index >= 0 else "changed/wl12"
            role_names = ("archive", "seed", "candidate") if 0 < index < len(TRIALS) else (
                ("archive", "seed") if index == 0 else ("seed", "candidate")
            )
            outcomes = {role: replay_pair(env, role, index) for role in role_names}
            if index == 0:
                # The same source was verified independently at each path. Use the
                # archive's paired views and the workspace candidate in the full smoke.
                digest = source_digest(ROOT / "kernel.py")
                required_ok &= digest == CANDIDATE == outcomes["archive"].get("source")
            required_roles = ("archive", "seed") if index == 0 else ("seed", "candidate")
            for role in required_roles:
                rows = outcomes[role].get("rows", [])
                required_ok &= accepted_pair(rows)
                if role != "seed":
                    candidate_errors.extend(r["max_abs"] for r in rows if "max_abs" in r)
            if index == len(TRIALS) - 1:
                rows = outcomes["archive"].get("rows", [])
                control_ok = len(rows) == 2 and all(
                    r["stage"] == "accepted" and r["route"] == "raster_gemm"
                    and r["board"]["dynamic"] == 131120 and r["board"]["tmem"] == 64 for r in rows
                )
                required_ok &= control_ok
            if "archive" in outcomes:
                archive = outcomes["archive"]
                required_ok &= archive.get("source") == TRIALS[index][3] and len(archive.get("rows", [])) == 2
            labels = " ".join(f"{role[0]}:{compact_role(result)}" for role, result in outcomes.items())
            summaries.append(f"{title} {labels}")
        smoke = run_worker(env, "candidate", SMOKE, "full")
        rows = smoke.get("rows", [])
        passed = sum(r["stage"] == "accepted" for r in rows)
        smoke_ok = passed == len(rows) == 25
        smoke_error = next((r.get("error", r["stage"]) for r in rows if r["stage"] != "accepted"), "")
        print(f"FULL_CARD_B200_COMPILE_LOCAL_SYNC {passed}/25 {smoke_error[:180]}")
    print("REPLAY SUMMARY a=archive s=seed c=candidate route/dynamic/tmem/liveGPR@cubin; R=allocated")
    print("\n".join(summaries))
    print(f"CONTROL_107417 {'matched' if control_ok else 'mismatch'}")
    print(f"PROBE {'PASS' if smoke_ok else 'FAIL'} max_diff=n/a")
    max_diff = max(candidate_errors, default=float("inf"))
    print(f"PROBE {'PASS' if required_ok and math.isfinite(max_diff) else 'FAIL'} max_diff={max_diff}")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        worker(sys.argv[1], int(sys.argv[2]), sys.argv[3])
