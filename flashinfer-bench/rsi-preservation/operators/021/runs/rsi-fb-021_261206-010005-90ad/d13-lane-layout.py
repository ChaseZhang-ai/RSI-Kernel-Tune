"""Compare the register-local RMSNorm lowering with the staged Gluon seed."""

import sys
from pathlib import Path

import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel


@triton.jit
def _load_bf16x8(pointer, valid, MASKED: tl.constexpr):
    if MASKED:
        return tl.inline_asm_elementwise(
            """
            {
                .reg .pred active;
                setp.ne.u32 active, $5, 0;
                mov.b32 $0, 0;
                mov.b32 $1, 0;
                mov.b32 $2, 0;
                mov.b32 $3, 0;
                @active ld.global.v4.b32 {$0, $1, $2, $3}, [$4];
            }
            """,
            "=&r,=&r,=&r,=&r,l,r", [pointer, valid.to(tl.int32)],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=True, pack=1,
        )
    else:
        return tl.inline_asm_elementwise(
            "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l", [pointer],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=True, pack=1,
        )


@triton.jit
def _store_bf16x8(pointer, words, valid, ACTIVE_LANES: tl.constexpr, FULL: tl.constexpr):
    if FULL:
        in_bounds = 1
    else:
        in_bounds = valid.to(tl.int32)
    # Triton replicates short lane vectors in the extra warps. Only the
    # first copy owns the destination rows.
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32 thread;
            .reg .pred active, in_bounds;
            mov.u32 thread, %tid.x;
            setp.lt.u32 active, thread, $7;
            setp.ne.u32 in_bounds, $6, 0;
            and.pred active, active, in_bounds;
            @active st.global.v4.b32 [$1], {$2, $3, $4, $5};
            mov.u32 $0, 0;
        }
        """,
        "=r,l,r,r,r,r,r,n",
        [pointer, words[0], words[1], words[2], words[3], in_bounds, ACTIVE_LANES],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit(do_not_specialize=["batch"])
def _rmsnorm_aligned_small(X, W, Y, batch, ROWS: tl.constexpr, FULL: tl.constexpr):
    GROUPS: tl.constexpr = 8
    group = tl.arange(0, ROWS * GROUPS)
    row = tl.program_id(0) * ROWS + group // GROUPS
    col = group % GROUPS * 16
    offset = row * 128 + col
    valid = row < batch

    weights = (
        _load_bf16x8(W + col, True, False),
        _load_bf16x8(W + col + 8, True, False),
    )
    inputs = ()
    total = tl.full((ROWS * GROUPS,), 0, tl.float32)
    for chunk in tl.static_range(2):
        input_words = _load_bf16x8(X + offset + chunk * 8, valid, not FULL)
        for word in tl.static_range(4):
            lo = kernel._unpack(input_words[word], 0, True)
            hi = kernel._unpack(input_words[word], 1, True)
            inputs += (lo, hi)
            total += lo * lo + hi * hi

    row_total = tl.sum(tl.reshape(total, (ROWS, GROUPS)), 1)
    scale = tl.rsqrt(row_total * (1.0 / 128) + 1e-6)
    scale = tl.reshape(tl.broadcast_to(scale[:, None], (ROWS, GROUPS)), (ROWS * GROUPS,))

    for chunk in tl.static_range(2):
        result_words = ()
        for word in tl.static_range(4):
            lo = inputs[chunk * 8 + word * 2] * scale
            hi = inputs[chunk * 8 + word * 2 + 1] * scale
            lo *= kernel._unpack(weights[chunk][word], 0, True)
            hi *= kernel._unpack(weights[chunk][word], 1, True)
            packed = tl.inline_asm_elementwise(
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                "=r,f,f", [lo, hi], dtype=tl.uint32, is_pure=True, pack=1,
            )
            result_words += (packed,)
        _store_bf16x8(Y + offset + chunk * 8, result_words, valid, ROWS * GROUPS, FULL)


@triton.jit(do_not_specialize=["batch"])
def _streaming_control(X, W, Y, batch, ROWS: tl.constexpr, FULL: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    kernel._rmsnorm_contiguous_tile(X, W, Y, row, batch, ROWS, 8, FULL)


def access_sites(ptx):
    """Follow each global instruction's address back to its pointer argument."""
    import re

    origin = {}
    sites = {name: [] for name in ("X", "W", "Y", "?")}
    for line in ptx.splitlines():
        param = re.search(r"ld\.param\.\w+\s+(%rd\d+),\s*\[\w+_param_([012])\]", line)
        if param:
            origin[param[1]] = "XWY"[int(param[2])]
            continue
        access = re.search(r"(?:(@!?\w+|@!?%\w+)\s+)?(?:ld|st)\.global(\S*)\s.*?\[\s*(%rd\d+)", line)
        if access:
            vector = re.search(r"\.v(\d+)", access[2])
            element = re.search(r"\.[busf](\d+)(?:\.|$)", access[2])
            width = int(element[1]) * (int(vector[1]) if vector else 1)
            sites[origin.get(access[3], "?")].append((width, bool(access[1])))
            continue
        address = re.match(r"\s*\w[.\w]*\s+(%rd\d+),\s*(.*);", line)
        if address:
            sources = {origin[reg] for reg in re.findall(r"%rd\d+", address[2]) if reg in origin}
            origin.pop(address[1], None)
            if len(sources) == 1:
                origin[address[1]] = sources.pop()
    return sites


def report_lowering(label, compiled):
    import re
    import subprocess
    from collections import Counter

    ptx = compiled.asm["ptx"]
    sites = access_sites(ptx)
    shuffles = tuple(int(delta) for delta in re.findall(
        r"shfl\.sync\.bfly\.b32\s+[^,]+,\s*[^,]+,\s*(\d+),", ptx,
    ))
    layout = compiled.asm["ttgir"]
    site_counts = {pointer: dict(Counter(entries)) for pointer, entries in sites.items()}
    print(f"{label} PTX (width, predicated)={site_counts} butterfly={shuffles} "
          f"shared={compiled.metadata.shared} regs={compiled.n_regs} spills={compiled.n_spills}")
    ir_kinds = (
        "tt.load", "arith.extf", "tt.reduce", "tt.broadcast", "ttg.convert_layout",
        "tt.inline_asm_elementwise", "tt.store",
    )
    ir_counts = Counter()
    for line in layout.splitlines():
        if "#ttg.blocked" in line:
            print(line)
        for op in ir_kinds:
            if op not in line:
                continue
            if op == "tt.inline_asm_elementwise":
                op += " " + next((x for x in ("ld.global", "st.global", "cvt.rn") if x in line), "")
            types = tuple(re.findall(r"tensor<.*?>+(?=,? |$|\))", line.split(" loc(")[0]))
            ir_counts[(op, types)] += 1
            break
    for (op, types), count in ir_counts.items():
        print(f"  {count} {op} {', '.join(types)}")
    try:
        sass = compiled.asm["sass"]
    except (KeyError, OSError, RuntimeError, subprocess.SubprocessError):
        print(f"{label} SASS unavailable")
    else:
        counts = Counter(re.findall(r"\b(?:LDG|STG|SHFL)(?:\.\w+)*\b", sass))
        print(f"{label} SASS {dict(counts)}")
    clean = (compiled.metadata.shared == 0 and compiled.n_spills == 0
             and 0 < compiled.n_regs <= 255 and not sites["?"])
    return sites, shuffles, clean


def main():
    import importlib.util
    import math

    import torch

    seed_spec = importlib.util.spec_from_file_location(
        "staged_seed", Path(__file__).resolve().parents[1] / "prior" / "kernel.py",
    )
    seed = importlib.util.module_from_spec(seed_spec)
    seed_spec.loader.exec_module(seed)
    rng = torch.Generator(device="cuda").manual_seed(13)
    dtype = torch.bfloat16

    max_diff = 0.0
    guard_diff = 0.0
    correct = True
    mechanisms_ok = True

    def check(batch, rows, warps, offsets=(0, 0, 8), compare=False):
        nonlocal max_diff, guard_diff, correct, mechanisms_ok
        x_offset, w_offset, y_offset = offsets
        elements = batch * 128

        def buffer(n):
            return torch.empty(n, device="cuda", dtype=dtype)

        x = buffer(elements + x_offset)[x_offset:].view(batch, 128)
        x.normal_(generator=rng)
        x[0].zero_()
        x[-1].mul_(1 / 1024)
        w = buffer(128 + w_offset)[w_offset:]
        w.normal_(generator=rng)
        w[0] = 0
        y_end = y_offset + elements
        guarded = buffer(y_end + rows * 128).fill_(-123)
        y = guarded[y_offset:y_end].view_as(x)

        full = batch % rows == 0
        grid = (triton.cdiv(batch, rows),)
        aligned = not ((x.data_ptr() | w.data_ptr() | y.data_ptr()) % 16)
        if aligned and batch <= 4096:
            compiled = _rmsnorm_aligned_small[grid](x, w, y, batch, rows, full, num_warps=warps)
        elif aligned:
            compiled = kernel._rmsnorm_contiguous[grid](
                x, w, y, batch, rows, 16, full, num_warps=warps,
            )
        else:
            kernel.run(x, w, y)
            compiled = None

        x32 = x.float()
        expected = (x32 * torch.rsqrt(x32.square().mean(1, keepdim=True) + 1e-6) * w.float()).to(dtype)
        error = (y.float() - expected.float()).abs()
        actual_error = error.amax().item()
        max_diff = max(max_diff, actual_error) if math.isfinite(actual_error) else math.inf
        correct &= (error <= 0.01 + 0.01 * expected.float().abs()).float().mean().item() >= 0.99
        guard_error = (torch.cat((guarded[:y_offset], guarded[y_end:])).float() + 123).abs().amax().item()
        guard_diff = max(guard_diff, guard_error) if math.isfinite(guard_error) else math.inf

        if compiled is not None:
            mechanisms_ok &= compiled.metadata.shared == compiled.n_spills == 0
        if not compare:
            return

        vector = 16 if batch <= 4096 else 8
        seed_output = torch.empty_like(y)
        reference = seed._rmsnorm[grid](
            x, w, seed_output, batch, rows, warps, vector, full, num_warps=warps,
        )
        torch.cuda.synchronize()
        seed_sites, seed_shuffles, seed_ok = report_lowering(
            f"batch={batch} seed vector={vector} full={full}", reference,
        )
        sites, shuffles, code_ok = report_lowering(
            f"batch={batch} candidate vector=16 full={full}", compiled,
        )
        mechanisms_ok &= seed_ok and code_ok
        if batch <= 4096:
            baseline = kernel._rmsnorm[grid](
                x, w, seed_output, batch, rows, 16, full, True, num_warps=warps,
            )
            torch.cuda.synchronize()
            report_lowering(f"batch={batch} incumbent vector=16 full={full}", baseline)
            mechanisms_ok &= shuffles == seed_shuffles == (4, 2, 1)
            mechanisms_ok &= all(
                len(sites[key]) == len(seed_sites[key]) == 2
                and all(width == 128 for width, _ in sites[key] + seed_sites[key])
                for key in ("X", "W", "Y")
            )
            mechanisms_ok &= all(pred == (not full) for _, pred in sites["X"])
        else:
            control = _streaming_control[grid](
                x, w, seed_output, batch, rows, full, num_warps=warps,
            )
            torch.cuda.synchronize()
            start_sites, start_shuffles, start_ok = report_lowering(
                f"batch={batch} Triton control vector=8 full={full}", control,
            )
            mechanisms_ok &= start_ok and start_shuffles == seed_shuffles
            mechanisms_ok &= all(
                width == 128 for variant in (sites, start_sites) for key in ("X", "W", "Y")
                for width, _ in variant[key]
            )
            mechanisms_ok &= bool(shuffles) and shuffles == (4, 2, 1) * (len(shuffles) // 3)
            for key in ("X", "Y"):
                mechanisms_ok &= ({pred for _, pred in sites[key]} ==
                                  ({False} if full else {False, True}))
                mechanisms_ok &= {pred for _, pred in start_sites[key]} == {not full}
            mechanisms_ok &= not any(pred for _, pred in sites["W"])

    for batch in (192, 24, 32, 4, 1088, 136, 2528, 316, 520128, 65016, 396256, 49532, 2048, 256):
        rows, warps = next((r, w) for limit, r, w, _ in kernel._ROW_TIERS if batch <= limit)
        check(batch, rows, warps, compare=batch in (192, 4, 1088, 520128, 65016, 49532))

    for batch in (4, 5, 520, 521, 4128, 4129, 131088, 131089):
        rows, warps = next((r, w) for limit, r, w, _ in kernel._ROW_TIERS if batch <= limit)
        for offsets in ((0, 0, 8), (4, 8, 12), (1, 3, 5)):
            check(batch, rows, warps, offsets, compare=batch == 5 and offsets == (0, 0, 8))

    print(f"PROBE {'PASS' if correct else 'FAIL'} max_diff={max_diff}")
    print(f"PROBE {'PASS' if guard_diff == 0 else 'FAIL'} max_diff={guard_diff}")
    print(f"PROBE {'PASS' if mechanisms_ok else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
