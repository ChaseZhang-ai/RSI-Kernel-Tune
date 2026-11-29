"""Check the transposed value projection with the failing prefill specialization."""

import os
from pathlib import Path
import re
import subprocess
import sys

import triton
import triton.language as tl


@triton.jit
def _sequence(QO, tile, batch, BT: tl.constexpr, BS: tl.constexpr):
    if BS == 1:
        return 0, tile * BT, tl.load(QO + 1), tl.load(QO)
    r = tl.arange(0, BS)
    start = tl.load(QO + r, r < batch, 0)
    end = tl.load(QO + r + 1, r < batch, 0)
    count = tl.cdiv(end - start, BT)
    after = tl.cumsum(count, 0)
    owns = (tile < after) & (tile >= after - count)
    seq = tl.sum(tl.where(owns, r, 0), 0)
    first = tl.sum(tl.where(owns, after - count, 0), 0)
    q0 = tl.sum(tl.where(owns, start, 0), 0)
    q1 = tl.sum(tl.where(owns, end, 0), 0)
    return seq, q0 + (tile - first) * BT, q1, q0


@triton.jit(do_not_specialize=["batch"])
def _prefill(Q, R, C, E, QO, KO, Page, O, L, scale, batch,
             BS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr = 1):
    seq, first, end, _ = _sequence(QO, tl.program_id(0), batch, BM // 16, BS)
    if first < end:
        k0 = tl.load(KO + seq)
        k1 = tl.load(KO + seq + 1)
        kv_len = k1 - k0
        m = tl.arange(0, BM)
        n = tl.arange(0, BN)
        d = tl.arange(0, 512)
        e = tl.arange(0, 64)
        row = first * 16 + m
        token = first + m // 16
        q = tl.load(Q + row[:, None] * 512 + d[None, :], token[:, None] < end, 0)
        r = tl.load(R + row[:, None] * 64 + e[None, :], token[:, None] < end, 0)
        mx = tl.full((BM,), -float("inf"), tl.float32)
        z = tl.full((BM,), 0, tl.float32)
        if BM >= 64:
            acc = tl.full((512, BM), 0, tl.float32)
        else:
            acc = tl.full((BM, 512), 0, tl.float32)
        limit = tl.maximum(0, kv_len - end + tl.minimum(first + BM // 16, end))
        loops = tl.cdiv(limit, BN)
        if SPLIT > 1:
            part = tl.program_id(1)
            width = tl.cdiv(loops, SPLIT)
            begin = part * width
            finish = tl.minimum(begin + width, loops)
        else:
            begin, finish = 0, loops
        for t in tl.range(begin, finish, disallow_acc_multi_buffer=True):
            pos = t * BN + n
            page = tl.load(Page + k0 + pos, pos < limit, 0)
            ck = tl.load(C + page[:, None] * 512 + d[None, :], pos[:, None] < limit, 0)
            kp = tl.load(E + page[:, None] * 64 + e[None, :], pos[:, None] < limit, 0)
            if BM >= 64:
                qk = tl.dot(r, tl.trans(kp))
                logits = tl.dot(q, tl.trans(ck), qk) * scale
            else:
                qk = tl.dot(q, tl.trans(ck))
                qr = tl.dot(r, tl.trans(kp))
                logits = (qk + qr) * scale
            logits = tl.where(pos[None, :] <= (kv_len - end + token[:, None]), logits, -float("inf"))
            new_mx = tl.maximum(mx, tl.max(logits, 1))
            pivot = tl.where(new_mx == -float("inf"), 0.0, new_mx)
            alpha = tl.exp2(mx - pivot)
            p = tl.exp2(logits - pivot[:, None])
            z = z * alpha + tl.sum(p, 1)
            if BM >= 64:
                acc = tl.dot(tl.trans(ck), tl.trans(p.to(tl.bfloat16)), acc * alpha[None, :])
            else:
                acc = tl.dot(p.to(tl.bfloat16), ck, acc * alpha[:, None])
            mx = new_mx
        if BM >= 64:
            acc = tl.trans(acc)
        acc = acc / tl.where(z > 0, z, 1.0)[:, None]
        if SPLIT > 1:
            row = row * SPLIT + part
        else:
            acc = tl.where(((z == 0) & (kv_len > 0))[:, None], float("nan"), acc)
        tl.store(O + row[:, None] * 512 + d[None, :], acc, token[:, None] < end)
        tl.store(L + row, mx + tl.log2(z), token < end)


def launch():
    import torch

    # Two CTAs cover both a complete query tile and a partial query tile.
    # The complete tile retains the first failing block's three KV iterations.
    qo = torch.tensor([0, 4, 5, 5], dtype=torch.int32, device="cuda")
    ko = torch.tensor([0, 133, 198, 198], dtype=torch.int32, device="cuda")
    pages = torch.arange(197, -1, -1, dtype=torch.int32, device="cuda")
    q = torch.zeros((5, 16, 512), dtype=torch.bfloat16, device="cuda")
    r = torch.zeros((5, 16, 64), dtype=torch.bfloat16, device="cuda")
    c = torch.zeros((198, 512), dtype=torch.bfloat16, device="cuda")
    e = torch.zeros((198, 64), dtype=torch.bfloat16, device="cuda")
    output = torch.empty_like(q)
    lse = torch.empty((5, 16), dtype=torch.float32, device="cuda")
    compiled = _prefill[(2,)](
        q, r, c, e, qo, ko, pages, output, lse, 0.06, 3, 4, 64, 64,
        num_warps=8, num_stages=2,
    )
    torch.cuda.synchronize()
    print(
        f"Prefill launch completed. shared={compiled.metadata.shared} "
        f"tmem_columns={compiled.metadata.tmem_size} registers={compiled.n_regs}",
        flush=True,
    )


def memcheck():
    script = Path(__file__).resolve()
    env = dict(
        os.environ,
        TRITON_DISABLE_LINE_INFO="0",
        TRITON_ALWAYS_COMPILE="1",
        TRITON_CACHE_DIR=str(script.parent / ".wl7-transposed-cache"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    result = subprocess.run(
        [
            "compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1",
            "--show-backtrace", "no", sys.executable, "-B", str(script), "--launch",
        ],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, check=False,
    )
    lines = result.stdout.splitlines()
    fault_pattern = re.compile(
        r"^========= .*?(?:Invalid __(?:global|shared|local)__|misaligned|hardware exception)",
        re.IGNORECASE,
    )
    for index, line in enumerate(lines):
        if fault_pattern.search(line):
            for fault_line in lines[index:]:
                if fault_line.strip() == "=========" or not fault_line.startswith("========="):
                    break
                print(fault_line)
            break

    summary = next((line for line in reversed(lines) if "========= ERROR SUMMARY:" in line), "")
    completed = next((line for line in lines if line.startswith("Prefill launch completed.")), "")
    if completed:
        print(completed)
    if not summary or (summary.endswith(": 0 errors") and not completed):
        print("\n".join(lines[-16:]))
        return

    print(summary)
    clean = result.returncode == 0 and summary.endswith(": 0 errors") and completed
    print(f"PROBE {'PASS' if clean else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
