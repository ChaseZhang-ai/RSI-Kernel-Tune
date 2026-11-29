"""Bring up the descriptor GEMM one synchronization mechanism at a time."""

import os
from pathlib import Path
import sys

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


N = tl.constexpr(4096)
K = tl.constexpr(14336)
# M, tile M/N/K, partitions, operand stages, accumulator slots, row group, drain width.
ROUTES = (
    (256, 64, 128, 128, 1, 4, 1, 1, 128),
    (224, 64, 128, 128, 1, 4, 1, 1, 128),
    (208, 64, 128, 128, 1, 4, 1, 1, 128),
    (176, 64, 128, 128, 1, 4, 1, 1, 128),
    (7, 16, 64, 256, 2, 5, 1, 1, 64),
    (972, 128, 256, 64, 1, 4, 2, 4, 64),
    (24, 32, 64, 256, 2, 4, 1, 1, 64),
    (35, 32, 64, 256, 1, 4, 1, 4, 64),
    (70, 128, 64, 128, 2, 4, 1, 1, 64),
)


@triton.jit
def _origin(tile, tiles_m, TILES_N: tl.constexpr, GROUP: tl.constexpr):
    if GROUP == 1:
        return tile // TILES_N, tile % TILES_N
    group_size: tl.constexpr = GROUP * TILES_N
    first_m = tile // group_size * GROUP
    live_m = tl.minimum(tiles_m - first_m, GROUP)
    within_group = tile % group_size
    return first_m + within_group % live_m, within_group // live_m


@triton.jit
def _descriptor_gemm(
    A, B, D, M,
    TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr,
    SPLITS: tl.constexpr, STAGES: tl.constexpr, SLOTS: tl.constexpr,
    GROUP: tl.constexpr, EN: tl.constexpr, SWAP: tl.constexpr,
    SPECIALIZE: tl.constexpr, TMA_STORE: tl.constexpr,
):
    tiles_m = tl.cdiv(M, TM)
    tiles_n: tl.constexpr = N // TN
    worker = tl.program_id(0)
    workers = tl.num_programs(0)
    if SPLITS > 1:
        row_base = tl.program_id(1) * tiles_m * TM
        k_base = tl.program_id(1) * (K // SPLITS)
    else:
        row_base = 0
        k_base = 0
    store_tile = worker - workers
    for tile in tl.range(
        worker, tiles_m * tiles_n, workers, flatten=SPECIALIZE,
        warp_specialize=SPECIALIZE, disallow_acc_multi_buffer=SLOTS == 1,
    ):
        tile_m, tile_n = _origin(tile, tiles_m, tiles_n, GROUP)
        if SWAP:
            acc = tl.full((TN, TM), 0, tl.float32)
        else:
            acc = tl.full((TM, TN), 0, tl.float32)
        for beat in tl.range(K // (SPLITS * TK), num_stages=STAGES):
            k = k_base + beat * TK
            a = A.load([tile_m * TM, k])
            b = B.load([tile_n * TN, k])
            if SWAP:
                acc = tl.dot(b, a.T, acc)
            else:
                acc = tl.dot(a, b.T, acc)

        store_tile += workers
        out_m, out_n = _origin(store_tile, tiles_m, tiles_n, GROUP)
        row = out_m * TM
        col = out_n * TN
        if SWAP:
            acc_out = acc.T
        else:
            acc_out = acc
        if TMA_STORE:
            row += row_base
            if EN == TN:
                D.store([row, col], acc_out.to(D.dtype))
            else:
                halves = acc_out.reshape((TM, 2, 2 * EN)).permute((0, 2, 1))
                first, second = tl.split(halves)
                frag_0, frag_1 = tl.split(first.reshape((TM, 2, EN)).permute((0, 2, 1)))
                frag_2, frag_3 = tl.split(second.reshape((TM, 2, EN)).permute((0, 2, 1)))
                D.store([row, col], frag_0.to(D.dtype))
                D.store([row, col + EN], frag_1.to(D.dtype))
                D.store([row, col + 2 * EN], frag_2.to(D.dtype))
                D.store([row, col + 3 * EN], frag_3.to(D.dtype))
        else:
            rows = row + tl.arange(0, TM)
            cols = col + tl.arange(0, TN)
            tl.store(D + (row_base + rows[:, None]) * N + cols[None, :],
                     acc_out, rows[:, None] < M)


def _configuration(route, specialize, tma_store):
    m, tm, tn, tk, splits, stages, slots, group, en = route
    constants = dict(TM=tm, TN=tn, TK=tk, SPLITS=splits, STAGES=stages,
                     SLOTS=slots, GROUP=group, EN=en, SWAP=m <= 128,
                     SPECIALIZE=specialize, TMA_STORE=tma_store)
    return constants, dict(num_warps=4, num_stages=stages)


def _compile():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = int(sys.argv[2])
    cache = Path(os.environ["TRITON_CACHE_DIR"])
    for specialize, tma_store, routes in ((False, False, ROUTES[:1]),
                                          (True, False, ROUTES[:1]),
                                          (True, True, ROUTES)):
        for route in dict.fromkeys((256 if r[0] in (176, 208, 224) else r[0], *r[1:]) for r in routes):
            m, tm, tn, tk, splits, _, _, _, en = route
            dtype = "fp32" if splits > 1 else "fp16"
            signature = dict(A=f"tensordesc<fp16[{tm},{tk}]>",
                             B=f"tensordesc<fp16[{tn},{tk}]>",
                             D=f"tensordesc<{dtype}[{tm},{en}]>" if tma_store else f"*{dtype}",
                             M="i32")
            constants, options = _configuration(route, specialize, tma_store)
            source = ASTSource(_descriptor_gemm, signature, constants)
            result = triton.compile(source, target=GPUTarget("cuda", target, 32), options=options)
            prefix = cache / f"{m}-{int(specialize)}-{int(tma_store)}"
            for artifact in ("ptx", "ttgir", "cubin"):
                data = result.asm[artifact]
                prefix.with_suffix("." + artifact).write_bytes(data if isinstance(data, bytes) else data.encode())
            meta = result.metadata
            print(f"M={m} warpspec={specialize} TMA store={tma_store} "
                  f"warps={meta.num_warps} shared={meta.shared} TMEM={meta.tmem_size}", flush=True)


def _smoke():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from kernel import _sum_partials

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    try:
        cap = int(os.environ.get("FK_TARGET_SMS") or 0)
    except ValueError:
        cap = 0
    sms = min(sms, cap) if cap > 0 else sms
    options = dict(dtype=torch.float16, device="cuda")
    b = torch.empty((N.value, K.value), **options)

    def launch(route, specialize, tma_store):
        m, tm, tn, tk, splits, _, _, _, en = route
        tiles_m = triton.cdiv(m, tm)
        pitch = tiles_m * tm
        grid = (min(tiles_m * (N.value // tn), max(1, sms // splits)), splits)
        a = torch.empty((m, K.value), **options)
        c = torch.empty((m, N.value), **options)
        dst = c if splits == 1 else torch.empty(
            (splits * pitch, N.value), device=c.device, dtype=torch.float32
        )
        d = TensorDescriptor.from_tensor(dst, [tm, en]) if tma_store else dst
        constants, knobs = _configuration(route, specialize, tma_store)
        print(f"launch M={m} grid={grid} warp_specialize={specialize} TMA_store={tma_store}", flush=True)
        compiled = _descriptor_gemm[grid](
            TensorDescriptor.from_tensor(a, [tm, tk]),
            TensorDescriptor.from_tensor(b, [tn, tk]),
            d, m, **constants, **knobs,
        )
        if splits > 1:
            _sum_partials[(m * (N.value // 256),)](
                dst, c, pitch, N.value, 1, N.value, 256, num_warps=4, num_stages=1,
            )
        torch.cuda.synchronize()
        metadata = compiled.metadata
        ptx = compiled.asm["ptx"]
        load_count = ptx.count(".shared::cluster.global.mbarrier::complete_tx")
        store_count = ptx.count(".global.shared::cta.bulk_group")
        print(f"M={m} warps={metadata.num_warps} smem={metadata.shared} "
              f"TMEM={metadata.tmem_size} registers={compiled.n_regs} "
              f"spills={compiled.n_spills} TMA_loads={load_count} TMA_stores={store_count} "
              f"MMA={ptx.count('tcgen05.mma.')} retirement={ptx.count('tcgen05.commit.')}",
              flush=True)
        expected_tmem = {16: 32, 32: 32, 64: 128, 128: 128 if tn == 64 else 512}[tm]
        registers = triton.cdiv(compiled.n_regs * 32, 256) * 256 * metadata.num_warps
        if (metadata.shared > 227 * 1024 or metadata.tmem_size > 512 or compiled.n_spills
                or registers > 65536 or load_count < 2 or not ptx.count("tcgen05.mma.")
                or (tma_store and store_count != tn // en)
                or (specialize and (metadata.num_warps != 8 or metadata.tmem_size != expected_tmem
                                    or ptx.count("tcgen05.commit.") < 2))):
            print("PROBE FAIL max_diff=n/a")
            raise SystemExit(1)

    launch(ROUTES[0], specialize=False, tma_store=False)
    launch(ROUTES[0], specialize=True, tma_store=False)
    for route in ROUTES:
        launch(route, specialize=True, tma_store=True)
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--compile"]:
        _compile()
    else:
        _smoke()
