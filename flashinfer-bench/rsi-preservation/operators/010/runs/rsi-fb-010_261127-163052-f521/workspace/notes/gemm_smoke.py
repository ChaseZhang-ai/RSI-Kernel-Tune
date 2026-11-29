"""Launch the B200 export source through the card's GB300 probe runner."""

import hashlib
import json
import os
from pathlib import Path
import re
import sys

import torch
import triton
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[1]
EXPORT_SHA256 = 'a891e687e61ed84a46b7bb0f5f6d96278ad5dad800c8dc78143d487b7103740b'
sys.path.insert(0, str(ROOT))


class TracedKernel:
    def __init__(self, kernel, launches):
        self.kernel = kernel
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **options):
            compiled = self.kernel[grid](*args, **options)
            self.launches.append((self.kernel.__name__, grid, compiled))
        return launch


def check_resources(compiled):
    meta = compiled.metadata
    ptx = compiled.asm['ptx']
    alloc = re.search(r'tcgen05\.alloc[^\n]*,\s*(\d+)\s*;', ptx)
    columns = int(alloc[1]) if alloc else 0
    registers = compiled.n_regs
    assert meta.shared <= 227 * 1024, meta.shared
    assert 32 * meta.num_warps <= 1024 and registers <= 255, (meta.num_warps, registers)
    assert triton.cdiv(registers, 8) * 8 * 32 * meta.num_warps <= 65536
    assert columns <= 512, columns
    return meta.shared, registers, columns, compiled.n_spills


def verify_persistent_ptx(ptx):
    for pattern in (
        r'cp\.async\.bulk\.tensor\.2d\.shared::(?:cta|cluster)\.global',
        r'cp\.async\.bulk\.tensor\.2d\.global\.shared::cta',
        r'tcgen05\.mma', r'tcgen05\.ld', r'tcgen05\.commit',
        r'mbarrier\.try_wait', r'mbarrier\.arrive\.expect_tx',
        r'cp\.async\.bulk\.wait_group\.read',
    ):
        assert re.search(pattern, ptx), pattern


def main():
    clock = os.environ.get('LB_CLOCK_STATE', '')
    assert clock.startswith('locked '), clock
    cap = int(os.environ.setdefault('FK_TARGET_SMS', '148'))
    assert 1 <= cap <= 148, cap
    cache = ROOT / '.exec' / 'gemm_smoke'
    cache.mkdir(parents=True, exist_ok=True)
    os.environ['TRITON_CACHE_DIR'] = str(cache / 'cache')

    import kernel as candidate

    source_hash = hashlib.sha256(Path(candidate.__file__).read_bytes()).hexdigest()
    assert source_hash == EXPORT_SHA256, source_hash
    problem = json.loads((ROOT / 'eval/leaderboard/problem.json').read_text())
    cases = [(g['name'], g['workload']['uuid'], g['workload']['axes']['M'])
             for g in problem['group']]
    n, k = 6144, 4096
    max_m = max(m for _, _, m in cases)
    a = torch.zeros((max_m, k), device='cuda', dtype=torch.float16)
    b = torch.zeros((n, k), device=a.device, dtype=a.dtype)
    c = torch.empty((max_m, n), device=a.device, dtype=a.dtype)
    strided_a = torch.zeros((256, k * 2), device=a.device, dtype=a.dtype)[:, 1::2]
    strided_c = torch.empty((256, n * 2), device=a.device, dtype=a.dtype)[:, ::2]
    tensors = [(name, uuid, m, a[:m], c[:m]) for name, uuid, m in cases]
    tensors += [('strided', 'representative', 256, strided_a, strided_c),
                ('empty', 'representative', 0, a[:0], c[:0])]

    launches = []
    for name in ('_matmul', '_gemv', '_strided_gemm'):
        setattr(candidate, name, TracedKernel(getattr(candidate, name), launches))
    torch.cuda.synchronize()
    sms = min(torch.cuda.get_device_properties(a.device).multi_processor_count, cap)
    target = torch.cuda.get_device_capability(a.device)
    print(f'source_sha256={source_hash} triton={triton.__version__} GPU={target} effective_sms={sms} {clock}', flush=True)

    compiled_kernels = {}
    expected_activities = []
    covered = []
    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        for name, uuid, m, lhs, dst in tensors:
            before = len(launches)
            print(f'launching {name} uuid={uuid} M={m}', flush=True)
            candidate.run(lhs, b, dst)
            torch.cuda.synchronize()
            if m == 0:
                assert len(launches) == before
                continue
            assert len(launches) == before + 1, (name, len(launches) - before)
            (branch, grid, compiled), = launches[before:]
            expected_activities.append(branch)
            if name == 'strided':
                assert branch == '_strided_gemm' and grid == (8, 96), (branch, grid)
            elif m == 1:
                assert branch == '_gemv' and grid == (1536,), (branch, grid)
            else:
                tm, tn, _, _, _, acc_slots, _ = candidate._persistent_config(m)
                tiles = triton.cdiv(m, tm) * (n // tn)
                assert branch == '_matmul' and grid == (min(tiles, sms),), (branch, grid)
                if m == max_m:
                    assert triton.cdiv(tiles, grid[0]) > acc_slots
            print(f'completed {name} M={m} {branch} grid={grid}', flush=True)
            if compiled.hash not in compiled_kernels:
                usage = check_resources(compiled)
                label = f's{len(compiled_kernels)}'
                compiled_kernels[compiled.hash] = label, usage
                ptx = compiled.asm['ptx']
                if branch == '_matmul':
                    verify_persistent_ptx(ptx)
                (cache / f'{label}.ptx').write_text(ptx)
                (cache / f'{label}.cubin').write_bytes(compiled.asm['cubin'])
                print(f'{label} {branch} shared/reg/tmem/spills={usage}', flush=True)
            label, _ = compiled_kernels[compiled.hash]
            covered.append(f'{name}={label}')

    activities = [event.name() for event in trace.profiler.kineto_results.events()
                  if event.device_type() == torch.autograd.DeviceType.CUDA]
    assert len(activities) == len(expected_activities), activities
    assert all(expected in actual for expected, actual in zip(expected_activities, activities)), activities
    print(f'SM{target[0]}{target[1]} triton={triton.__version__} source={source_hash} effective_sms={sms}')
    print(f'GPU trace={len(activities)} dispatched kernels across 43 official workloads and one strided case')
    print(' '.join(covered))
    print(f'{len(compiled_kernels)} builds shared/reg/tmem/spills ' + ' '.join(
        f'{label}={usage}' for label, usage in compiled_kernels.values()))
    print('PROBE PASS max_diff=n/a')


if __name__ == '__main__':
    try:
        main()
    except AssertionError as failure:
        print(failure)
        print('PROBE FAIL max_diff=n/a')
        raise
