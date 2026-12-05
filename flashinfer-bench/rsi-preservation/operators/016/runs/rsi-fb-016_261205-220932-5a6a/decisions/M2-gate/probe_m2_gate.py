"""Collect M2 smoke, mechanism, ragged correctness, and paired timing evidence."""
from contextlib import contextmanager
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import socket
import statistics
import sys
from tempfile import TemporaryDirectory

from probe_m0_routes import LaunchRecorder, ROOT
from probe_m1_stages import paired_ci
from probe_m2_routes import route, synthetic

import torch
import triton

import kernel
from leaderboard import (
    BASIS_CUPTI, _protocol, _time_once, allocate_outputs, choose_timer,
    clock_state, gen_inputs, load_problem, workload_views,
)


M1_TREE = "e85a74fc5fbaab104bc9ab08f3a6aafda8a86260"
TRIAL_TREE = "982493ffb54bd03fc26bdf4158220f5d3caf6b3f"
M1_SHA256 = "ccc682421c001ef3180e2a9c5ac3f7654eba9088e80dd4770a09cea2e14b746e"
TRIAL_SHA256 = "970b4966b79fcd682f6f3f2cb7f2f4441eeda60c227ca060bc2c2bd6893b9aa0"
ROUTES = ("_one_key", "_tiny", "_single_sequence", "_packed", "_gluon_long")
M1_TINY = '''@triton.jit
def _tiny(Q, K, V, O, L, scale, S: tl.constexpr, NQ: tl.constexpr,
          NK: tl.constexpr, BN: tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1)
    group = head // 8
    key = tl.arange(0, BN)
    d = tl.arange(0, 128)
    valid = (key < NK) & (key <= token + NK - NQ)
    q = tl.load(Q + token * S[0] + head * S[1] + d * S[2]).to(tl.float32)
    k = tl.load(K + key[:, None] * S[3] + group * S[4] + d[None, :] * S[5],
                valid[:, None], 0).to(tl.float32)
    v = tl.load(V + key[:, None] * S[6] + group * S[7] + d[None, :] * S[8],
                valid[:, None], 0).to(tl.float32)
    score = tl.where(valid, tl.sum(k * q[None, :], 1) * scale, -float("inf"))
    active = token + NK >= NQ
    m = tl.where(active, tl.max(score, 0), 0.0)
    p = tl.exp2(score - m)
    z = tl.sum(p, 0)
    out = tl.sum(v * p[:, None], 0) / z
    tl.store(O + token * S[9] + head * S[10] + d * S[11], out)
    tl.store(L + token * S[12] + head * S[13], m + tl.log2(z))


'''


def m1_source(trial):
    start = trial.index("@triton.jit\ndef _tiny(")
    end = trial.index("@triton.jit\ndef _single_sequence(", start)
    return trial[:start] + M1_TINY + trial[end:]


@contextmanager
def load_m1():
    trial = Path(kernel.__file__).read_bytes()
    assert hashlib.sha256(trial).hexdigest() == TRIAL_SHA256
    source = m1_source(trial.decode()).encode()
    assert hashlib.sha256(source).hexdigest() == M1_SHA256
    with TemporaryDirectory(prefix=".m2-control-", dir=ROOT) as directory:
        path = Path(directory) / "m1_control.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("m1_control", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
            yield module
        finally:
            del sys.modules[spec.name]


def capture(module, args):
    launches = []
    original = {name: getattr(module, name) for name in ROUTES}
    try:
        for name, function in original.items():
            setattr(module, name, LaunchRecorder(function, launches))
        module.run(*args)
        torch.cuda.synchronize()
    finally:
        for name, function in original.items():
            setattr(module, name, function)
    assert len(launches) == int(args[0].shape[0] != 0), launches
    return launches[0] if launches else None


def signature(launch):
    compiled, grid = launch
    meta = compiled.metadata
    return compiled.name, grid, meta.num_warps, meta.num_stages, meta.shared


def binary_id(compiled):
    return hashlib.sha256(compiled.asm["cubin"]).hexdigest()[:16]


def verify_tiny(old, new):
    old_ir = old.asm["ttir"]
    new_ir = new.asm["ttir"]
    assert "math.exp2" in old_ir and "scf.if" not in old_ir
    before, branch = new_ir.split("scf.if", 1)
    singleton, general = branch.split("} else {", 1)
    assert "math.exp2" not in before + singleton and "math.exp2" in general
    assert "tt.reduce" in singleton
    print(f"mechanism M1={binary_id(old)} trial={binary_id(new)} "
          "singleton_exp2_path=present_on_M1,absent_on_trial", flush=True)


def strided(tensor, step):
    backing = tensor.new_empty((*tensor.shape[:-1], step * tensor.shape[-1]))
    view = backing[..., ::step]
    return view.copy_(tensor)


def ragged_expected(args, q_lengths, k_lengths):
    q, k, v = (tensor.cpu().double() for tensor in args[:3])
    scale = args[5]
    output = torch.empty(q.shape, dtype=torch.float64)
    lse = torch.full(q.shape[:2], -torch.inf, dtype=torch.float64)
    heads = torch.arange(q.shape[1]) // 8
    qs = ks = 0
    for nq, nk in zip(q_lengths, k_lengths, strict=True):
        qe, ke = qs + nq, ks + nk
        if nq and nk:
            scores = torch.einsum("qhd,khd->hqk", q[qs:qe], k[ks:ke, heads]) * scale
            visible = torch.arange(nq)[:, None] + nk - nq >= torch.arange(nk)[None, :]
            scores.masked_fill_(~visible, -torch.inf)
            lse[qs:qe] = torch.logsumexp(scores, dim=-1).T / math.log(2)
            output[qs:qe] = torch.einsum("hqk,khd->qhd", scores.softmax(dim=-1), v[ks:ke, heads])
        elif nq:
            output[qs:qe] = 0.0
        qs, ks = qe, ke
    return output.bfloat16().float(), lse.float()


def verify_ragged(device):
    maximum = 0.0
    cases = (
        ("tiny-1", (2,), (1,)), ("tiny-2", (4,), (2,)),
        ("tiny-4", (7,), (3,)), ("tiny-8", (9,), (8,)),
        ("one-key", (1,), (1,)), ("short", (22,), (17,)),
        ("packed-low", (0, 5, 3, 2), (3, 9, 2, 0)),
        ("packed-middle", (0, 521, 3, 2), (3, 93, 2, 0)),
        ("packed-high", (0, 4097, 3, 2), (3, 129, 2, 0)),
        ("empty-kv", (2, 0, 3), (0, 0, 0)),
    )
    for label, q_lengths, k_lengths in cases:
        args = synthetic(q_lengths, k_lengths, device)
        for i, step in ((0, 2), (1, 3), (2, 4), (3, 2), (4, 3), (6, 3), (7, 2)):
            args[i] = strided(args[i], step)
        args[6].fill_(float("inf"))
        args[7].fill_(float("inf"))
        expected = ragged_expected(args, q_lengths, k_lengths)
        kernel.run(*args)
        for actual, ref in zip(args[6:], expected, strict=True):
            actual = actual.cpu().float()
            finite = ref.isfinite()
            assert torch.equal(actual.isnan(), ref.isnan()), (label, "NaN locations")
            assert torch.equal(actual.isneginf(), ref.isneginf()), (label, "negative infinity locations")
            assert torch.equal(actual.isposinf(), ref.isposinf()), (label, "positive infinity locations")
            torch.testing.assert_close(actual[finite], ref[finite], atol=0.01, rtol=0.01)
            if finite.any():
                maximum = max(maximum, (actual[finite] - ref[finite]).abs().max().item())
        print(f"ragged {label} passed", flush=True)
    return maximum


def timing_pair(case, control, inputs, outputs, device, timer, pair):
    sides = (("M1", control.run), ("trial", kernel.run))
    if pair % 2:
        sides = sides[::-1]
    proto = _protocol(case)
    values = {
        label: _time_once(case["suite"], timer, run, inputs, outputs, device,
                          warmup=proto["warmup"], iters=proto["iters"], seed=proto["seed"] + pair)
        for label, run in sides
    }
    assert all(math.isfinite(value) and value > 0 for value in values.values()), values
    print(f"{case['_wl_name']} pair={pair + 1} first={sides[0][0]} "
          f"M1_ms={values['M1']:.6f} trial_ms={values['trial']:.6f}", flush=True)
    return values


def main():
    device = torch.device("cuda")
    gpu, clocks = torch.cuda.get_device_name(device), clock_state()
    assert "B200" in gpu and clocks.startswith("locked sm=1500 mem=3996 (read "), (gpu, clocks)
    problem = load_problem()
    timer, basis = choose_timer(problem["suite"])
    assert basis == BASIS_CUPTI and timer in ("cupti", "upstream"), (timer, basis)
    print(f"host={socket.gethostname()} job={os.getenv('SLURM_JOB_ID', 'driver-probe')} "
          f"gpu={gpu} clocks={clocks} triton={triton.__version__} timer={timer} basis={basis} "
          f"M1_tree={M1_TREE} trial_tree={TRIAL_TREE}", flush=True)
    by_case = []
    aggregate = {"M1": [], "trial": []}
    cases = workload_views(problem)
    with load_m1() as control:
        assert capture(kernel, synthetic((0,), (1,), device)) is None
        if not kernel._HAS_TMEM_COL_STRIDE:
            print("_gluon_long N/A: TensorMemoryLayout lacks col_stride", flush=True)
        affected = {}
        for case in cases:
            label = case["_wl_name"]
            args = [*gen_inputs(case, device), *allocate_outputs(case, device)]
            expected, family, bucket = route(args)
            old, new = capture(control, args), capture(kernel, args)
            old_sig, new_sig = signature(old), signature(new)
            assert old_sig == new_sig and new_sig[0] == expected, (label, old_sig, new_sig)
            print(f"smoke {label} route={expected}/{family}/{bucket} launch={new_sig} "
                  f"M1={binary_id(old[0])} trial={binary_id(new[0])}", flush=True)
            if expected == "_tiny":
                affected[label] = old[0], new[0]
        assert affected
        print(f"smoke completed {len(cases)}/{len(cases)} card workloads and empty-Q dispatch")
        print("PROBE PASS max_diff=n/a", flush=True)
        for old, new in affected.values():
            verify_tiny(old, new)
        print("PROBE PASS max_diff=n/a", flush=True)
        torch.manual_seed(0)
        try:
            print(f"PROBE PASS max_diff={verify_ragged(device):.8g}", flush=True)
        except AssertionError as error:
            print(f"ragged correctness failed: {error}\nPROBE FAIL max_diff=n/a", flush=True)

        for case in cases:
            inputs, outputs = gen_inputs(case, device), allocate_outputs(case, device)
            is_affected = case["_wl_name"] in affected
            pairs = [timing_pair(case, control, inputs, outputs, device, timer, i)
                     for i in range(8 if is_affected else 2)]
            for label in aggregate:
                aggregate[label].append(statistics.median(pair[label] for pair in pairs))
            if is_affected:
                by_case.append([math.log(pair["M1"] / pair["trial"]) for pair in pairs])
    point, lower, upper = paired_ci(by_case)
    print("full-card device geomean_ms " + " ".join(
        f"{label}={statistics.geometric_mean(values):.6f}" for label, values in aggregate.items()),
        flush=True)
    print(f"affected={sorted(affected)} paired speedup={point:.6f} 95% CI=[{lower:.6f}, {upper:.6f}]")
    print(f"PROBE {'PASS' if lower > 1.0 else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        print(f"M2 probe assertion failed: {error}", flush=True)
        print("PROBE FAIL max_diff=n/a")
