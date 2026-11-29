"""M0 launch, graph, and single-row fallback checks for the current candidate."""

from pathlib import Path
import sys
from unittest.mock import patch

from cuda.bindings import driver
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel
from eval import leaderboard as card


def describe(tensors):
    return [
        (tuple(t.shape), t.stride(), str(t.dtype), t.data_ptr() % 16)
        for t in tensors
    ]


def graph_kernel(graph):
    handle = driver.CUgraph(graph.raw_cuda_graph())
    status, _, count = driver.cuGraphGetNodes(handle)
    kernel._checked((status,))
    status, nodes, count = driver.cuGraphGetNodes(handle, count)
    kernel._checked((status,))
    if count != 1:
        return None
    return kernel._checked(driver.cuGraphKernelNodeGetParams(nodes[0]))


def check_output(label, tensors, tolerance):
    x, w, y = tensors
    values = x.float()
    inv = torch.rsqrt(values.square().mean(dim=1, keepdim=True) + 1e-6)
    expected = ((values * inv) * w.float()).to(torch.bfloat16)
    stats, fails = card.sol_error_stats(y, expected, tolerance)
    print(f"PROBE {'FAIL' if fails else 'PASS'} max_diff={stats['max_abs']} {label}")


def check_fallback(label, tensors, tolerance):
    with patch.object(kernel._strided_row, "run", wraps=kernel._strided_row.run) as launch:
        kernel.run(*tensors)
        torch.cuda.synchronize()
    observed = launch.call_count == 1 and launch.call_args.kwargs["grid"] == (1,)
    print(f"PROBE {'PASS' if observed else 'FAIL'} max_diff=n/a {label} {describe(tensors)}")
    check_output(label, tensors, tolerance)


def main():
    torch.manual_seed(0)
    problem = card.load_problem()
    device = torch.device("cuda")
    for view in card.workload_views(problem):
        name = view["_wl_name"]
        tensors = card.gen_inputs(view, device) + card.allocate_outputs(view, device)
        print(f"{name} (shape, stride, dtype, address mod 16): {describe(tensors)}", flush=True)
        kernel.run(*tensors)
        torch.cuda.synchronize()
        if tensors[0].shape[0] == 1:
            single = tensors
            tolerance = card.sol_tolerance(view)

    x, w, y = single
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    launches = []
    original_run = kernel._standard_split_row.run

    def record(*args, **kwargs):
        compiled = original_run(*args, **kwargs)
        launches.append((compiled, kwargs))
        return compiled

    with patch.object(kernel._standard_split_row, "run", record):
        with torch.cuda.graph(graph):
            kernel.run(*single)
    graph.replay()
    torch.cuda.synchronize()
    print("PROBE PASS max_diff=n/a all eight card shapes and warmed single-row graph replay")

    params = graph_kernel(graph)
    if params is None or len(launches) != 1:
        print("PROBE FAIL max_diff=n/a expected one captured standard split-row launch")
        return
    compiled, kwargs = launches[0]
    meta = compiled.metadata
    grid = (params.gridDimX, params.gridDimY, params.gridDimZ)
    block = (params.blockDimX, params.blockDimY, params.blockDimZ)
    shared = params.sharedMemBytes
    print(f"wl1 capture {compiled.name} grid={grid} block={block} cols={kwargs['COLS']} "
          f"stages={meta.num_stages} ctas_per_cluster={meta.num_ctas} pdl={meta.launch_pdl} "
          f"registers={compiled.n_regs} spills={compiled.n_spills} shared_bytes={shared}")
    topology = (
        grid == (2, 1, 1) and block == (128, 1, 1) and kwargs["COLS"] == 1024
        and meta.num_stages == 1 and meta.num_ctas == 1 and not meta.launch_pdl
        and int(params.func) == int(compiled.function)
        and shared <= 48 * 1024 and compiled.n_regs <= 255 and compiled.n_spills == 0
        and meta.global_scratch_size == 0 and meta.profile_scratch_size == 0
        and not getattr(meta, "tmem_size", 0)
    )
    print(f"PROBE {'PASS' if topology else 'FAIL'} max_diff=n/a single-row launch topology")
    check_output("single-row replay", single, tolerance)
    y.fill_(float("nan"))
    kernel.run(*single)
    check_output("single-row ordinary launch", single, tolerance)

    x.neg_()
    w.add_(0.5)
    y.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    check_output("single-row replay with changed input and weight", single, tolerance)

    for label, stride, offset in (("strided", 2, 0), ("misaligned", 1, 1)):
        views = []
        for t in single:
            storage = torch.empty(offset + stride * t.numel(), device=device, dtype=t.dtype)
            views.append(storage[offset::stride].view(t.shape))
        views[0].copy_(x)
        views[1].copy_(w)
        views[2].fill_(float("nan"))
        check_fallback(label, views, tolerance)


if __name__ == "__main__":
    main()
