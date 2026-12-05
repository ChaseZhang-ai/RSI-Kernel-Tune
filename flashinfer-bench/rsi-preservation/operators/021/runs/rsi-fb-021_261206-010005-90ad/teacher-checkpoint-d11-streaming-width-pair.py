"""Price the existing streaming vector switch on the best student tree."""

import math
import statistics

import kernel
import leaderboard as card


BASE = 16
VARIANT = 8
NOISE = 0.015
STREAMING = ("wl8", "wl9", "wl10", "wl11")


def verdict(ok, reading, note):
    print(f"PROBE {'PASS' if ok else 'FAIL'} max_diff={reading} # {note}")


def pair(problem, timer, inputs):
    protocol = card._protocol(problem)
    outputs = card.allocate_outputs(problem, "cuda")
    readings = {BASE: [], VARIANT: []}
    for width in (BASE, VARIANT, VARIANT, BASE):
        kernel._STREAMING_COLUMNS_PER_LANE = width
        readings[width].append(card._time_once(
            problem["suite"], timer, kernel.run, inputs, outputs, "cuda",
            warmup=protocol["warmup"], iters=protocol["iters"], seed=protocol["seed"],
        ))
    first = readings[VARIANT][0] / readings[BASE][0]
    second = readings[VARIANT][1] / readings[BASE][1]
    ratio = statistics.mean(readings[VARIANT]) / statistics.mean(readings[BASE])
    return ratio, first, second


def main():
    problems = card.workload_views(card.load_problem())
    workloads = {problem["_wl_name"]: problem for problem in problems}
    timer, basis = card.choose_timer(problems[0]["suite"])
    if basis != card.BASIS_CUPTI:
        verdict(False, f"basis={basis}", "control: CUPTI device span available")
        return
    if kernel._STREAMING_COLUMNS_PER_LANE != BASE:
        verdict(False, f"width={kernel._STREAMING_COLUMNS_PER_LANE}", "control: current tree has the expected streaming setting")
        return

    ratios = {}
    winners = {}
    try:
        for name in (*STREAMING, "wl0"):
            problem = workloads[name]
            correctness = []
            for width in (BASE, VARIANT):
                kernel._STREAMING_COLUMNS_PER_LANE = width
                result, sets = card.sol_correctness(problem, kernel.run, True, "cuda")
                correctness.append(result)
            correct = all(result["pass"] for result in correctness)
            max_error = max(result["max_abs"] for result in correctness)
            verdict(correct, f"{max_error:.6g}", f"control: {name} both settings pass card correctness")
            if not correct:
                continue
            try:
                ratio, first, second = pair(problem, timer, sets[0])
            except RuntimeError as error:
                print(f"{name} timing error: {error}")
                verdict(False, "n/a", f"control: {name} has both paired CUPTI readings")
                continue
            reading = f"v8_over_v16={ratio:.6f},pair1={first:.6f},pair2={second:.6f}"
            if name == "wl0":
                verdict(abs(ratio - 1) <= NOISE, reading, "control: small path unaffected by streaming switch")
            else:
                ratios[name] = ratio
                improves = max(ratio, first, second) < 1 - NOISE
                if improves:
                    winners[name] = ratio
                verdict(improves, reading, f"decisive: {name} width 8 saves >1.5% in both mirrored pairs")
    finally:
        kernel._STREAMING_COLUMNS_PER_LANE = BASE

    if len(ratios) == len(STREAMING):
        projected = math.prod(winners.values()) ** (1 / len(problems))
        all_streaming = math.prod(ratios.values()) ** (1 / len(problems))
        names = "+".join(winners) or "none"
        verdict(projected < 1 - NOISE,
                f"selective_projection={projected:.6f},all_streaming_projection={all_streaming:.6f},wins={names}",
                "decisive: per-shape wins project >1.5% group gain with unaffected workloads at parity")


if __name__ == "__main__":
    main()
