"""Validate and sanitize an operator 010 B200 card result for comparison."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def read_result(job):
    verdict = json.loads((job / "result.json").read_text())
    if verdict.get("status") != "Succeeded":
        raise ValueError(f"Forge job {job.name} ended as {verdict.get('status')}")
    log = (job / "log.txt").read_text()
    marker = "=== JSON ==="
    if marker not in log:
        raise ValueError(f"Forge job {job.name} has no card verdict")
    if "GPU:       NVIDIA B200" not in log or "locked sm=1500 mem=3996 (read 1500,3996)" not in log:
        raise ValueError("B200 identity and clock readback are missing")
    return json.JSONDecoder().raw_decode(log.rsplit(marker, 1)[1].lstrip())[0]


def read_workloads(result, card):
    definition = card["definition"]["name"]
    if definition != "010_gemm_n6144_k4096" or not card["dps"]:
        raise ValueError("Unexpected operator or calling convention")
    expected = {view["name"]: view["workload"] for view in card["group"]}
    if len(expected) != 43:
        raise ValueError("Card must contain all 43 official workload definitions")
    correctness = result["correctness"]
    if not correctness["pass"] or correctness["status"] != "PASSED":
        raise ValueError(f"Card correctness is {correctness['status']}")
    passed = {row["name"] for row in correctness["workloads"] if row["status"] == "PASSED"}
    if passed != expected.keys() or len(correctness["workloads"]) != len(expected):
        raise ValueError("Correctness rows are incomplete or duplicated")
    performance = result["performance"]
    leaderboard = performance["leaderboard"]
    scoring = leaderboard["sol_board"]
    if scoring["kernel_id"] != 219 or scoring.get("clock_warning"):
        raise ValueError("SOL table or timing clock mismatch")
    if len(performance["workloads"]) != len(expected):
        raise ValueError("Timing rows are incomplete")
    rows = {}
    for block in performance["workloads"]:
        name = block["name"]
        row = block["leaderboard"]
        workload = expected[name]
        latency = block["device_median_ms"]
        score = row["sol_board"]["sol_score"]
        if (name in rows or row["definition"] != definition or row["workload"] != workload["uuid"]
                or block["axes"] != workload["axes"] or block["device_window_basis"] != "cupti_kernel_span"
                or row["sol_board"].get("clock_warning") or not math.isfinite(latency)
                or latency <= 0 or not math.isfinite(score)):
            raise ValueError(f"Invalid timing or workload identity for {name}")
        rows[name] = {"uuid": row["workload"], "axes": block["axes"],
                      "device_median_ms": latency, "local_sol": score}
    if rows.keys() != expected.keys():
        raise ValueError("The timed workloads differ from the card")
    arithmetic = statistics.mean(row["local_sol"] for row in rows.values())
    if not math.isclose(arithmetic, scoring["sol_score_mean"], abs_tol=5.1e-5):
        raise ValueError("The per-workload arithmetic mean differs from the card's score")
    return rows, arithmetic, performance["device_median_ms"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("card", type=Path)
    args = parser.parse_args()
    result = read_result(args.job)
    workloads, score, latency = read_workloads(result, json.loads(args.card.read_text()))
    print(json.dumps({
        "kernel_id": 219,
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "local_job_id": args.job.name,
        "device": "NVIDIA B200",
        "clock_lock_mhz": {"sm": 1500, "memory": 3996},
        "timing": "cupti_kernel_span",
        "local_sol": score,
        "local_geomean_ms": latency,
        "workloads_passed": len(workloads),
        "workloads_timed": len(workloads),
        "workloads": workloads,
    }, indent=2))


if __name__ == "__main__":
    main()
