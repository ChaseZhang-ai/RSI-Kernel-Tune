#!/usr/bin/env python3
"""Resume one native RSI teacher/student cycle per FlashInfer operator."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
FLEET = ROOT.parent
WORKERS = range(1, 27)
WORK = ROOT / "logs"
TMUX = ["tmux", "-L", "rsi-fleet"]
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "CANCELED", "TIMEOUT", "TIMED_OUT", "REJECTED"}


def read(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def write(path, value):
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def path_for(n):
    return f"{n:03d}"


def result_sources(n):
    key = path_for(n)
    if n == 1:
        path = FLEET / "board/account.json"
        for r in read(path).get("results", []):
            if r.get("kernel_id") == n+209:
                yield r, FLEET / "board/001/submission.py"
    for p in [FLEET / "board/batch" / key, FLEET / "optimization" / key,
              FLEET / "optimization" / key / "retry",
              *sorted((ROOT / "spool" / key).glob("*/"))]:
        r = read(p / "result.json")
        if r:
            yield r, p / "submission.py"
    collection = FLEET / "collection"
    for r in read(collection/"private-b200-result.json").get("operators", []):
        if r.get("worker") == n:
            path = FLEET / "board/batch" / key / "submission.py"
            yield r, path


def candidate_strength(r):
    full = r.get("verified_sol")
    expected = r.get("expected") or 1
    timed = r.get("timed") or 0
    reported = r.get("reported_sol")
    return (full is not None, full if full is not None else (reported if reported is not None else 0),
            timed/expected, r.get("id") or 0)


def valid_source(r, file):
    expected = r.get("sha256")
    return expected and file.is_file() and sha256(file.read_bytes()).hexdigest() == expected


def feedback(n, target, score, terminal, task):
    rows = sorted(result_sources(n), key=lambda x: x[0].get("id") or 0, reverse=True)
    rows = [(r, source) for r, source in rows if r.get("status") in TERMINAL or
            r.get("verified_sol") is not None]
    best = max((item for item in rows if valid_source(*item)),
               key=lambda item: candidate_strength(item[0]), default=None)
    card = task / "leaderboard/card"
    if best:
        seed, code = best
        kernel = card / "kernel.py"
        new_code = code.read_bytes()
        if new_code != kernel.read_bytes():
            (card / "prior" / "submission.py").write_bytes(new_code)
            kernel.write_bytes(new_code)
    else:
        seed = {}
    body = {
        "operator": n, "official_b200_kernel_id": n+209, "public_b200_leader": target,
        "campaign_best_b200_sol": score, "seed_submission_id": seed.get("id"),
        "previous_rsi_round": terminal,
        "pending_or_in_flight_trials": pending_trials(n),
        "generation": 1 + sum(1 for _ in (WORK/path_for(n)/"rounds").glob("*/run-dir")),
        "recent_rsi_variants": recent_variants(n),
        "previous_official_b200_evaluations": [{
            "id": r.get("id"), "status": r.get("status"), "timed": r.get("timed"),
            "expected": r.get("expected"), "full_sol": r.get("verified_sol"),
            "reported_sol": r.get("reported_sol"), "failed_workloads": r.get("failed_workloads", []),
            "source_sha256": r.get("sha256"),
        } for r, _ in rows[:12]],
    }
    write(card / "prior" / "B200_CAMPAIGN.json", body)


def recent_variants(n):
    rows = []
    for path in (ROOT/"spool"/path_for(n)).glob("*/candidate.json"):
        candidate = read(path)
        result = read(path.with_name("result.json"))
        rows.append({"decision_id": candidate.get("decision_id"), "change": candidate.get("change"),
                     "source_sha256": candidate.get("sha256"), "prepared_at": candidate.get("ready_at"),
                     "official_submission": result.get("id"), "official_score": result.get("reported_sol")})
    return sorted(rows, key=lambda row: row["prepared_at"] or "", reverse=True)[:24]


def feedback_result(r):
    return {"id":r.get("id"),"status":r.get("status"),"sol_score":r.get("reported_sol",r.get("verified_sol")),
            "timed":r.get("timed"),"expected":r.get("expected"),
            "failed_workloads":[{"uuid":w.get("uuid"),"status":w.get("status")}
                                for w in r.get("failed_workloads",[])]}


def refresh_feedback(n, work, target, best, results):
    trials = pending_trials(n)
    current = [r for r, _ in results if r.get("status") in TERMINAL or r.get("verified_sol") is not None]
    latest = sorted(current, key=lambda r: r.get("id") or 0, reverse=True)[:4]
    incomplete = max((r for r in current if r.get("verified_sol") is None and
                      r.get("failed_workloads") and isinstance(r.get("reported_sol"), (float,int))),
                     key=lambda r:(r["reported_sol"], r.get("id") or 0),default=None)
    payload = {"operator":n, "public_b200_leader":target, "best_full_b200_sol":best,
               "hardware_policy":read(ROOT/"b200-capacity-policy.json"),
               "pending_or_in_flight_trials":trials,
               "best_incomplete_official_trial":feedback_result(incomplete) if incomplete else None,
               "recent_official_b200_results":[feedback_result(r) for r in latest]}
    path = work/"b200-live.json"
    if read(path) != payload:
        write(path,payload)


def previous_round(work, key):
    marker = work / "run-dir"
    if not marker.is_file():
        return {}
    run = Path(marker.read_text().strip())
    confirmation = read(run/"operators"/f"rsi-fb-{key}"/"best_confirmation.json")
    return {"stop": read(run/"run.json").get("stop"),
            "rsi_commit": confirmation.get("sha")}


def pending_trials(n):
    out = []
    for path in (ROOT/"spool"/path_for(n)).glob("*/candidate.json"):
        candidate = read(path)
        ticket = read(path.with_name("ticket.json"))
        result = read(path.with_name("result.json"))
        if result.get("status") in TERMINAL or ticket.get("phase") == "needs_review":
            continue
        out.append({"source_sha256": candidate.get("sha256"),
                    "rsi_commit": candidate.get("rsi_commit"),
                    "decision_id": candidate.get("decision_id"),
                    "change": candidate.get("change"),
                    "submission_id": ticket.get("submission_id"),
                    "state": result.get("status") or ticket.get("phase") or "ready",
                    "ready_at": candidate.get("ready_at")})
    return sorted(out, key=lambda row: row["ready_at"] or "", reverse=True)[:24]


def launch(n, key, work, task, evidence):
    marker = work/"run-dir"
    if marker.exists():
        old = Path(marker.read_text().strip())
        archive = work/"rounds"/old.name
        archive.mkdir(parents=True, exist_ok=True)
        for name in ("run-dir", "run.log", "new.log", "started", "exit"):
            p = work/name
            if p.is_file():
                p.rename(archive/name)
    feedback(n, *evidence, task)
    instance = task.parent.parent
    session = f"fi-rsi-{key}"
    subprocess.run([*TMUX, "new-session", "-d", "-s", session, "-c", str(instance),
                    str(ROOT/"bin/run-framework"), key, str((n-1)%4)], check=True, timeout=12)
    print(f"RSI {key} resumed", flush=True)


def tick():
    if (ROOT / "paused.json").is_file():
        return
    output = subprocess.check_output([*TMUX,"list-sessions","-F","#{session_name}"], text=True, timeout=10)
    sessions = set(output.splitlines())
    status = read(FLEET/"status.json")
    current = {r["worker"]:r for r in status.get("workers", [])}
    public = read(FLEET/"board/public.json")
    quota = read(ROOT/"quota.json")
    out = {}
    for n in WORKERS:
        key = path_for(n)
        work = WORK/key
        row = current.get(n, {})
        target = public.get("kernels", {}).get(str(n), {}).get("sol_score")
        results = list(result_sources(n))
        scr = max((r["verified_sol"] for r, _ in results
                   if r.get("verified_sol") is not None), default=None)
        score = row.get("verified_campaign_sol") if scr is None else max(scr, row.get("verified_campaign_sol") or 0)
        refresh_feedback(n, work, target, score, results)
        if f"fi-rsi-{key}" in sessions:
            reason = "running"
        elif isinstance(target, (int,float)) and isinstance(score, (int,float)) and round(score,6)>=round(target,6):
            reason = "at_leading_b200_score"
        else:
            instance = Path((work/"instance").read_text().strip())
            task = instance/f"tasks/rsi-fb-{key}"
            terminal = previous_round(work, key)
            try:
                launch(n, key, work, task, (target, score, terminal))
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"RSI {key} restart issue: {error}", flush=True)
                reason = "restart_retry"
            else:
                reason = "started"
        out[key] = {"state":reason, "official_best_sol":score, "public_leader_sol":target}
    write(ROOT/"continuous-status.json", {"checked_at":datetime.now(timezone.utc).isoformat(),
          "submission_slots_available":quota.get("available"),"operators":out})


if __name__ == "__main__":
    while True:
        try:
            tick()
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            print(f"Scheduler retry: {error}", flush=True)
        time.sleep(3)

