#!/usr/bin/env python3
"""Dispatch distinct RSI-confirmed candidates on the matching NVIDIA accounts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
FLEET = ROOT.parent
SPOOL = ROOT / "spool"
sys.path.insert(0, str(FLEET))
spec = importlib.util.spec_from_file_location("batch", FLEET / "board-batch.py")
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)
board = batch.board
from collection_handling import tick_collection
SLOT_BY_WORKER = {worker: slot for slot, pair in enumerate(batch.PAIRS, 1) for worker in pair}


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def ready_candidates():
    for path in sorted(SPOOL.glob("*/*/candidate.json")):
        parent = path.parent
        t = read(parent / "ticket.json")
        if t.get("phase") in (None, "rate_limited") and time.time() >= t.get("retry_at", 0):
            yield parent, read(path)


def capacity(account):
    slot, client, uid = account
    try:
        active, count, limit = board.capacity(client, uid, client.me())
        return slot, {"in_flight": count, "limit": limit, "free": max(0, limit - count),
                     "active": [{"id": r.get("id"), "kernel_id": r.get("kernel_id"),
                                 "status": r.get("status")} for r in active.values()]}
    except (batch.BoardError, KeyError, ValueError, RuntimeError) as e:
        return slot, {"error": type(e).__name__, "http_status": getattr(e, "status", None)}


def try_submit(account, path, info):
    slot, client, uid = account
    src = path / "submission.py"
    if sha256(src.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("candidate digest changed")
    ticket_path = path / "ticket.json"
    ticket = {**info, "slot": slot, "user_id": uid, "phase": "sending", "requested_at": batch.utc_time()}
    board.write_json(ticket_path, ticket)
    try:
        data = client.submit_kernel(info["kernel_id"], src, gpu_type="B200", mode="private")
    except batch.RateLimited as e:
        ticket.update(phase="rate_limited", retry_at=time.time() + max(30, e.retry_after_s or 0))
    except batch.BoardError as e:
        ticket.update(phase="needs_review", error=type(e).__name__, http_status=e.status)
    else:
        sid = data.get("submission_id") or data.get("id")
        ticket.update(phase="accepted" if sid else "needs_review", submission_id=int(sid) if sid else None)
    board.write_json(ticket_path, ticket)
    print(f"slot {slot:02d} RSI operator {info['worker']:03d} {ticket['phase']} "
          f"{ticket.get('submission_id') or ''}", flush=True)
    return ticket["phase"]


def dispatch(accounts, limits, pool):
    pending = dict(ready_candidates())
    active = Counter(row.get("kernel_id") for cap in limits.values() for row in cap.get("active", []))
    blocked = set()
    while pending:
        selected = {}
        eligible = [slot for slot in sorted(accounts)
                    if limits.get(slot, {}).get("free", 0) and slot not in blocked]
        for owned in (True, False):
            for slot in eligible:
                if slot in selected:
                    continue
                choices = (path for path, info in pending.items()
                           if not owned or SLOT_BY_WORKER[info["worker"]] == slot)
                path = min(choices, key=lambda p: (active[pending[p]["kernel_id"]],
                           pending[p]["ready_at"]), default=None)
                if path is None:
                    continue
                info = pending.pop(path)
                active[info["kernel_id"]] += 1
                selected[slot] = (path, info)
        if not selected:
            return
        def upload(slot):
            path, info = selected[slot]
            try:
                return slot, try_submit(accounts[slot], path, info)
            except (OSError, ValueError, KeyError) as error:
                print(f"slot {slot:02d} upload retry {type(error).__name__}", flush=True)
                return slot, "error"
        for slot, phase in pool.map(upload, selected):
            if phase == "accepted":
                limits[slot]["free"] -= 1
                limits[slot]["in_flight"] += 1
            else:
                blocked.add(slot)


def poll_result(item):
    path, t, client = item
    try:
        evaluation = client.get_submission(t["submission_id"])
        result = board.result_summary(client, t["submission_id"], evaluation=evaluation)
        official = evaluation.get("sol_score")
        if evaluation.get("gpu_type") == "B200" and evaluation.get("evaluation_stack_version") == "v1.1":
            result["reported_sol"] = official if isinstance(official, (int,float)) and 0 <= official <= 1 else None
        rows = evaluation.get("benchmark_results") or []
        result["failed_workloads"] = [
            {"uuid": row.get("workload_uuid"), "status": row.get("status"),
             "detail": str(row.get("error_message") or row.get("error") or row.get("message") or "")[:240]}
            for row in rows if row.get("status") not in (None,"PASSED","PASS") or
            not isinstance(row.get("latency_ms"), (float,int)) or row["latency_ms"] <= 0
        ]
        result["workload_status_counts"] = dict(Counter(str(row.get("status")) for row in rows))
        result.update(worker=t["worker"], sha256=t["sha256"], checked_at=batch.utc_time(),
                      details_checked=True)
        board.write_json(path, result)
        if batch.is_terminal(result.get("status")):
            print(f"RSI operator {t['worker']:03d} result {t['submission_id']} "
                  f"{result['timed']}/{result['expected']} SOL={result['verified_sol']}", flush=True)
    except (batch.BoardError, OSError, KeyError, ValueError) as e:
        print(f"submission {t['submission_id']} poll {type(e).__name__}", flush=True)


def main():
    payload = json.loads(sys.stdin.readline())
    if not isinstance(payload, list) or len(payload) != 14 or len(set(payload)) != 14:
        raise ValueError("Expected 14 distinct credentials in slot order")
    with ThreadPoolExecutor(max_workers=14) as pool:
        accounts = {}
        used_ids = set()
        for slot, client, uid in pool.map(batch.authorize, enumerate(payload, 1)):
            expected = {692} if slot == 14 else {
                batch.ticket_for(worker).get("user_id") for worker in batch.PAIRS[slot - 1]
            }
            if client and expected == {uid} and uid not in used_ids:
                accounts[slot] = (slot, client, uid)
                used_ids.add(uid)
        del payload
        print(f"Verified {len(accounts)} distinct SOL-ExecBench accounts", flush=True)
        last_capacity = 0
        limits = {}
        poll_after = {}
        while accounts:
            now = time.monotonic()
            has_ready = any(ready_candidates())
            if now-last_capacity >= (7 if has_ready else 25):
                limits = dict(pool.map(capacity, accounts.values()))
                last_capacity = now
                dispatch(accounts, limits, pool)
            ticket_paths = sorted(SPOOL.glob("*/*/ticket.json"))
            tickets = [read(path) for path in ticket_paths]
            checks = []
            for path, info in zip(ticket_paths, tickets):
                result = path.with_name("result.json")
                previous = read(result)
                sid = info.get("submission_id")
                if (info.get("phase") == "accepted" and info.get("slot") in accounts
                    and now >= poll_after.get(sid, 0)
                    and (not batch.is_terminal(previous.get("status")) or not previous.get("details_checked"))):
                    poll_after[sid] = now + 18
                    checks.append((result, info, accounts[info["slot"]][1]))
            if checks:
                list(pool.map(poll_result, checks))
            if 14 in accounts and (now-last_capacity < 5 or (ROOT/"collection-rounds").is_dir()):
                try:
                    coordinator = limits.get(14, {})
                    available = coordinator.get("free",0) if now-last_capacity < 5 else 0
                    if tick_collection(accounts[14][1], available):
                        coordinator["free"] -= 1
                        coordinator["in_flight"] += 1
                except (batch.BoardError, OSError, KeyError, ValueError, RuntimeError) as e:
                    print(f"Collection retry: {type(e).__name__} HTTP {getattr(e, 'status', None)}", flush=True)
            board.write_json(ROOT / "quota.json", {"checked_at": batch.utc_time(), "quota_checked_monotonic": last_capacity,
                "accounts": limits, "verified_accounts": len(accounts),
                "available": sum(x.get("free", 0) for x in limits.values()),
                "in_flight": sum(x.get("in_flight", 0) for x in limits.values()),
                "limit": sum(x.get("limit", 0) for x in limits.values()),
                "ready_count": sum(1 for _ in ready_candidates()), "tickets": tickets,
                "operators": [read(p) for p in sorted(SPOOL.glob("*/*/result.json"))]})
            time.sleep(5)


if __name__ == "__main__":
    main()
