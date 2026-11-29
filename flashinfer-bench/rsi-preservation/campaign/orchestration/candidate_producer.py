#!/usr/bin/env python3
"""Stream distinct correctness-tested RSI commits into the B200 submission spool."""
import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import BoundedSemaphore
import subprocess
import time

from fleet_control import FLEET, ROOT, WORK, WORKERS, path_for, read, write

FRAME = ROOT / "framework"
PYTHON = "/tmp/flashinfer-011-work/venv/bin/python"
SPOOL = ROOT / "spool"
ENV = os.environ | {"PYTHONPATH": str(FRAME/"src"),
                    "PATH": "/usr/local/cuda-13.1/bin:" + os.environ["PATH"]}
COMMAND = [PYTHON, "-m", "rsi_kernel_tune"]
EXPORT_SLOTS = BoundedSemaphore(10)


def code_key(content):
    try:
        tree = ast.dump(ast.parse(content), include_attributes=False)
    except (SyntaxError, ValueError):
        return sha256(content).hexdigest()
    return sha256(tree.encode()).hexdigest()


def staged_sources(key, root):
    out = {}
    record_paths = [*root.glob("*/candidate.json"),
                    FLEET/"board/batch"/key/"ticket.json",
                    FLEET/"optimization"/key/"ticket.json",
                    FLEET/"optimization"/key/"retry/ticket.json"]
    for record in record_paths:
        candidate = read(record)
        if record.name == "ticket.json" and candidate.get("phase") != "accepted":
            continue
        path = record.with_name("submission.py")
        if path.is_file() and candidate.get("sha256"):
            content = path.read_bytes()
            if sha256(content).hexdigest() == candidate["sha256"]:
                out.setdefault(candidate["sha256"], code_key(content))
    return set(out), set(out.values())


def runs_for(key):
    log = WORK/key
    pointers = [log/"run-dir", *sorted(log.glob("rounds/*/run-dir"), reverse=True)]
    instance = Path((log/"instance").read_text().strip())
    for pointer in pointers:
        try:
            run = Path(pointer.read_text().strip())
        except FileNotFoundError:
            continue
        if run.is_relative_to(instance/".artifacts") and run.name.startswith(f"rsi-fb-{key}_"):
            yield run


def new_trials(run, key):
    path = run/"operators"/f"rsi-fb-{key}"/"student/status.jsonl"
    if not path.is_file():
        return
    rows = path.read_bytes().splitlines(keepends=True)
    seen = set()
    for line in reversed(rows):
        if not line.endswith(b"\n"):
            continue
        row = json.loads(line)
        sha = row.get("sha")
        if row.get("correctness") is True and sha and sha not in seen:
            seen.add(sha)
            yield row


def export_trial(n, run, row, root, byte_keys, code_keys):
    sha = row["sha"]
    out = subprocess.run([*COMMAND, "export", str(run), "--hardware", "B200",
                          "--correct-sha", sha], cwd=FRAME, env=ENV, text=True,
                         capture_output=True, timeout=50)
    if out.returncode:
        if "export refused:" in out.stderr:
            return {"state": "blocked", "reason": out.stderr[-600:]}
        return None
    solution = json.loads(out.stdout)
    sources = solution.get("sources") or []
    base, _, method = ((solution.get("spec") or {}).get("entry_point") or "").partition("::")
    if len(sources) != 1 or sources[0].get("path") != base or method != "run" or not base.endswith(".py"):
        return {"state": "unsupported"}
    content = sources[0]["content"].encode()
    digest = sha256(content).hexdigest()
    key = code_key(content)
    if digest in byte_keys or key in code_keys:
        return {"state": "duplicate", "sha256": digest}
    path = root/digest
    path.mkdir(exist_ok=True)
    code = path/"submission.py"
    if not code.exists():
        code.write_bytes(content)
        code.chmod(0o400)
    elif code.read_bytes() != content:
        raise ValueError("Candidate path digest changed")
    (path/"solution.json").write_text(out.stdout)
    try:
        result = subprocess.run([*COMMAND, "target", "compile-check", str(code),
                                 "--arch", "sm100", "--timeout", "75", "--json"], cwd=FRAME,
                                env=ENV, text=True, capture_output=True, timeout=90)
    except subprocess.TimeoutExpired:
        write(path/"target-check.json", {"state": "unavailable", "reason": "time limit"})
    else:
        if result.stdout.strip():
            (path/"target-check.json").write_text(result.stdout)
        else:
            write(path/"target-check.json", {"state":"unavailable","reason":result.stderr[-500:]})
        if result.returncode == 1:
            return {"state": "sm100_compile_failed", "sha256": digest}
    write(path/"candidate.json", {"worker":n,"kernel_id":n+209,"sha256":digest,
          "rsi_commit":sha,"run":str(run),"decision_id":row.get("decision_id"),
          "change":str(row.get("change") or "")[:320],
          "ready_at":datetime.now(timezone.utc).isoformat()})
    byte_keys.add(digest)
    code_keys.add(key)
    print(f"RSI {n:03d} staged {sha[:9]} {digest[:12]} for B200",flush=True)
    return {"state":"ready","sha256":digest}


def produce(n):
    key = path_for(n)
    root = SPOOL/key
    root.mkdir(exist_ok=True)
    history = root/"export-decisions"
    byte_keys, code_keys = staged_sources(key,root)
    for run in runs_for(key):
        for row in new_trials(run,key):
            marker = history/run.name/f"{row['sha']}.json"
            if marker.is_file():
                continue
            try:
                with EXPORT_SLOTS:
                    verdict = export_trial(n,run,row,root,byte_keys,code_keys)
            except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
                print(f"RSI {key} export retry {type(error).__name__}",flush=True)
                continue
            if verdict is not None:
                marker.parent.mkdir(parents=True,exist_ok=True)
                write(marker,verdict)


def watch(n):
    while True:
        try:
            produce(n)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"RSI {n:03d} producer retry {type(error).__name__}: {error}",flush=True)
        time.sleep(8)


if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=len(WORKERS)) as pool:
        list(pool.map(watch,WORKERS))
