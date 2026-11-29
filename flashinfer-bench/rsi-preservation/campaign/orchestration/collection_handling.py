"""Assemble exact-score B200 kernels and evaluate the official FlashInfer collection."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time
from zipfile import ZIP_DEFLATED, ZipFile

from fleet_control import FLEET, ROOT, read, result_sources, valid_source, write
from rsi_kernel_tune.board.client import BoardError, RateLimited
from rsi_kernel_tune.board.policy import is_terminal

ROUNDS = ROOT / "collection-rounds"


def official_score(result):
    score = result.get("verified_sol")
    if score is None:
        score = result.get("reported_sol")
    return score if isinstance(score, (int,float)) and 0 <= score <= 1 else None


def selection():
    manifest = read(FLEET / "collection/provisional-manifest.json").get("kernels", {})
    if len(manifest) != 26:
        raise ValueError("Missing 26-operator FlashInfer manifest")
    entries = {}
    for name, original in sorted(manifest.items()):
        n = original["worker"]
        if Path(name).name != name or n not in range(1,27):
            raise ValueError("Invalid FlashInfer manifest entry")
        base = FLEET / "board/batch" / f"{n:03d}" / "submission.py"
        if not valid_source(original, base):
            base = ROUNDS / "fallback" / (original["sha256"] + ".py")
            if not valid_source(original, base):
                with ZipFile(FLEET / "collection/flashinfer-bench-provisional.zip") as bundle:
                    source = bundle.read(f"{name}/submission.py")
                if sha256(source).hexdigest() != original["sha256"]:
                    raise ValueError("Archived FlashInfer source does not match its manifest")
                base.parent.mkdir(parents=True, exist_ok=True)
                base.write_bytes(source)
        available = [(r, p) for r, p in result_sources(n)
                     if official_score(r) is not None and valid_source(r,p)]
        if available:
            r, picked = max(available, key=lambda t: (t[0].get("verified_sol") is not None,
                           official_score(t[0]), t[0].get("id") or 0))
        else:
            r, picked = original, base
        entries[name] = (picked, {"worker":n,"sha256":r["sha256"],"submission":r.get("id"),
                                  "score":official_score(r),"full":r.get("verified_sol") is not None})
    return entries


def stage(entries):
    names = {n: v[1] for n,v in entries.items()}
    fingerprint = sha256(json.dumps({n:v["sha256"] for n,v in names.items()},
                                    sort_keys=True).encode()).hexdigest()
    directory = ROUNDS / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    bundle = directory / "submission.zip"
    if not bundle.exists():
        temporary = directory/"submission.tmp"
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as output:
            for name, (path, rec) in entries.items():
                source = path.read_bytes()
                if sha256(source).hexdigest() != rec["sha256"]:
                    raise ValueError("Selected collection source changed")
                output.writestr(f"{name}/submission.py", source)
        temporary.replace(bundle)
        write(directory/"manifest.json", {"kernels": names})
    return directory, bundle


def poll_collection(directory, client, ticket, leader):
    path = directory/"result.json"
    result = read(path)
    sid = ticket["submission_id"]
    if not is_terminal(result.get("status")):
        raw = client.get_submission(sid)
        result = {k:raw.get(k) for k in ("id", "status", "is_correct", "is_disqualified",
                  "gpu_type", "evaluation_stack_version", "submission_mode")}
        if raw.get("gpu_type") == "B200" and raw.get("evaluation_stack_version") == "v1.1":
            score = raw.get("sol_score")
            if isinstance(score, (int,float)) and result["status"] == "COMPLETED" and not result["is_disqualified"]:
                result["reported_sol"] = score
                result["verified_sol"] = score if raw.get("is_correct") is True else None
        result.update(collection=4, checked_at=datetime.now(timezone.utc).isoformat())
        write(path, result)
        if is_terminal(result.get("status")):
            print(f"FlashInfer B200 collection {sid}: {result['status']} SOL={official_score(result)}",
                  flush=True)
    possible = official_score(result)
    publication = read(directory/"publication.json")
    if (result.get("is_correct") is True and possible is not None and leader is not None and
        round(possible,6) > round(leader,6) and not publication.get("state") and
        result.get("submission_mode") != "public"):
        # Save intent first so an interrupted request cannot be blindly duplicated.
        state = directory / "publication.json"
        write(state, {"state":"publishing","submission_id":sid,"score":possible,"leader":leader})
        try:
            client.make_public(sid)
        except BoardError as error:
            write(state, {"state":"needs_review","submission_id":sid,"http_status":error.status})
        else:
            write(state, {"state":"public","submission_id":sid,"score":possible,"leader":leader})
            print(f"Published verified FlashInfer B200 collection {sid} above {leader:.6f}", flush=True)
    return is_terminal(result.get("status"))


def collection_estimate(chosen):
    # FlashInfer collection 107101 counted only complete per-operator passes.
    return sum(r["score"] or 0 for _, r in chosen.values() if r["full"]) / len(chosen)


def tick_collection(client, coordinator_free):
    leader = read(FLEET/"board/public.json").get("collection", {}).get("sol_score")
    running = False
    for tf in sorted(ROUNDS.glob("*/ticket.json")):
        t = read(tf)
        if t.get("phase") in ("sending", "needs_review"):
            # An accepted upload may have lost its HTTP response.
            running = True
        if t.get("phase") == "accepted":
            running |= not poll_collection(tf.parent, client, t, leader)
    if running or coordinator_free <= 0:
        return False
    chosen = selection()
    total = collection_estimate(chosen)
    if total <= 0:
        return False
    directory, bundle = stage(chosen)
    tf = directory/"ticket.json"
    ticket = read(tf)
    if ticket.get("phase") not in (None,"rate_limited") or time.time()<ticket.get("retry_at",0):
        return False
    report = {"phase":"sending","selection_mean":total}
    write(tf, report)
    try:
        response = client.submit_collection(4, bundle, gpu_type="B200", mode="private")
    except RateLimited as error:
        report.update(phase="rate_limited", retry_at=time.time()+max(45,error.retry_after_s or 0))
    except BoardError as error:
        report.update(phase="needs_review", http_status=error.status)
    else:
        sid = response.get("submission_id") or response.get("id")
        report.update(phase="accepted" if sid else "needs_review", submission_id=int(sid) if sid else None)
    write(tf,report)
    print(f"FlashInfer B200 collection {report['phase']} {report.get('submission_id') or ''}", flush=True)
    return report["phase"] == "accepted"
