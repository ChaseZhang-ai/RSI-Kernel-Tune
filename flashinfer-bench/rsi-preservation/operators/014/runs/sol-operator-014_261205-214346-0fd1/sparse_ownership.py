"""Check seed sparse output row ownership against the causal visibility rule."""
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path

from safetensors.numpy import load_file


card = Path("tasks/sol-operator-014/leaderboard/card/eval/leaderboard")
problem = json.loads((card / "problem.json").read_text())
checked = 0
for entry in problem["group"]:
    workload = entry["workload"]
    axes = workload["axes"]
    batch = axes["len_indptr"] - 1
    total = axes["total_q"]
    keys = axes["num_kv_indices"]
    if keys >= 256 or (batch == 1 and 1 <= keys <= 4):
        continue
    if batch == 1 and total == 1 and 4 < keys <= 64:
        continue

    qo = workload["inputs"]["qo_indptr"]
    ko = workload["inputs"]["kv_indptr"]
    query_start = load_file(card / qo["path"])[qo["tensor_key"]].tolist()
    key_start = load_file(card / ko["path"])[ko["tensor_key"]].tolist()
    active = min(total, keys) if batch == 1 else keys

    active_writes = Counter()
    for ordinal in range(keys - active, keys):
        request = bisect_right(key_start[:-1], ordinal) - 1
        row = query_start[request + 1] + ordinal - key_start[request + 1]
        if row >= query_start[request]:
            active_writes[row] += 1

    clear_writes = Counter()
    rows_per_tile = 4 if total < 512 else 8
    clear_rows = max(0, total - keys) if batch == 1 else total
    for tile_base in range(0, clear_rows, rows_per_tile):
        for row in range(tile_base, min(tile_base + rows_per_tile, total)):
            request = bisect_right(query_start[:-1], row) - 1
            key_length = key_start[request + 1] - key_start[request]
            if row < query_start[request + 1] - key_length:
                clear_writes[row] += 1

    for request in range(batch):
        begin, end = query_start[request:request + 2]
        key_length = key_start[request + 1] - key_start[request]
        for row in range(begin, end):
            visible_keys = key_length - (end - begin) + (row - begin) + 1
            assert active_writes[row] == (visible_keys > 0), (entry["name"], row)
            assert clear_writes[row] == (visible_keys <= 0), (entry["name"], row)
    assert len(active_writes) + len(clear_writes) == total, entry["name"]
    checked += 1
    if entry["name"] == "wl22":
        print(f"wl22: {len(active_writes)} visible rows, {len(clear_writes)} empty rows, one owner each")
print(f"{checked} sparse workload partitions checked against official input offsets")
