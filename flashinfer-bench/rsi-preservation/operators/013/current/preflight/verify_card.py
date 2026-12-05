"""Verify the generated operator 013 card against the source data and board."""
import ast
import hashlib
import json
import struct
import sys
from collections import Counter
from pathlib import Path

card_path, dataset_root, board_path = map(Path, sys.argv[1:])
card = json.loads(card_path.read_text())
dataset = dataset_root / card["source"]["problem"]
source_rows = [json.loads(line) for line in (dataset / "workload.jsonl").read_text().splitlines()]
board = json.loads(board_path.read_text())
kernel = card_path.parents[2] / card["kernel_file"]
run = next(node for node in ast.parse(kernel.read_text()).body
           if isinstance(node, ast.FunctionDef) and node.name == "run")
assert card["dps"] and card["entry"] == "run"
assert [arg.arg for arg in run.args.args] == [*card["definition"]["inputs"], *card["definition"]["outputs"]]
assert board["id"] == 222
assert len(card["group"]) == len(source_rows) == len(board["workloads"]) == 48
constants = {k: v["value"] for k, v in card["definition"]["axes"].items() if v["type"] == "const"}


def read_vector(blob, name):
    header_size = int.from_bytes(blob[:8], "little")
    metadata = json.loads(blob[8:8 + header_size])[name]
    start, stop = metadata["data_offsets"]
    assert metadata["dtype"] == "I32"
    return struct.unpack_from(f"<{(stop - start) // 4}i", blob, 8 + header_size + start)


result = {}
for i, (entry, source, scoring) in enumerate(zip(card["group"], source_rows, board["workloads"], strict=True)):
    frozen = entry["workload"]
    axes = source["axes"]
    assert frozen["axes"] == axes and scoring["axes"] == {**constants, **axes}
    assert frozen["uuid"] == source["uuid"]
    assert frozen["tolerance"] == source["tolerance"] == {"allow_negative_inf": True}
    score = entry["sol_board"]
    assert entry["index"] == score["workload_index"] == i
    assert score["t_b_ms"] == scoring["baseline_latency_ms"] and score["t_sol_ms"] == scoring["sol_ms"]
    for name, original in source["inputs"].items():
        actual = frozen["inputs"][name]
        if original["type"] != "safetensors":
            assert original == actual
            continue
        source_blob = dataset_root / original["path"]
        if not source_blob.is_file():
            source_blob = dataset / original["path"]
        assert (card_path.parent / actual["path"]).read_bytes() == source_blob.read_bytes()
    blob = (card_path.parent / frozen["inputs"]["kv_indices"]["path"]).read_bytes()
    offsets = read_vector(blob, "kv_indptr")
    indices = read_vector(blob, "kv_indices")
    assert len(offsets) == axes["len_indptr"] == axes["batch_size"] + 1 and offsets[0] == 0
    assert offsets[-1] == len(indices) == axes["num_kv_indices"]
    assert all(0 <= page < axes["num_pages"] for page in indices)
    lengths = [hi - lo for lo, hi in zip(offsets, offsets[1:])]
    assert min(lengths) >= 0
    result[frozen["uuid"]] = {"name": entry["name"], "axes": axes,
                              "min_row_tokens": min(lengths), "max_row_tokens": max(lengths)}

assert len(result) == 48
print(json.dumps({"seed_sha256": hashlib.sha256(kernel.read_bytes()).hexdigest(),
                  "batches": dict(Counter(v["axes"]["batch_size"] for v in result.values())),
                  "workloads": result}, indent=2))
