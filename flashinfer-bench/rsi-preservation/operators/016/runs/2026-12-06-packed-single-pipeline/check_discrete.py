"""CPU schedule, address and scalar-state checks. This does not execute Triton."""
import ast
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
from itertools import accumulate, product
import json
import math
from pathlib import Path
import random
import struct
import sys

HERE = Path(__file__).resolve().parent
CARD = "tasks/rsi-fb-016/leaderboard/card/eval/leaderboard/problem.json"
SEED = "95c7a7a14bd1c4f931cac037d1e8443544bb48459df20d0b9ed590b9dfde4c55"
MT, BN = 16, 64


def source_checks(candidate_path):
    seed = (HERE / "baseline.py").read_bytes()
    candidate = candidate_path.read_bytes()
    assert sha256(seed).hexdigest() == SEED
    old = b"4096: (16, 64, 2, 4, True, True),"
    assert seed.count(old) == 1
    assert seed.replace(old, b"4096: (16, 64, 2, 4, True, False),") == candidate
    tree = ast.parse(candidate)
    fn = {n.name: ast.unparse(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name, phrases in {
        "run": ("if nq == 0:\n        return", "qo_indptr.stride(0), kv_indptr.stride(0)",
                "_descriptor_eligible(q, k, v, qo_indptr, kv_indptr, output, lse)",
                "q, k, v, qo_indptr, kv_indptr, output, lse, scale, strides"),
        "_packed": ("high = tl.maximum(0, tl.minimum(first + MT, qe) + key_len - qe)",
                    "limit = row + 1 + key_len - qe", "active_row = (row >= qs) & (row < qe)",
                    "if first < qe:", "split = 0", "for start in range(split, high, BN):",
                    "tl.where(key_len == 0, 0.0, a / z[:, None])",
                    "tl.store(O + row[:, None] * S[9] + head[:, None] * S[10] + d[None, :] * S[11], out, active_row[:, None])",
                    "tl.store(L + row * S[12] + head * S[13], m + tl.log2(z), active_row)"),
        "_attention_step": ("key_ok = col < key_len",
                            "visible = (col[None, :] < limit[:, None]) & (col[None, :] < key_len)",
                            "score = tl.where(visible, score, -float('inf'))",
                            "tl.dot(p.to(tl.bfloat16), v, a * correction[:, None])"),
    }.items():
        assert all(phrase in fn[name] for phrase in phrases), name
    return sha256(candidate).hexdigest()


def offset_blob(problem, source):
    assert source["type"] == "safetensors"
    with (problem.parent / source["path"]).open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        info = json.loads(f.read(size))[source["tensor_key"]]
        start, end = info["data_offsets"]
        f.seek(8 + size + start)
        assert info["dtype"] == "I32"
        return tuple(x[0] for x in struct.iter_unpack("<i", f.read(end - start)))


def offset_view(values, base, stride):
    storage = [None] * (base + len(values) * stride)
    storage[base::stride] = values
    return tuple(storage[base + i * stride] for i in range(len(values)))


def visits(qo, ko):
    batches = len(qo) - 1
    assert batches > 0 and len(ko) == len(qo) and qo[0] == ko[0] == 0
    counts = [(b - a + MT - 1) // MT for a, b in zip(qo, qo[1:])]
    ends = list(accumulate(counts))
    grid = (qo[-1] + (MT - 1) * batches) // MT if qo[-1] else 0
    coverage = []
    stats = Counter(grid_tiles_per_group=grid)
    for tile in reversed(range(grid)):
        seq = bisect_right(ends, tile)
        if seq == batches:
            assert not any(tile < e and e - c <= tile for e, c in zip(ends, counts))
            # No owner yields first == qe == 0 in the source reductions.
            stats["unowned_tiles"] += 1
            continue
        qs, qe = qo[seq:seq + 2]
        ks, ke = ko[seq:seq + 2]
        first = qs + MT * (tile - (ends[seq - 1] if seq else 0))
        assert qs <= first < qe
        last = min(first + MT, qe)
        high = max(0, last + ke - ks - qe)
        kl = ke - ks
        assert high <= kl
        split = max(0, first + 1 + kl - qe) // BN * BN
        assert 0 <= split <= high
        prefix = tuple(range(0, split, BN))
        suffix = tuple(range(split, high, BN))
        single = tuple(range(0, high, BN))
        assert prefix + suffix == single
        stats.update(real_tiles=1, key_blocks=len(single), seed_prefix=len(prefix),
                     seed_masked_suffix=len(suffix), partial_query_tiles=int(last - first < MT),
                     partial_key_blocks=sum(s + BN > kl for s in single))
        limits = [min(kl, max(0, r - qs + 1 + kl - (qe - qs))) for r in range(first, last)]
        assert high == limits[-1]
        for s in single:
            seed_load_end = s + BN if s < split else min(s + BN, kl)
            single_load_end = min(s + BN, kl)
            assert s < seed_load_end == single_load_end <= kl
            assert ks <= ks + s < ks + single_load_end <= ke
            for limit in limits:
                seed_visible_end = seed_load_end if s < split else max(s, min(seed_load_end, limit))
                single_visible_end = max(s, min(single_load_end, limit))
                assert seed_visible_end == single_visible_end
                if s < split:
                    assert s + BN <= limit
        for row, limit in zip(range(first, last), limits):
            coverage.append(row)
            stats["empty_kv_rows"] += kl == 0
            stats["fully_masked_nonempty_rows"] += kl > 0 and limit == 0
            stats["q_loaded_rows"] += limit > 0
        yield seq, first, last, prefix, suffix, single, limits
    assert sorted(coverage) == list(range(qo[-1]))
    yield dict(stats)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16(x):
    if math.isnan(x):
        return x
    bits, = struct.unpack("<I", struct.pack("<f", x))
    return struct.unpack("<f", struct.pack("<I", (bits + 0x7fff + (bits >> 16 & 1)) & 0xffff0000))[0]


def state(starts, mask_split, limit, values):
    m, z, a = -math.inf, 0.0, 0.0
    for start in starts:
        scores, vs = [], []
        for col in range(start, start + BN):
            score, v = values[col] if col < len(values) else (0.0, 0.0)
            scores.append(score if start < mask_split or col < limit else -math.inf)
            vs.append(v)
        nm = math.nan if any(math.isnan(s) for s in (m, *scores)) else max(m, *scores)
        base = 0.0 if nm == -math.inf else nm
        probs = [f32(2.0 ** (s - base)) for s in scores]
        correction = f32(2.0 ** (m - base))
        z = f32(z * correction + sum(probs))
        a = f32(a * correction + sum(bf16(p) * v for p, v in zip(probs, vs)))
        m = nm
    return (0.0 if not values else bf16(a / z) if z else math.nan,
            f32(m + (math.log2(z) if z else -math.inf)))


def same(a, b):
    return a == b or math.isnan(a) and math.isnan(b)


def view_fixture(q_lengths, k_lengths):
    qo = offset_view(tuple(accumulate(q_lengths, initial=0)), 1, 2)
    ko = offset_view(tuple(accumulate(k_lengths, initial=0)), 3, 3)
    n, k = qo[-1], ko[-1]
    q_shape, kv_shape, l_shape = (n, 32, 128), (k, 4, 128), (n, 32)
    views = dict(
        q=(q_shape, (8523, 261, 2), 1),
        k=(kv_shape, (1589, 391, 3), 2),
        v=(kv_shape, (1135, 277, 2), 3),
        o=(q_shape, (16931, 521, 4), 6),
        l=(l_shape, (109, 3), 7),
    )

    def address(name, *index):
        shape, strides, offset = views[name]
        assert all(0 <= i < d for i, d in zip(index, shape, strict=True))
        return offset + sum(i * s for i, s in zip(index, strides, strict=True))

    def destination(name):
        shape, strides, base = views[name]
        span = sum(max(0, d - 1) * s for d, s in zip(shape, strides))
        return bytearray(base + span + 8)

    o, l = destination("o"), destination("l")
    comparisons = Counter()
    for item in visits(qo, ko):
        if isinstance(item, dict):
            stats = item
            break
        seq, first, last, prefix, suffix, single, limits = item
        ks, ke = ko[seq:seq + 2]
        val = [(float(c % 7 - 3), float(c % 5 - 2)) for c in range(ke - ks)]
        if len(val) > 70:
            val[3] = (math.nan, 2.0)
            val[64] = (math.inf, -math.inf)
            val[69] = (-math.inf, math.nan)
            val[70] = (0.0, math.inf)
        for start in single:
            for col, g, d in product(range(start, min(start + BN, ke - ks)), range(4), (0, 127)):
                address("k", ks + col, g, d)
                address("v", ks + col, g, d)
        for row, limit in zip(range(first, last), limits, strict=True):
            lhs = state(prefix + suffix, len(prefix) * BN, limit, val)
            rhs = state(single, 0, limit, val)
            assert all(same(a, b) for a, b in zip(lhs, rhs, strict=True))
            if val and not limit:
                assert math.isnan(rhs[0]) and rhs[1] == -math.inf
            if not val:
                assert rhs == (0.0, -math.inf)
            comparisons["matched_scalar_rows"] += 1
            comparisons["nonfinite_input_rows"] += len(val) > 70
            for head in range(32):
                if limit > 0:
                    address("q", row, head, 0)
                    address("q", row, head, 127)
                la = address("l", row, head)
                assert l[la] == 0
                l[la] = 1
                for col in range(128):
                    oa = address("o", row, head, col)
                    assert o[oa] == 0
                    o[oa] = 1
    assert sum(o) == n * 32 * 128 and sum(l) == n * 32
    return dict(q_lengths=q_lengths, kv_lengths=k_lengths, o_elements_written=sum(o),
                lse_elements_written=sum(l), untouched_o_slots=len(o) - sum(o),
                untouched_lse_slots=len(l) - sum(l), **stats, **comparisons)


def main(root, candidate):
    candidate_sha = source_checks(candidate)
    problem = root / CARD
    frozen = {}
    for row in json.loads(problem.read_text())["group"]:
        i = row["index"]
        if i not in (4, 5):
            continue
        w = row["workload"]
        qo, ko = (offset_blob(problem, w["inputs"][key]) for key in ("qo_indptr", "kv_indptr"))
        assert len(qo) == len(ko) == w["axes"]["len_indptr"]
        assert qo[-1] == w["axes"]["total_q"] and ko[-1] == w["axes"]["total_kv"]
        for result in visits(qo, ko):
            pass
        frozen[i] = dict(qo_indptr=qo, kv_indptr=ko, **result,
                         seed_masked_fraction=result["seed_masked_suffix"] / result["key_blocks"])
    fixtures = [view_fixture((0, 67, 2, 0, 17, 18, 0), (5, 2, 133, 0, 0, 65, 9)),
                view_fixture((0, 0, 0), (0, 9, 0)),
                view_fixture((19,), (0,)), view_fixture((71,), (71,))]
    rng = random.Random(200)
    edge = (0, 1, 2, 15, 16, 17, 63, 64, 65, 127, 128, 129)
    for _ in range(400):
        count = rng.randint(1, 12)
        qo, ko = [tuple(accumulate(rng.choices(edge, k=count), initial=0)) for _ in range(2)]
        for _ in visits(qo, ko):
            pass
    print(json.dumps(dict(scope="discrete CPU visitation, addresses and scalar-state model",
                          seed_sha256=SEED, candidate_sha256=candidate_sha,
                          frozen=frozen, fixtures=fixtures, randomized_offset_pairs=400), indent=2))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
