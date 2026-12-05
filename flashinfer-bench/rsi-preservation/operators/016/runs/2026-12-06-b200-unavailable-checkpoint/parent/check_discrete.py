"""Check packed ownership, masking and the scalar seed contract on CPU."""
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
BN = 64


def offset_blob(problem, source):
    with (problem.parent / source["path"]).open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        info = json.loads(f.read(size))[source["tensor_key"]]
        start, end = info["data_offsets"]
        assert info["dtype"] == "I32"
        f.seek(8 + size + start)
        return tuple(x[0] for x in struct.iter_unpack("<i", f.read(end - start)))


def schedule(qo, ko, mt):
    batch = len(qo) - 1
    counts = [(b - a + mt - 1) // mt for a, b in zip(qo, qo[1:])]
    ends = list(accumulate(counts))
    grid = (qo[-1] + (mt - 1) * batch) // mt if qo[-1] else 0
    stats = Counter(grid_tiles_per_head_group=grid)
    rows = {}
    for tile in reversed(range(grid)):
        owners = [i for i, (end, count) in enumerate(zip(ends, counts))
                  if end - count <= tile < end]
        if not owners:
            assert batch > 1
            stats["unowned_tiles"] += 1
            continue
        seq, = owners
        qs, qe = qo[seq:seq + 2]
        ks, ke = ko[seq:seq + 2]
        first = qs + (tile - (ends[seq] - counts[seq])) * mt
        last = min(first + mt, qe) - 1
        kl = ke - ks
        split = max(0, first + 1 + kl - qe) // BN * BN
        high = max(0, last + 1 + kl - qe)
        assert qs <= first <= last < qe
        assert 0 <= split <= high <= kl
        prefix = tuple(range(0, split, BN))
        suffix = tuple(range(split, high, BN))
        stats.update(owned_tiles=1, partial_query_tiles=int(last - first + 1 < mt),
                     prefix_blocks=len(prefix), suffix_blocks=len(suffix),
                     key_blocks=len(prefix) + len(suffix),
                     partial_key_blocks=sum(s + BN > kl for s in suffix))
        for row in range(first, last + 1):
            assert row not in rows
            limit = min(kl, max(0, row - qs + 1 + kl - (qe - qs)))
            covered = 0
            for start in prefix + suffix:
                load_end = start + BN if start < split else min(start + BN, kl)
                assert ks <= ks + start < ks + load_end <= ke
                if start < split:
                    assert load_end <= limit
                visible = max(0, min(load_end, limit) - start)
                if visible:
                    assert start == covered
                    covered += visible
            assert covered == limit
            stats["empty_kv_rows"] += kl == 0
            stats["fully_masked_nonempty_rows"] += kl > 0 and limit == 0
            rows[row] = (seq, limit, prefix, suffix)
    assert sorted(rows) == list(range(qo[-1]))
    return rows, dict(stats)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16(x):
    if math.isnan(x):
        return x
    bits, = struct.unpack("<I", struct.pack("<f", x))
    return struct.unpack("<f", struct.pack("<I", (bits + 0x7fff + (bits >> 16 & 1)) & 0xffff0000))[0]


def state(row, values):
    """One scalar output lane, FP32 state, BF16 P, IEEE special values."""
    _, limit, prefix, suffix = row
    m, z, a = -math.inf, 0.0, 0.0
    for start in prefix + suffix:
        scores, vs = [], []
        for col in range(start, start + BN):
            score, v = values[col] if col < len(values) else (0.0, 0.0)
            scores.append(score if col < limit else -math.inf)
            vs.append(v)
        new_m = math.nan if any(math.isnan(s) for s in (m, *scores)) else max(m, *scores)
        base = 0.0 if new_m == -math.inf else new_m
        p = [f32(2.0 ** (s - base)) for s in scores]
        correction = f32(2.0 ** (m - base))
        z = f32(z * correction + sum(p))
        a = f32(a * correction + sum(bf16(prob) * v for prob, v in zip(p, vs)))
        m = new_m
    return (0.0 if not values else bf16(a / z) if z else math.nan,
            f32(m + (math.log2(z) if z else -math.inf)))


def same(a, b):
    return a == b or math.isnan(a) and math.isnan(b)


def fixture(ql, kl):
    def offset_view(lengths, base, stride):
        values = list(accumulate(lengths, initial=0))
        storage = [None] * (base + len(values) * stride)
        storage[base::stride] = values
        return tuple(storage[base + i * stride] for i in range(len(values)))

    qo, ko = offset_view(ql, 4, 2), offset_view(kl, 5, 3)
    seed, _ = schedule(qo, ko, 16)
    tiled, stats = schedule(qo, ko, 8)
    n, k = qo[-1], ko[-1]
    views = {
        "q": ((n, 32, 128), (8523, 261, 2), 1),
        "k": ((k, 4, 128), (1589, 391, 3), 2),
        "v": ((k, 4, 128), (1135, 277, 2), 3),
        "o": ((n, 32, 128), (16931, 521, 4), 6),
        "l": ((n, 32), (109, 3), 7),
    }

    def address(name, *index):
        shape, stride, base = views[name]
        assert all(0 <= i < d for i, d in zip(index, shape, strict=True))
        return base + sum(i * s for i, s in zip(index, stride, strict=True))

    def destination(name):
        shape, stride, base = views[name]
        span = sum(max(0, d - 1) * s for d, s in zip(shape, stride))
        return bytearray(base + span + 8)

    o, l = destination("o"), destination("l")
    for row, (seq, limit, prefix, suffix) in tiled.items():
        assert seed[row][:2] == (seq, limit)
        values = [(float(i % 7 - 3), float(i % 5 - 2)) for i in range(kl[seq])]
        expected = state(seed[row], values)
        observed = state(tiled[row], values)
        assert all(same(x, y) for x, y in zip(expected, observed))
        if not values:
            assert observed == (0, -math.inf)
        elif limit == 0:
            assert math.isnan(observed[0]) and observed[1] == -math.inf

        for start in prefix + suffix:
            for i, group, d in product(range(start, min(start + BN, kl[seq])), range(4), (0, 127)):
                address("k", ko[seq] + i, group, d)
                address("v", ko[seq] + i, group, d)
        for group, lane in product(range(4), range(8)):
            head = 8 * group + lane
            if limit:
                address("q", row, head, 0)
                address("q", row, head, 127)
            la = address("l", row, head)
            assert l[la] == 0
            l[la] = 1
            for d in range(128):
                oa = address("o", row, head, d)
                assert o[oa] == 0
                o[oa] = 1
    assert sum(o) == n * 32 * 128 and sum(l) == n * 32
    return dict(q_lengths=ql, kv_lengths=kl, finite_scalar_rows=n,
                written_O=sum(o), written_LSE=sum(l),
                untouched_O_slots=len(o) - sum(o), untouched_LSE_slots=len(l) - sum(l), **stats)


def nonfinite_model():
    # One 4096-query request reaches the largest packed bucket. At row 48,
    # the 16-row tile ends at 63, so use row 64 of the next key block with
    # an unequal KV length (+1). The 8-row tile ends at 55.
    qo, ko = (0, 4096), (0, 4097)
    seed, _ = schedule(qo, ko, 16)
    candidate, _ = schedule(qo, ko, 8)
    row = 48
    assert seed[row] == (0, 50, (), (0, 64))
    assert candidate[row] == (0, 50, (), (0,))
    cases = {}
    for component, key, value in [
        ("score", 0, math.nan), ("score", 0, math.inf), ("score", 0, -math.inf),
        ("score", 64, math.nan), ("score", 64, math.inf),
        ("V", 0, math.nan), ("V", 0, math.inf), ("V", 0, -math.inf),
        ("V", 64, math.nan), ("V", 64, math.inf), ("V", 64, -math.inf),
    ]:
        values = [(0.0, 1.0)] * ko[-1]
        values[key] = (value, 1.0) if component == "score" else (0.0, value)
        a, b = (state(rows[row], values) for rows in (seed, candidate))
        matches = [same(x, y) for x, y in zip(a, b)]
        expected_match = component != "V" or key != 64
        assert matches == [expected_match, True]
        if not expected_match:
            assert math.isnan(a[0]) and b[0] == 1.0
        cases[f"{component}[{key}]={value}"] = dict(
            seed_O_LSE=[str(x) for x in a], candidate_O_LSE=[str(x) for x in b],
            matches_O_LSE=matches)
    return dict(row=row, visible_keys=50, seed_blocks=[0, 64], candidate_blocks=[0], cases=cases)


def main(root):
    seed = (HERE / "baseline.py").read_bytes()
    candidate = (HERE / "kernel.py").read_bytes()
    assert sha256(seed).hexdigest() == SEED
    # All device code and all preexisting launch configuration tuples are byte-identical.
    assert candidate[:candidate.index(b"@triton.jit")].replace(
        b"_PACKED_MT8_STRIDES = (4096, 128, 1, 512, 128, 1, 512, 128, 1, 4096, 128, 1, 32, 1, 1, 1)\n", b""
    ) == seed[:seed.index(b"@triton.jit")]
    assert candidate[candidate.index(b"@triton.jit"):candidate.index(b"def _packed_mt8_eligible")] == (
        seed[seed.index(b"@triton.jit"):seed.index(b"def _launch_gluon")]
    )

    problem = root / CARD
    frozen = {}
    for row in json.loads(problem.read_text())["group"]:
        if row["index"] not in (4, 5):
            continue
        w = row["workload"]
        qo, ko = (offset_blob(problem, w["inputs"][key]) for key in ("qo_indptr", "kv_indptr"))
        assert qo[-1] == w["axes"]["total_q"] and ko[-1] == w["axes"]["total_kv"]
        a, a_stats = schedule(qo, ko, 16)
        b, b_stats = schedule(qo, ko, 8)
        assert {k: v[:2] for k, v in a.items()} == {k: v[:2] for k, v in b.items()}
        frozen[row["index"]] = dict(seed=a_stats, candidate=b_stats)

    fixtures = [fixture((0, 67, 2, 0, 17, 18, 0), (5, 2, 133, 0, 0, 65, 9)),
                fixture((0, 0, 0), (0, 9, 0)), fixture((19,), (0,)),
                fixture((71,), (71,)), fixture((4097,), (0,))]
    rng = random.Random(200)
    edge = (0, 1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 127, 128, 129)
    for _ in range(400):
        batch = rng.randint(1, 12)
        qo, ko = [tuple(accumulate(rng.choices(edge, k=batch), initial=0)) for _ in range(2)]
        a, _ = schedule(qo, ko, 16)
        b, _ = schedule(qo, ko, 8)
        assert {k: v[:2] for k, v in a.items()} == {k: v[:2] for k, v in b.items()}
    print(json.dumps(dict(scope="CPU discrete and scalar model of the packed path",
                          seed_sha256=SEED, candidate_sha256=sha256(candidate).hexdigest(),
                          frozen=frozen, fixtures=fixtures, randomized_offset_pairs=400,
                          nonfinite_model=nonfinite_model()), indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
