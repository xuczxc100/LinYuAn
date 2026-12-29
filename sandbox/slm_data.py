"""Pure-stdlib data and heuristic baselines for SLM Phase 1."""
import collections
import random

SEEDS, TRAIN, TEST = range(5100, 5108), 1024, 512


def episodes(seed):
    """Return unique (writes, query, target) triples; writes are 'K=v;' strings."""
    rng, seen, out = random.Random(seed), set(), []
    while len(out) < TRAIN + TEST:
        keys = rng.sample("ABCDEFGH", 4)
        writes = [(k, rng.randrange(8)) for k in keys]
        writes += [(rng.choice(keys), rng.randrange(8)) for _ in range(4)]
        query = rng.choice(keys)
        row = (tuple(f"{k}={v};" for k, v in writes), f"{query}?", dict(writes)[query])
        if text(row) not in seen:
            seen.add(text(row))
            out.append(row)
    return out


def text(row):
    return "".join(row[0]) + row[1]


def shuffled_text(row, seed):
    """Same writes in a random order; the query suffix stays last. Label is unchanged."""
    writes = list(row[0])
    random.Random(seed).shuffle(writes)
    return "".join(writes) + row[1]


def heuristics(rows):
    """Accuracy of policies that do not perform latest-write lookup."""
    hits = collections.Counter()
    for writes, query, target in rows:
        values = [int(w[2]) for w in writes]
        counts = collections.Counter(values)
        best = max(counts.values())
        hits["last_value"] += values[-1] == target
        hits["most_frequent"] += next(v for v in reversed(values) if counts[v] == best) == target
        hits["first_write_of_key"] += next(int(w[2]) for w in writes if w[0] == query[0]) == target
    return {name: hits[name] / len(rows)
            for name in ("last_value", "most_frequent", "first_write_of_key")}
