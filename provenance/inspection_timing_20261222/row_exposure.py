"""Describe the two pools' row-pair imbalance. No new choices or model calls.

Added after Brook concentrated on one pool and before reading Field
outcomes. Mask and noun differences remain even if address counts match.
"""

from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

from provenance.six_updates_20261222.depth import read_csv
from .audit import HERE, SEEDS, POOLS, check, read
from .tables import export

PAIRS = tuple(combinations(range(4), 2))


def exposures():
    samples = read_csv(HERE / "exposure.csv")
    counters, layouts = defaultdict(Counter), defaultdict(Counter)
    for row in samples:
        key = int(row["seed"]), row["pool"]
        i, j = int(row["origin"][-1]), int(row["destination"][-1])
        counters[key][i, j] += 1
        layouts[key][i, j, row["mask"]] += 1
    for seed in SEEDS:
        left, right = [counters[seed, p] for p in POOLS]
        for c in (left, right):
            check(sum(c.values()) == 12 and all(c[i, j] == c[j, i] for i, j in PAIRS), "Reciprocal sampling")
        a, b = [layouts[seed, p] for p in POOLS]
        yield dict(seed=seed, same_pairs=int(left == right), same_pairs_and_layouts=int(a == b),
                   **{f"{p}_{i}{j}": counters[seed, p][i, j] for p in POOLS for i, j in PAIRS})


def by_move():
    """Aggregate signed Cedar minus Birch differences on the same origin and destination."""
    visits = {int(r["seed"]): r for r in exposures()}
    summary = defaultdict(Counter)
    metrics = ("full", "target", "new_loss")
    for row in read_csv(HERE / "directions.csv"):
        if row["fit"] == "copy":
            continue
        pool, seed, _, step = row["fit"].split("_")
        i, j = int(row["origin"][-1]), int(row["destination"][-1])
        key = int(seed), pool, int(step[1:]), i, j
        summary[key].update(n=1, **{k: int(row[k]) for k in metrics})
    for seed, source in visits.items():
        for step in (1, 2, 6, 8):
            for i, j in sorted({k[-2:] for k in summary}):
                a, b = [summary[seed, pool, step, i, j] for pool in POOLS]
                check(a["n"] == b["n"] and a["n"] > 0, "Support mismatch")
                pair = f"{min(i,j)}{max(i,j)}"
                yield dict(seed=seed, step=step, origin=i, destination=j, n=a["n"],
                           cedar_visits=source["cedar_"+pair], birch_visits=source["birch_"+pair],
                           **{k: a[k]-b[k] for k in metrics})


def reconcile(rows):
    results = read(HERE / "result.json")
    for seed in SEEDS:
        for step in (1, 2, 6, 8):
            for name in ("full", "target", "new_loss"):
                a, b = [results["candidates"][f"{pool}_{seed}_uniform_s{step}"] for pool in POOLS]
                metric = "losses" if name == "new_loss" else name
                check(sum(r[name] for r in rows if r["seed"] == seed and r["step"] == step) ==
                      a[metric]-b[metric], "Imbalance totals")


if __name__ == "__main__":
    data = list(exposures())
    export("training_row_pairs", data)
    print("Same addresses", sum(r["same_pairs"] for r in data),
          "same joint counts", sum(r["same_pairs_and_layouts"] for r in data))
    if (HERE / "result.json").exists():
        rows = list(by_move())
        reconcile(rows)
        export("pool_differences_by_move", rows)
        for t in (1, 2, 6, 8):
            print(t, mean(sum(r["full"] for r in rows if r["step"] == t and r["seed"] == s) for s in SEEDS))
