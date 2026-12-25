"""Descriptive bounds using Field outcomes only after the registered decisions."""

from collections import Counter
import csv
from fractions import Fraction as Q
from itertools import product
import json
from math import factorial, prod
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = tuple(str(k) for k in range(121711, 121719))
POOLS = ("cedar", "birch", "pine")
KEYS = ("full", "table", "target", "losses")


def require(ok, text):
    if not ok:
        raise ValueError(text)


def mean(values):
    rows = list(values)
    return tuple(sum(col, Q()) / len(rows) for col in zip(*rows, strict=True))


def eligible(x, refs):
    """Compute each component against both required controls."""
    return dict(full=all(x[0] > y[0] for y in refs),
                table=all(x[1] > y[1] for y in refs),
                target=all(x[2] >= y[2] for y in refs),
                retention=all(x[3] <= y[3] for y in refs))


def describe(rows, expected):
    require(mean(r[0] for r in rows) == expected, "Wrong expectation for this assignment set")
    checks = [(x, eligible(x, pair)) for x, pair in rows]
    valid = [x[0] for x, test in checks if all(test.values())]
    return dict(assignments=len(rows), best_full=max(x[0] for x, _ in rows),
                meets_each={k: sum(q[k] for _, q in checks) for k in checks[0][1]},
                meets_both_coverage=sum(q["full"] and q["table"] for _, q in checks),
                meets_all=len(valid), best_full_meeting_all=max(valid, default=None))


def analyze(rows, score, step):
    early = step == 2
    flag = "chose1" if early else "chose4"
    a, b, m = ("early2", "blind2", "mix2") if early else ("late4", "blind4", "mix4")

    def get(label):
        return tuple(Q(score["means"][label][k]) for k in KEYS)

    grid = {(r["seed"], r["pool"]): r for r in rows if int(r["step"]) == step}
    require(set(grid) == set(product(SEEDS, POOLS)), "Incomplete candidate grid")
    selected = []
    for s in SEEDS:
        winners = [p for p in POOLS if grid[s, p][flag] == "1"]
        require(len(winners) == 1, "Ambiguous selection")
        selected.append(winners[0])
    counts = Counter(selected)
    metrics = {k: tuple(Q(v[key]) for key in KEYS) for k, v in grid.items()}
    pool_means = {p: mean(metrics[s, p] for s in SEEDS) for p in POOLS}

    def value(picks):
        return mean(metrics[s, p] for s, p in zip(SEEDS, picks, strict=True))

    def controls(picks):
        second = get("blind4") if early else mean(pool_means[p] for p in picks)
        return get(b), second

    require(value(selected) == get(a), "Selection scores")
    require(mean(pool_means[p] for p in selected) == get(m), "Selection mix")
    winner_gate = all(eligible(value(selected), controls(selected)).values())
    require(winner_gate == score["primary"]["budget4" if early else "budget12"], "Gate mismatch")
    every, matched = [], []
    for picks in product(POOLS, repeat=len(SEEDS)):
        point = value(picks), controls(picks)
        every.append(point)
        if Counter(picks) == counts:
            matched.append(point)
    require(len(matched) == factorial(len(SEEDS)) // prod(factorial(n) for n in counts.values()),
            "Pool frequency count")
    return dict(observed_pass=winner_gate, observed_full=get(a)[0],
                with_any_counts=describe(every, get(b)),
                with_observed_counts=describe(matched, get(m)))


def main():
    with (HERE / "candidate_outcomes.csv").open(newline="") as fh:
        data = list(csv.DictReader(fh))
    require(len(data) == 2 * len(SEEDS) * len(POOLS), "Missing or duplicate candidate")
    score = json.loads((HERE / "result.json").read_bytes())
    summary = {k: analyze(data, score, n) for k, n in (("budget4", 2), ("budget12", 4))}
    raw = (json.dumps(summary, default=str, sort_keys=True, indent=2) + "\n").encode()
    path = HERE / "feasibility.json"
    if path.exists():
        require(path.read_bytes() == raw, "Bounds changed")
    else:
        path.write_bytes(raw)
    print(raw.decode().strip())


if __name__ == "__main__":
    main()
