"""Descriptive distance of hindsight successes from the sealed sets of minima.

Each assignment induces its own frequency comparator. Do not select or
evaluate a new policy. The distance ignores changes within a tied set.
"""

from collections import Counter
from itertools import product
import json

from .bounds import HERE, SEEDS, POOLS, average, gate, require, vector
from .tables import export


def distance(picks, decisions):
    return sum(k not in decisions[s]["tied"] for s, k in zip(SEEDS, picks, strict=True))


def summarize(result, decisions, bounds):
    fits = {(s, p): vector(result["candidates"][f"{p}_{s}_uniform_s6"]) for s, p in product(SEEDS, POOLS)}
    pools = {p: average(fits[s, p] for s in SEEDS) for p in POOLS}
    blind, focus = (vector(result["means"][k]) for k in ("blind6", "blind8"))
    by_gap = [Counter() for _ in range(len(SEEDS)+1)]
    passing = []
    for picks in product(POOLS, repeat=len(SEEDS)):
        gap = distance(picks, decisions)
        actual = average(fits[s, k] for s, k in zip(SEEDS, picks, strict=True))
        matched = average(pools[k] for k in picks)
        wins = gate(actual, focus)
        passed = wins and gate(actual, blind) and gate(actual, matched)
        by_gap[gap].update(assignments=1, beats_concentration=wins, joint=passed)
        if passed:
            passing.append((gap, picks))
    require(sum(c["assignments"] for c in by_gap) == bounds["unrestricted"]["assignments"] and
            len(passing) == bounds["unrestricted"]["joint"], "Agreement with enumeration")
    require(by_gap[0]["assignments"] == bounds["tie_choices"]["assignments"] and
            by_gap[0]["joint"] == bounds["tie_choices"]["joint"], "Expected tie set")
    summary = [dict(non_minima=i, **counts) for i, counts in enumerate(by_gap) if counts["assignments"]]
    closest = []
    if passing:
        minimum = min(g for g, _ in passing)
        for k, picks in enumerate([ps for n, ps in passing if n == minimum], 1):
            for seed, pool in zip(SEEDS, picks, strict=True):
                alerts = decisions[seed]["alerts"]
                closest.append(dict(assignment=k, seed=seed, pool=pool,
                                    minimum=int(pool in decisions[seed]["tied"]),
                                    excess_flags=alerts[pool]-min(alerts.values())))
    return summary, closest


if __name__ == "__main__":
    data = json.loads((HERE / "result.json").read_bytes())
    choices = json.loads((HERE / "look1/decision.json").read_bytes())["choices"]
    totals = json.loads((HERE / "bounds.json").read_bytes())
    summary, closest = summarize(data, choices, totals)
    export("choice_distance", summary)
    if closest:
        export("closest_hindsight", closest)
    print(summary)
