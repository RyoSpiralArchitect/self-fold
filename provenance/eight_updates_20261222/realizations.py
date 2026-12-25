"""Descriptive spread if both eight-update policies actually draw a single candidate.

Added after Brook, before Field. Count only the random choices within these
eight triplets. The registered comparison of expected scores is unchanged.
"""

from collections import Counter
from itertools import product
import json
from math import prod

from .bounds import HERE, POOLS, SEEDS, average, head_to_head, require, vector


def summarize(arms, focus):
    """Both lists contain equally probable outcomes. Couple them independently."""
    full, joint = Counter(), Counter()
    for a, b in product(arms, focus):
        full["selection" if a[0] > b[0] else "concentration" if a[0] < b[0] else "tie"] += 1
        joint[head_to_head(a, b)] += 1
    n = len(arms)*len(focus)
    require(sum(full.values()) == sum(joint.values()) == n > 0, "Incomplete support")
    return dict(possibilities=n, complete=dict(full), four_conditions=dict(joint))


def analyze(result, decisions):
    by_draw = {}
    chosen, blind = [], []
    for seed in SEEDS:
        def score(pool, step, s=seed):
            return vector(result["candidates"][f"{pool}_{s}_uniform_s{step}"])

        a = [score(p, 6) for p in decisions[seed]["tied"]]
        b = [score(p, 8) for p in POOLS]
        for label, vs in (("tie6", a), ("blind8", b)):
            require(average(vs) == vector(result["paired"][seed][label]), "Mismatched draw")
        by_draw[seed] = summarize(a, b)
        chosen.append(a)
        blind.append(b)

    def totals(arrays, label):
        values = [average(v) for v in product(*arrays)]
        require(average(values) == vector(result["means"][label]), "Mismatched expectation")
        return values

    all_draws = summarize(totals(chosen, "tie6"), totals(blind, "blind8"))
    require(all_draws["possibilities"] == prod(q["possibilities"] for q in by_draw.values()), "Wrong count")
    return dict(per_draw=by_draw, eight_draw_average=all_draws)


if __name__ == "__main__":
    result = json.loads((HERE / "result.json").read_bytes())
    choices = json.loads((HERE / "look1/decision.json").read_bytes())["choices"]
    output = analyze(result, choices)
    raw = (json.dumps(output, sort_keys=True, indent=2) + "\n").encode()
    path = HERE / "realizations.json"
    if path.exists():
        require(path.read_bytes() == raw, "Realization counts changed")
    else:
        path.write_bytes(raw)
    print(output["eight_draw_average"])
