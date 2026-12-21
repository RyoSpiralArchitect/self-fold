"""Post-scoring check of the six-update observation. Never changes the recorded winners."""

import csv
from fractions import Fraction as Q
from itertools import permutations, product
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
POOLS = ("cedar", "birch", "pine")
KEYS = ("full", "table", "target", "losses")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def average(rows):
    return tuple(mean(col) for col in zip(*rows, strict=True))


def difference(a, b):
    return tuple(x-y for x, y in zip(a, b, strict=True))


def passes(a, b):
    full, table, target, losses = difference(a, b)
    return full > 0 and table > 0 and target >= 0 and losses <= 0


def labelled(values):
    return dict(zip(KEYS, values, strict=True))


def describe(values):
    return dict(minimum=min(values), mean=mean(values), maximum=max(values))


def evaluate():
    def read(name):
        return json.loads((HERE / name).read_bytes())

    score = read("result.json")
    first, last = (read(f"look{i}/decision.json")["choices"] for i in (1, 4))
    seeds = sorted(first)
    affected = [s for s in seeds if len(first[s]["tied"]) > 1 or len(last[s]["tied"]) > 1]
    require(len(seeds) == 8 and len(affected) == 3, "Unexpected tie structure")
    with (HERE / "candidate_outcomes.csv").open(newline="") as stream:
        values = {(r["seed"], r["pool"]): tuple(Q(r[k]) for k in KEYS)
                  for r in csv.DictReader(stream) if int(r["step"]) == 4}
    require(set(values) == set(product(seeds, POOLS)), "Missing candidates")
    blind = average(values.values())
    pools = {p: average(values[s, p] for s in seeds) for p in POOLS}

    def chosen(plan, orders):
        picks = {s: min(plan[s]["tied"], key=orders[s].index) if s in orders else plan[s]["winner"]
                 for s in seeds}
        fit = average(values[s, p] for s, p in picks.items())
        control = average(pools[p] for p in picks.values())
        return fit, control

    def reported(name):
        return tuple(Q(score["means"][name][k]) for k in KEYS)

    actual, mix = chosen(first, {})
    require(actual == reported("early4") and chosen(last, {}) == (reported("late4"), reported("mix4"))
            and blind == reported("blind4"), "Mismatch with archived results")
    earlier, later, budgets = [], [], []
    failures = {name: dict.fromkeys(KEYS, 0) for name in ("uniform", "frequency")}
    # The same priority order must break ties at both inspections of the same seed.
    for joint in product(permutations(POOLS), repeat=len(affected)):
        orders = dict(zip(affected, joint, strict=True))
        early, _ = chosen(first, orders)
        late, freq = chosen(last, orders)
        earlier.append(early)
        later.append(late)
        budgets.append(passes(late, blind) and passes(late, freq))
        for name, ref in (("uniform", blind), ("frequency", freq)):
            f, t, j, l = difference(late, ref)
            for key, fail in zip(KEYS, (f <= 0, t <= 0, j < 0, l > 0), strict=True):
                failures[name][key] += int(fail)
    require(average(later) == reported("tie_late4"), "Mismatch with uniform late ties")
    for plan, observed in ((first, earlier), (last, later)):
        expected = average(average(values[s, p] for p in plan[s]["tied"]) for s in seeds)
        require(average(observed) == expected, "Nonuniform tie weighting")
    gaps = [x[0] - y[0] for x, y in zip(earlier, later, strict=True)]
    drawwise = {s: values[s, first[s]["winner"]][0] - values[s, last[s]["winner"]][0] for s in seeds}
    require(mean(drawwise.values()) == actual[0]-reported("late4")[0], "Draws do not sum to mean")
    return dict(affected=affected, orders=len(gaps), actual_six_minus_twelve_by_seed=drawwise,
                matched_early_pool_control=labelled(mix), actual_six_minus_matched=labelled(difference(actual, mix)),
                uniform_six=labelled(average(earlier)), uniform_twelve=labelled(average(later)),
                full_six=describe([x[0] for x in earlier]), full_twelve=describe([x[0] for x in later]),
                full_six_minus_twelve=describe(gaps), twelve_passes=sum(budgets), twelve_failures=failures,
                six_higher=sum(g > 0 for g in gaps), equal=gaps.count(0), twelve_higher=sum(g < 0 for g in gaps))


if __name__ == "__main__":
    raw = (json.dumps(evaluate(), sort_keys=True, default=str, indent=2) + "\n").encode()
    path = HERE / "tie_sensitivity.json"
    if path.exists():
        require(path.read_bytes() == raw, "Tie sensitivity changed")
    else:
        path.write_bytes(raw)
    print(raw.decode().strip())
