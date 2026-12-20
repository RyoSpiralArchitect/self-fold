"""Trace initial margin pressure, gain movement and changes in physical choices."""

import argparse
from collections import Counter, defaultdict
from itertools import chain
from math import exp, isclose, log1p, sqrt
from statistics import mean

from provenance.active_edit_20261217.audit import actions, check, read, records
from provenance.donor_selection_20261217.audit import tag, unit_id
from provenance.donor_selection_20261217.summaries import export
from provenance.row_priority_20261220.audit import HERE, METHODS, POOLS, SEEDS, read_bank
from provenance.row_priority_20261220.summaries import COMPARISONS


def terms():
    cases, teachers, _, _ = read_bank("screen")
    result = defaultdict(list)
    for row in records(HERE / "screen"):
        rid = row["id"]
        key = tag(cases[rid], row)
        teacher = teachers[rid, key[-1]]["judgments"]
        signs = {q["prompt_sha256"]: 1 if q["a"] > q["b"] else -1 for q in teacher}
        for q in row["cells"]["copy"]["judgments"]:
            signed = signs[q["prompt_sha256"]] * (q["a"]-q["b"])
            role = "target" if q["row"] == key[-1] else "restore" if q["row"] == key[-2] else "untouched"
            result[unit_id(key)].append((role, q["row"], log1p(exp(1-signed)), 1/(1+exp(signed-1))))
    return result


def distance(a, b):
    x, y = [list(chain.from_iterable(chain.from_iterable(values))) for values in (a, b)]
    check(len(x) == len(y) == 336, "shape")
    return sqrt(mean((s-t)**2 for s, t in zip(x, y, strict=True)))


def fit():
    selection = read(HERE / "selection.json")
    traces = read(HERE / "fit/traces.json")
    costs = terms()
    pressure, steps = [], []
    for p in POOLS:
        for seed in SEEDS:
            label = {m: f"{p}_{seed}_{m}" for m in METHODS}
            if label["own"] not in traces:
                continue
            start = {}
            for m, k in label.items():
                vectors = selection["weights"][k]
                terms_by_role = Counter()
                for uid, weights in vectors.items():
                    check(len(costs[uid]) == 16, "both donors")
                    for role, r, loss, slope in costs[uid]:
                        terms_by_role[role+"_loss"] += weights[r]*loss/192
                        terms_by_role[role+"_slope"] += weights[r]*slope/192
                start[m] = terms_by_role
                initial = sum(v for name, v in terms_by_role.items() if name.endswith("_loss"))
                check(isclose(initial, traces[k][0]["loss_before"], abs_tol=1e-5), k)
                pressure.append(dict(pool=p, seed=seed, method=m,
                                     **{name: round(v, 10) for name, v in sorted(terms_by_role.items())},
                                     grad_norm=traces[k][0]["grad_norm"]))
            for field in ("target_loss", "target_slope"):
                check(len({x[field] for x in start.values()}) == 1, "destination priority varied")
            for a, b in COMPARISONS:
                for x, y in zip(traces[label[a]], traces[label[b]], strict=True):
                    check(x["step"] == y["step"], "step pair")
                    delta = distance(x["gain"], y["gain"])
                    steps.append(dict(pool=p, seed=seed, left=a, right=b, step=x["step"], rms=round(delta, 10),
                                      gradient_left=x["grad_norm"], gradient_right=y["grad_norm"]))
    export(HERE / "fit/pressure.csv", pressure)
    export(HERE / "fit/distance.csv", steps)


def evaluate():
    cases = {c["id"]: c for p in HERE.glob("*/candidates.json") for c in read(p)["cases"]}
    changed, detail = defaultdict(Counter), defaultdict(set)
    for row in records(HERE / "evaluate"):
        case = cases[row["id"]]
        key = tag(case, row)
        i, j = key[-2:]
        by_arm = {m: actions(case, cell) for m, cell in row["cells"].items()}
        for p in POOLS:
            for seed in SEEDS:
                for a, b in COMPARISONS:
                    left, right = f"{p}_{seed}_{a}", f"{p}_{seed}_{b}"
                    if left not in by_arm:
                        continue
                    idx = p, seed, a, b
                    for r in range(4):
                        role = "target" if r == j else "restore" if r == i else "untouched"
                        diffs = sum(x != y for x, y in zip(by_arm[left][r], by_arm[right][r], strict=True))
                        changed[idx][role] += diffs
                        changed[idx]["choices"] += 2
                        if diffs:
                            detail[idx].add(key)
    export(HERE / "choice_changes.csv", [dict(pool=p, seed=s, left=a, right=b, **counts,
           directions=len(detail[p, s, a, b])) for (p, s, a, b), counts in sorted(changed.items())])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "evaluate"))
    if cli.parse_args().stage == "fit":
        fit()
    else:
        evaluate()
