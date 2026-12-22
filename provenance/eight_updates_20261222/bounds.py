"""Hindsight limits of choosing one six-step fit per draw. No feedback to the selector."""

from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from math import factorial, prod
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = tuple(str(i) for i in range(121711, 121719))
POOLS = ("cedar", "birch", "pine")
KEYS = ("full", "table", "target", "losses")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def vector(row):
    return tuple(Q(row[k]) for k in KEYS)


def average(rows):
    rows = list(rows)
    require(rows, "No assignments")
    return tuple(sum(values, Q()) / len(rows) for values in zip(*rows, strict=True))


def gate(a, b):
    return a[0] > b[0] and a[1] > b[1] and a[2] >= b[2] and a[3] <= b[3]


def head_to_head(a, b):
    if gate(a, b):
        return "selection"
    if gate(b, a):
        return "concentration"
    return "tie" if a == b else "tradeoff"


def describe(rows, expected, observed, blind, focus):
    require(average(a for a, _ in rows) == expected, "Assignment mean")
    counts = Counter(head_to_head(a, focus) for a, _ in rows)
    valid = [a for a, mix in rows if gate(a, blind) and gate(a, mix) and gate(a, focus)]
    both = [a for a, _ in rows if a[0] > focus[0] and a[1] > focus[1]]
    both_target = [a for a in both if a[2] >= focus[2]]
    return dict(assignments=len(rows),
                full_min=min(a[0] for a, _ in rows), full_max=max(a[0] for a, _ in rows),
                at_least_primary_full=sum(a[0] >= observed[0] for a, _ in rows),
                above_focus_full=sum(a[0] > focus[0] for a, _ in rows),
                above_focus_full_and_table=len(both),
                also_nonworse_target=len(both_target),
                also_nonworse_losses=sum(a[3] <= focus[3] for a in both_target),
                nonworse_focus_target=sum(a[2] >= focus[2] for a, _ in rows),
                nonworse_focus_losses=sum(a[3] <= focus[3] for a, _ in rows),
                against_focus={k: counts[k] for k in ("selection", "concentration", "tie", "tradeoff")},
                beats_both_step6_controls=sum(gate(a, blind) and gate(a, mix) for a, mix in rows),
                joint=len(valid), best_full_passing_joint=max((v[0] for v in valid), default=None))


def analyze(result, decisions):
    actual = tuple(decisions[s]["winner"] for s in SEEDS)
    minima = tuple(tuple(decisions[s]["tied"]) for s in SEEDS)
    frequencies = Counter(actual)
    scores = {(s, p): vector(result["candidates"][f"{p}_{s}_uniform_s6"])
              for s, p in product(SEEDS, POOLS)}
    pool_means = {p: average(scores[s, p] for s in SEEDS) for p in POOLS}
    means = {k: vector(v) for k, v in result["means"].items()}
    blind, focus, selected = means["blind6"], means["blind8"], means["selected6"]
    primary = means["tie6"]

    def point(picks):
        return (average(scores[s, p] for s, p in zip(SEEDS, picks, strict=True)),
                average(pool_means[p] for p in picks))

    require(point(actual) == (selected, means["mix6"]), "Observed selection")
    require(result["fixed_choice"]["against_focus"] == head_to_head(selected, focus), "Head-to-head")
    require(result["fixed_choice"]["joint"] ==
            all(gate(selected, b) for b in (blind, means["mix6"], focus)), "Joint criterion")

    every, tied, matched = [], [], []
    for picks in product(POOLS, repeat=len(SEEDS)):
        v = point(picks)
        every.append(v)
        if all(p in m for p, m in zip(picks, minima, strict=True)):
            tied.append(v)
        if Counter(picks) == frequencies:
            matched.append(v)
    require(len(tied) == prod(map(len, minima)), "Tied assignments")
    require(average(m for _, m in tied) == means["tie_mix6"], "Expected pool frequencies")
    require(len(matched) == factorial(len(SEEDS)) // prod(factorial(n) for n in frequencies.values()),
            "Frequency-matched assignments")
    require(all(m == means["mix6"] for _, m in matched), "Unstable pool frequencies")
    require(result["primary"]["against_focus"] == head_to_head(primary, focus), "Tie-averaged verdict")
    require(result["primary"]["joint"] ==
            all(gate(primary, b) for b in (blind, means["tie_mix6"], focus)), "Tie-averaged criterion")
    # Optimize each metric separately over the 8 choices. These bounds also apply
    # to randomized whole-fit selection, even if the maximizing assignments differ.
    maxima = {}
    for k, index in (("full", 0), ("target", 2)):
        by_seed = {s: max(scores[s, p][index] for p in POOLS) for s in SEEDS}
        best = sum(by_seed.values(), Q()) / len(SEEDS)
        require(best == max(x[index] for x, _ in every), f"{k} ceiling")
        maxima[k] = dict(by_seed=by_seed, average=best, focus=focus[index], difference=best - focus[index])
    return dict(pool_counts={p: frequencies[p] for p in POOLS}, tied_seeds=sum(len(m) > 1 for m in minima),
                fixed_full=selected[0], primary_full=primary[0], focus_full=focus[0], separate_ceilings=maxima,
                tie_choices=describe(tied, means["tie6"], primary, blind, focus),
                matched_counts=describe(matched, means["mix6"], primary, blind, focus),
                unrestricted=describe(every, blind, primary, blind, focus))


if __name__ == "__main__":
    result = json.loads((HERE / "result.json").read_bytes())
    choices = json.loads((HERE / "look1/decision.json").read_bytes())["choices"]
    raw = (json.dumps(analyze(result, choices), default=str, sort_keys=True, indent=2) + "\n").encode()
    dest = HERE / "bounds.json"
    if dest.exists():
        require(dest.read_bytes() == raw, "Assignment bounds changed")
    else:
        dest.write_bytes(raw)
    print(raw.decode().strip())
