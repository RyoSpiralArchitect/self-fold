"""Descriptive assignment bounds after scoring. No model or selector is run."""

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
    return dict(assignments=len(rows),
                full_min=min(a[0] for a, _ in rows), full_max=max(a[0] for a, _ in rows),
                at_least_observed_full=sum(a[0] >= observed[0] for a, _ in rows),
                above_focus_full=sum(a[0] > focus[0] for a, _ in rows),
                above_focus_full_and_table=sum(a[0] > focus[0] and a[1] > focus[1] for a, _ in rows),
                nonworse_focus_target=sum(a[2] >= focus[2] for a, _ in rows),
                nonworse_focus_losses=sum(a[3] <= focus[3] for a, _ in rows),
                against_focus={k: counts[k] for k in ("selection", "concentration", "tie", "tradeoff")},
                beats_both_step4_controls=sum(gate(a, blind) and gate(a, mix) for a, mix in rows),
                joint=len(valid), best_full_passing_joint=max((v[0] for v in valid), default=None))


def analyze(result, decisions):
    actual = tuple(decisions[s]["winner"] for s in SEEDS)
    minima = tuple(tuple(decisions[s]["tied"]) for s in SEEDS)
    frequencies = Counter(actual)
    scores = {(s, p): vector(result["candidates"][f"{p}_{s}_uniform_s4"])
              for s, p in product(SEEDS, POOLS)}
    pool_means = {p: average(scores[s, p] for s in SEEDS) for p in POOLS}
    means = {k: vector(v) for k, v in result["means"].items()}
    blind, focus, selected = means["blind4"], means["blind6"], means["selected4"]

    def point(picks):
        return (average(scores[s, p] for s, p in zip(SEEDS, picks, strict=True)),
                average(pool_means[p] for p in picks))

    require(point(actual) == (selected, means["mix4"]), "Observed selection")
    require(result["primary"]["against_focus"] == head_to_head(selected, focus), "Head-to-head")
    require(result["primary"]["joint"] ==
            all(gate(selected, b) for b in (blind, means["mix4"], focus)), "Joint criterion")

    every, tied, matched = [], [], []
    for picks in product(POOLS, repeat=len(SEEDS)):
        v = point(picks)
        every.append(v)
        if all(p in m for p, m in zip(picks, minima, strict=True)):
            tied.append(v)
        if Counter(picks) == frequencies:
            matched.append(v)
    require(len(tied) == prod(map(len, minima)), "Tied assignments")
    require(average(m for _, m in tied) == means["tie_mix4"], "Expected pool frequencies")
    require(len(matched) == factorial(len(SEEDS)) // prod(factorial(n) for n in frequencies.values()),
            "Frequency-matched assignments")
    require(all(m == means["mix4"] for _, m in matched), "Unstable pool frequencies")
    upper = average(max(scores[s, p] for p in POOLS) for s in SEEDS)[0]
    require(max(x[0] for x, _ in every) == upper, "Wrong upper bound")
    return dict(pool_counts={p: frequencies[p] for p in POOLS}, tied_seeds=sum(len(m) > 1 for m in minima),
                observed_full=selected[0], focus_full=focus[0], full_ceiling_minus_focus=upper-focus[0],
                tie_choices=describe(tied, means["tie4"], selected, blind, focus),
                matched_counts=describe(matched, means["mix4"], selected, blind, focus),
                unrestricted=describe(every, blind, selected, blind, focus))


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
