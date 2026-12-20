"""Verify batch rankings from independent scored CSVs and check single-seed omissions.

The historical exceptions come from the earlier study and are used here
to reconstruct the number of alarms. These labeled checks do not select a fit.
"""

from collections import Counter, defaultdict
import csv
from fractions import Fraction
from statistics import mean

from provenance.active_edit_20261217.audit import check
from provenance.donor_selection_20261217.summaries import export
from provenance.row_priority_20261220.audit import HERE
from provenance.row_priority_20261220.relations import PANELS

FIELDS = ("losses", "full", "table", "target")


def rows(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def half_scores(path, half, names):
    correct, targets, losses = Counter(), Counter(), Counter()
    by_table, sizes = defaultdict(Counter), Counter()
    eligible, inventory = set(), defaultdict(set)
    for r in rows(path/"evaluate/directions.csv"):
        if not r["block"].startswith(half) or r["arm"] not in names | {"copy"}:
            continue
        name, table = r["arm"], r["table"]
        key = (table, int(r["clause"]), int(r["from"][-1]), int(r["to"][-1]))
        check(key not in inventory[name], "duplicate")
        inventory[name].add(key)
        kept = int(r["old_of_4"]) == 4 and int(r["untouched_of_8"]) == 8
        target = int(r["target_of_4"]) == 4
        if name == "copy":
            sizes[table] += 1
            if kept:
                eligible.add(key)
            continue
        if not kept:
            losses[name, key] += 1
        correct[name] += kept and target
        targets[name] += target
        by_table[name][table] += kept and target
    check(all(inventory[name] == inventory["copy"] for name in names), "incomplete half")
    out = {}
    for name in names:
        out[name] = dict(losses=sum(losses[name, k] for k in eligible),
                         full=correct[name], target=targets[name],
                         table=mean(Fraction(by_table[name][t], n) for t, n in sizes.items()))
    return out, inventory["copy"]


def rescore(path, selections):
    # Reconstruct alerts via a separate identity. Each flagged case is wrong.
    # Only the two old, unanimous-error directions escape the four-row check.
    exception_path = HERE.parent/"reverse_selection_20261219/consistent_errors.csv"
    misses = Counter()
    for r in rows(exception_path):
        if r["archive"] == path.name and r["arm"] != "copy":
            key = (r["table"], int(r["clause"]), int(r["source"]), int(r["destination"]))
            check(r["table"] in {"word-transfer-pigeons-09", "word-transfer-coaches-06"}, "exception")
            misses[r["arm"], key] += 1
    names = {name for x in selections for name in x["fits"].split("|")}
    check(len(names) == 24 and len(selections) == 8, "eight sets of three")
    h, g = selections[0]["inspected"], selections[0]["scored"]
    a, left = half_scores(path, h, names)
    b, right = half_scores(path, g, names)
    check(not left & right, "shared direction")
    candidates = []
    for r in selections:
        pool_names = r["fits"].split("|")
        check([n.split("_")[0] for n in pool_names] == sorted({n.split("_")[0] for n in names}), "pool order")
        low = [len(left)-a[s]["full"]-sum(misses[s, k] for k in left) for s in pool_names]
        selected = [n == min(low) for n in low]
        probs = [Fraction(int(v), sum(selected)) for v in selected]
        check(low == list(map(int, r["alerts"].split("|")))
              and probs == list(map(Fraction, r["probabilities"].split("|"))), "alert replay")
        candidates.append((r["group"], probs, [b[n] for n in pool_names]))
    return h, g, candidates


def reassign(candidates):
    # In a random reassignment, each draw receives each other draw's selection
    # (including its own) with equal probability. Recompute the mix after each deletion.
    def value(prob, scores, field):
        return sum(p*s[field] for p, s in zip(prob, scores, strict=True))

    return {f: mean(value(p, s, f) - value(q, s, f)
                    for _, p, s in candidates for _, q, _ in candidates) for f in FIELDS}


def main():
    grouped = defaultdict(list)
    for r in rows(HERE/"fit_choices.csv"):
        if r["rule"] == "relation" and r["contrast"] == "batch":
            grouped[r["archive"], r["inspected"]].append(r)
    original = {(r["archive"], r["inspected"]): r for r in rows(HERE/"pool_control.csv")
                if r["comparison"] == "fixed_mix"}
    check(grouped.keys() == original.keys() and len(grouped) == 2*len(PANELS[1:]), "cell count")
    result = []
    for (archive, half), selections in grouped.items():
        h, g, candidates = rescore(HERE.parent/archive, selections)
        check(all(str(v) == original[archive, half]["d_"+f] for f, v in reassign(candidates).items()),
              "fixed pool control")
        for seed, _, _ in candidates:
            d = reassign([t for t in candidates if t[0] != seed])
            ok = d["full"] > 0 and d["table"] > 0 and d["losses"] <= 0 and d["target"] >= 0
            result.append(dict(archive=archive, inspected=h, scored=g, removed=seed, **d, favorable=int(ok)))
    export(HERE/"selection_omissions.csv", result)
    print("Omit one seed", len(result), "positive complete", sum(r["full"] > 0 for r in result),
          "joint", sum(r["favorable"] for r in result))


if __name__ == "__main__":
    main()
