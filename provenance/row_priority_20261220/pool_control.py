"""Decompose the retrospective batch advantage by fixed pool and by draw within a pool."""

from collections import Counter, defaultdict
import csv
from fractions import Fraction
from itertools import combinations
from statistics import mean

from provenance.active_edit_20261217.audit import check
from provenance.donor_selection_20261217.summaries import export
from provenance.row_priority_20261220.audit import HERE
from provenance.row_priority_20261220.choose_fit import FIELDS, meets
from provenance.row_priority_20261220.relations import PANELS


def outcomes(path, half, wanted):
    data = defaultdict(dict)
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            if not r["block"].startswith(half) or (r["arm"] not in wanted and r["arm"] != "copy"):
                continue
            key = r["table"], r["clause"], r["from"], r["to"]
            check(r["arm"] not in data[key], "repeated cell")
            kept = int(r["old_of_4"])+int(r["untouched_of_8"]) == 12
            target = int(r["target_of_4"]) == 4
            check(kept*target == int(r["full"]), "direction replay")
            data[key][r["arm"]] = kept, target
    sizes = Counter(k[0] for k in data)
    result = {}
    for name in wanted:
        row = Counter()
        for key, trial in data.items():
            kept, target = trial[name]
            row.update(dict(losses=trial["copy"][0] and not kept, full=target and kept,
                            table=Fraction(int(kept and target), sizes[key[0]]), target=target))
        result[name] = {k: Fraction(row[k], len(sizes) if k == "table" else 1) for k in FIELDS}
    return result, len(data)


def pick(counts):
    best = min(counts.values())
    n = sum(v == best for v in counts.values())
    return {k: Fraction(int(v == best), n) for k, v in counts.items()}


def fixed_mix(choices):
    check(len({tuple(sorted(x)) for x in choices}) == 1, "pool identities")
    return {p: mean(Fraction(c[p]) for c in choices) for p in choices[0]}


def score(weights, results):
    check(sum(weights.values()) == 1 and all(v >= 0 for v in weights.values()), "invalid mixture")
    return {k: sum(prob*results[name][k] for name, prob in weights.items()) for k in FIELDS}


def contrast(header, left, right):
    delta = {k: left[k]-right[k] for k in FIELDS}
    return dict(**header, **left, **{"control_"+k: v for k, v in right.items()},
                **{"d_"+k: v for k, v in delta.items()}, favorable=int(meets(delta)))


def average(rows, header):
    values = {k: mean(Fraction(r[k]) for r in rows) for k in FIELDS}
    control = {k: mean(Fraction(r["control_"+k]) for r in rows) for k in FIELDS}
    return contrast(dict(**header, n=len(rows)), values, control)


def compare(archive, half, rows):
    heads = {(r["scored"], int(r["score_n"])) for r in rows}
    check(len(heads) == 1 and len(rows) == 8, "eight draws expected")
    held, n = heads.pop()
    alerts, choices, by_pool = {}, [], defaultdict(list)
    for r in rows:
        names = r["fits"].split("|")
        check(len(names) == 3 and not alerts.keys() & set(names), "same fit in two triplets")
        vals = dict(zip(names, map(int, r["alerts"].split("|")), strict=True))
        probabilities = pick(vals)
        check(list(probabilities.values()) == list(map(Fraction, r["probabilities"].split("|"))), "ranking")
        choices.append({name.split("_")[0]: v for name, v in probabilities.items()})
        alerts.update(vals)
        for name in names:
            pool, seed, _ = name.split("_")
            check(seed == r["group"], "unsynchronized seed")
            by_pool[pool].append(name)
    mix = fixed_mix(choices)
    check(len(by_pool) == 3 and all(len(v) == 8 for v in by_pool.values()), "training pool coverage")
    results, size = outcomes(HERE.parent/archive/"evaluate/directions.csv", held, alerts)
    check(n == size and half != held, "separate scoring half")
    header = dict(archive=archive, inspected=half, scored=held, directions=size)
    decomposition = []
    for r, decision in zip(rows, choices, strict=True):
        by_name = {s.split("_")[0]: results[s] for s in r["fits"].split("|")}
        a, b = score(decision, by_name), score(mix, by_name)
        equal = score(dict.fromkeys(by_name, Fraction(1, 3)), by_name)
        check(all(a[k] == Fraction(r[k]) and a[k]-equal[k] == Fraction(r["d_"+k]) for k in FIELDS),
              "cross-pool equality with raw scores")
        decomposition.append(contrast(header, a, b))
    summary = [average(decomposition, dict(**header, comparison="fixed_mix", pool="all"))]
    pool_rows = []
    for pool, names in sorted(by_pool.items()):
        scores = []
        for triple in combinations(sorted(names), 3):
            selected = pick({t: alerts[t] for t in triple})
            baseline = dict.fromkeys(triple, Fraction(1, 3))
            scores.append(contrast(header, score(selected, results), score(baseline, results)))
        check(len(scores) == 56, "within-pool draws")
        summary.append(average(scores, dict(**header, comparison="within", pool=pool)))
        pool_rows.extend(scores)
    summary.append(average(pool_rows, dict(**header, comparison="within", pool="all")))
    return summary, [dict(**header, pool=p, expected=8*mix[p]) for p in sorted(mix)]


def main():
    grouped = defaultdict(list)
    with (HERE/"fit_choices.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            if r["contrast"] == "batch" and r["rule"] == "relation":
                grouped[r["archive"], r["inspected"]].append(r)
    check(Counter(a for a, _ in grouped) == dict.fromkeys(PANELS[1:], 2), "archive coverage")
    rows, counts = [], []
    for (archive, half), grp in grouped.items():
        changes, freq = compare(archive, half, grp)
        rows.extend(changes)
        counts.extend(freq)
        for r in changes:
            if r["pool"] == "all":
                print(archive, half, r["comparison"], round(float(r["d_full"]), 4),
                      round(float(r["d_losses"]), 5), r["favorable"])
    export(HERE/"pool_control.csv", rows)
    export(HERE/"pool_frequency.csv", counts)


if __name__ == "__main__":
    main()
