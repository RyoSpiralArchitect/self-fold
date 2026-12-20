"""Choose one whole fit on one fixed half and inspect its paired changes on the other."""

from collections import Counter, defaultdict
import csv
from fractions import Fraction
from statistics import mean

from provenance.active_edit_20261217.audit import check
from provenance.donor_selection_20261217.summaries import export
from provenance.row_priority_20261220.audit import HERE, METHODS
from provenance.row_priority_20261220.relations import PANELS, load

FIELDS = ("losses", "full", "table", "target")
RULES = ("equiprobable", "onset", "relation")


def triplets(archive, fits):
    groups = defaultdict(list)
    for label in sorted(fits):
        pool, seed, method = label.split("_")
        if archive == HERE.name:
            groups["weight", pool+"_"+seed].append(label)
        if method == ("uniform" if archive == HERE.name else "random"):
            groups["batch", seed].append(label)
    check(Counter(k[0] for k in groups) == ({"weight": 24, "batch": 8} if archive == HERE.name else {"batch": 8}),
          "triplet count")
    for (contrast, _), names in groups.items():
        check(len(names) == len(set(names)) == 3, "missing fit")
        if contrast == "weight":
            check({s.split("_")[-1] for s in names} == set(METHODS), "missing method")
        else:
            check(len({s.split("_")[0] for s in names}) == 3, "missing pool")
    return groups


def partition(halves, blocks):
    check(len(halves) == 2, "requires two original halves")
    parts = {h: {key for key, block in blocks.items() if block.startswith(h)} for h in halves}
    a, b = parts.values()

    def menus(keys):
        return {k[0].rsplit("-", 1)[0] for k in keys}

    check(a and b and not menus(a) & menus(b) and a | b == set(blocks), "disjoint menu partition")
    return parts


def rank(names, inspected):
    """No assignments, estimated accuracy or answers from the other half enter selection."""
    counts = {rule: Counter() for rule in RULES}
    for name in names:
        for record in inspected:
            kind, conflict = record[name]
            counts["onset"][name] += int(conflict and not record["copy"][1])
            counts["relation"][name] += int(kind != "opposite" or conflict)
    results = {}
    for rule in RULES:
        minimum = min(counts[rule][k] for k in names)
        choices = [k for k in names if counts[rule][k] == minimum]
        probs = {k: Fraction(int(k in choices), len(choices)) for k in names}
        check(sum(probs.values()) == 1, "probabilities")
        results[rule] = dict(ties=len(choices), minimum=minimum, probs=probs,
                             counts=[counts[rule][k] for k in names])
    return results


def scores(keys, fits, gold):
    result = {}
    for name in fits:
        by_table = defaultdict(list)
        row = Counter()
        for key in sorted(keys):
            x = gold[key][name]
            by_table[key[0]].append(x["full"])
            row.update(dict(losses=gold[key]["copy"]["retained"] and not x["retained"],
                            full=x["full"], target=x["target"] == 4))
        result[name] = dict(**row, table=mean(Fraction(sum(v), len(v)) for v in by_table.values()))
    return result


def meets(d):
    return min(d["full"], d["table"]) > 0 and d["target"] >= 0 and d["losses"] <= 0


def compare(archive, fits, blocks, halves, flags, gold):
    parts = partition(sorted(halves), blocks)
    choices, rows = [], []
    for (contrast, group), names in sorted(triplets(archive, fits).items()):
        for h, keys in parts.items():
            decision = rank(names, [flags[k] for k in sorted(keys)])
            choices.append((contrast, group, h, names, decision))
    actual = {h: scores(keys, fits, gold) for h, keys in parts.items()}
    for contrast, group, h, names, decision in choices:
        other = next(k for k in parts if k != h)
        for rule, r in decision.items():
            row = {f: sum(p*actual[other][k][f] for k, p in r["probs"].items()) for f in FIELDS}
            if rule == "equiprobable":
                baseline = row.copy()
            diff = {k: v-baseline[k] for k, v in row.items()}
            rows.append(dict(archive=archive, contrast=contrast, group=group, inspected=h, scored=other,
                             inspect_n=len(parts[h]), score_n=len(parts[other]), rule=rule, fits="|".join(names),
                             alerts="|".join(map(str, r["counts"])) if rule != "equiprobable" else "",
                             probabilities="|".join(map(str, r["probs"].values())), ties=r["ties"],
                             **row, **{"d_"+k: v for k, v in diff.items()}, favorable=int(meets(diff))))
    return rows


def summary(rows):
    by_cell = defaultdict(list)
    keys = ("archive", "contrast", "inspected", "scored", "rule")
    for r in rows:
        by_cell[tuple(r[k] for k in keys)].append(r)
    result = []
    for names, items in by_cell.items():
        avg = {k: mean(Fraction(r[k]) for r in items) for k in (*FIELDS, *("d_"+f for f in FIELDS))}
        diff = {k: avg["d_"+k] for k in FIELDS}
        result.append(dict(**dict(zip(keys, names, strict=True)), groups=len(items),
                           inspect_n=items[0]["inspect_n"], score_n=items[0]["score_n"],
                           **{"minima_"+str(i): sum(r["ties"] == i for r in items) for i in (1, 2, 3)},
                           **avg, favorable=int(meets(diff))))
    return result


def replay(rows):
    """For the preplanned selection make sure every group and not just the mean is identical."""
    with (HERE/"cross_scores.csv").open(newline="") as stream:
        old = {(r["inspected"], r["pool"]+"_"+r["seed"], r["rule"]): r for r in csv.DictReader(stream)
               if r["rule"] != "fixed_uniform"}
    for r in rows:
        if r["archive"] == HERE.name and r["contrast"] == "weight" and r["rule"] != "relation":
            rule = "minimum" if r["rule"] == "onset" else r["rule"]
            ref = old.pop((r["inspected"], r["group"], rule))
            check(all(r[k] == Fraction(ref[k]) for k in FIELDS), "preplanned score replay")
    check(not old, "missed a comparison")


def main():
    rows = []
    for archive in PANELS[1:]:
        report, fits, blocks, flags, gold = load(HERE.parent/archive)
        rows.extend(compare(archive, fits, blocks, report["halves"], flags, gold))
    replay(rows)
    totals = summary(rows)
    export(HERE/"fit_choices.csv", rows)
    export(HERE/"fit_choices_summary.csv", totals)
    for r in totals:
        if r["rule"] == "relation":
            print(r["archive"], r["contrast"], r["inspected"], r["favorable"],
                  *(f"{k}={float(r['d_'+k]):.5f}" for k in FIELDS))


if __name__ == "__main__":
    main()
