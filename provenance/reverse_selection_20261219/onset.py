"""Second, signed-margin replay of the archived panel. Compare paired contradiction at copy and after fit."""

from collections import Counter, defaultdict
import csv

from provenance.active_edit_20261217.audit import WORLDS, check
from provenance.donor_selection_20261217.summaries import export
from provenance.reverse_selection_20261219.audit import HERE
from provenance.reverse_selection_20261219.relations import panel


def inspect_pair(first, second, j):
    """Align A minus B to canonical action 0. No row assignment or teacher is supplied."""
    margins = []
    for cell in (first, second):
        values = {(q["row"], q["order"]): (q["a"]-q["b"])*(1-2*q["order"])
                  for q in cell["judgments"] if q["row"] != j}
        check(set(values) == {(r, o) for r in range(4) if r != j for o in (0, 1)}, "bad inspection set")
        margins.append(values)
    rows = {r for r, _ in margins[0]}
    flat = {r: [donor[r, o] for donor in margins for o in (0, 1)] for r in rows}
    return {r for r, gaps in flat.items() if min(gaps) <= 0 <= max(gaps)}


def verify(where, summaries):
    bank, report = panel(where)
    all_counts = defaultdict(Counter)
    n_models = Counter(k.split("_")[-1] for k in report["arms"] if k != "copy")
    details = []
    losses = {name: set(map(tuple, values["retention_losses"])) for name, values in report["arms"].items()}
    for (t, clause, i, j), entries in bank.items():
        (c0, first), (c1, second) = entries[0], entries[1]
        check(c0["options"] == c1["options"] and first.keys() == second.keys() == report["arms"].keys(), t)
        base = inspect_pair(first["copy"], second["copy"], j)
        by_method = defaultdict(Counter)
        for label in first:
            if label == "copy":
                continue
            method = label.split("_")[-1]
            broken = inspect_pair(first[label], second[label], j)
            onset = bool(broken) and not base
            gold = (t, clause, f"set{i}", f"set{j}") in losses[label]
            by_method[method].update(dict(fits=1, after=bool(broken), onset=onset, new_loss=gold,
                                          hit=gold and onset, false_alarm=onset and not gold,
                                          missed=gold and not onset, true_negative=not gold and not onset))
        for m, n in sorted(n_models.items()):
            v = by_method[m]
            check(v["fits"] == n, "different method count")
            all_counts[m].update(v)
            all_counts[m].update(dict(directions=1, copy_alerts=int(bool(base)), distinct_new=int(v["new_loss"] > 0),
                                      distinct_onsets=int(v["onset"] > 0)))
            if v["after"] or v["new_loss"] or base:
                details.append(dict(panel=where, table=t, clause=clause, source=WORLDS[i], destination=WORLDS[j],
                                    copy_alerts="|".join(WORLDS[r] for r in sorted(base)), method=m, **v))
    for m, v in all_counts.items():
        reference = summaries[where, m]
        check(v["after"] == int(reference["alerts"]) and v["new_loss"] == int(reference["new_losses"])
              and v["fits"] == int(reference["scored"]) and v["distinct_new"] == int(reference["distinct_all"]),
              "signed margin replay disagrees")
        check(v["hit"]+v["false_alarm"]+v["missed"]+v["true_negative"] == v["fits"], "unclassified example")
    return [dict(panel=where, method=m, **v) for m, v in sorted(all_counts.items())], details


def summarize():
    with (HERE / "relations.csv").open(newline="") as stream:
        counts = {(r["panel"], r["method"]): r for r in csv.DictReader(stream)
                  if r["test"] == "combined" and r["scope"] == "protected"}
    summary, cases = [], []
    for where in ("fresh", "exposed", "previous"):
        data, breakdown = verify(where, counts)
        summary.extend(data)
        cases.extend(breakdown)
    export(HERE / "onset.csv", summary)
    export(HERE / "onset_by_direction.csv", cases)


if __name__ == "__main__":
    summarize()
