"""After scoring, identify actual wrong choices on the rows counted in damage.csv."""

from collections import Counter, defaultdict
import csv
from statistics import median

from provenance.active_edit_20261217.audit import WORLDS, check, read, records
from provenance.donor_selection_20261217.retention import readout
from provenance.donor_selection_20261217.summaries import export
from provenance.reverse_selection_20261219.audit import HERE, METHODS, read_bank, tag


def breakdown():
    cases, _, expected, _ = read_bank("evaluate")
    paired = defaultdict(dict)
    for row in records(HERE / "evaluate"):
        if row["bank"] in ("fish", "brushes"):
            continue
        case = cases[row["id"]]
        key = tag(case, row)
        check(case["donor"] not in paired[key], key)
        paired[key][case["donor"]] = (case, row["cells"])
    check(set(paired) == set(expected), "fresh only")
    vulnerable = defaultdict(list)
    if (HERE / "damage.csv").is_file():
        with (HERE / "damage.csv").open(newline="") as stream:
            entries = list(csv.DictReader(stream))
        for record in entries:
            k = (record["table"], int(record["clause"]), WORLDS.index(record["source"]),
                 WORLDS.index(record["destination"]))
            vulnerable[k].append(record)
    protected, losses = [], []
    for key, donors in sorted(paired.items()):
        pair = [donors[0], donors[1]]
        t, c, i, j = key
        before = readout(pair, j, "copy")
        if set(before) - {j}:
            check(not vulnerable.get(key), key)
            continue
        bad = Counter()
        for event in vulnerable.pop(key, ()):
            label = "_".join(event[k] for k in ("pool", "seed", "method"))
            r = WORLDS.index(event["affected"])
            after = readout(pair, j, label)
            check(r != j and r in after, label)
            bad[r, event["method"]] += 1
            losses.append(dict(**event, target_before=int(j not in before), target_after=int(j not in after),
                               chose_default=after[r]["default"], chose_alternative=after[r]["alternative"],
                               tied=after[r]["tie"]))
        for r in range(4):
            if r == j:
                continue
            margins = [abs(q["a"]-q["b"]) for _, cells in pair for q in cells["copy"]["judgments"]
                       if q["row"] == r]
            check(len(margins) == 4 and min(margins) > 0, (key, r))
            protected.append(dict(table=t, clause=c, source=WORLDS[i], destination=WORLDS[j],
                                  row=WORLDS[r], min_gap=min(margins), **{m: bad[r, m] for m in METHODS}))
    report = read(HERE / "evaluate/result.json")
    check(not vulnerable and len(protected) == 3*report["arms"]["copy"]["retained"], "risk set")
    summary = []
    for method in METHODS:
        for i, world in enumerate(WORLDS):
            group = [r for r in protected if r["row"] == world]
            check(len(group) == report["opportunities"][f"set{i}"], "risk by row")
            at_risk = [r["min_gap"] for r in group if r[method]]
            safe = [r["min_gap"] for r in group if not r[method]]
            summary.append(dict(method=method, row=world, eligible=len(group), distinct=len(at_risk),
                                occurrences=sum(r[method] for r in group),
                                median_gap_lost=median(at_risk) if at_risk else None,
                                median_gap_kept=median(safe) if safe else None))
    export(HERE / "protected.csv", protected)
    export(HERE / "by_row.csv", summary)
    export(HERE / "lost_choices.csv", losses)
    # A single failed direction can lose more than one protected row.
    transition = {}
    for loss in losses:
        key = tuple(loss[k] for k in ("method", "pool", "seed", "table", "clause", "source", "destination"))
        change = loss["target_before"], loss["target_after"]
        check(change == transition.setdefault(key, change), key)
    totals = Counter((k[0], *before_after) for k, before_after in transition.items())
    summary = []
    for m in METHODS:
        check(sum(v for (method, _, _), v in totals.items() if m == method) ==
              sum(len(r["retention_losses"]) for arm, r in report["arms"].items() if arm.endswith("_"+m)), m)
        for before in (0, 1):
            for after in (0, 1):
                summary.append(dict(method=m, target_before=before, target_after=after,
                                    newly_lost=totals[m, before, after]))
    export(HERE / "target_transitions.csv", summary)


if __name__ == "__main__":
    breakdown()
