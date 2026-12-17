"""Post-hoc localization of losses from copy. The exposed boards case stays separate."""

from collections import Counter, defaultdict
import csv
from itertools import permutations
from statistics import median

from provenance.active_edit_20261217.audit import WORLDS, actions, check, policy, read, records
from provenance.donor_selection_20261217.audit import HERE, METHODS, SENTINEL, blocks, tag
from provenance.donor_selection_20261217.summaries import export


def paired_records():
    cases = {}
    for block in blocks("evaluate"):
        if block != "boards":
            cases.update({c["id"]: c for c in read(HERE / block / "candidates.json")["cases"]})
    grouped = defaultdict(dict)
    for row in records(HERE / "evaluate"):
        if row["bank"] == "boards":
            continue
        case = cases[row["id"]]
        key = tag(case, row)
        check(case["donor"] not in grouped[key], key)
        grouped[key][case["donor"]] = (case, row["cells"])
    for key, pair in grouped.items():
        check(set(pair) == {0, 1}, key)
        yield key, [pair[d] for d in (0, 1)]


def readout(pair, j, name):
    """Compare physical answers to the original action off-target and to each donor's default at j."""
    bad = defaultdict(Counter)
    for case, cells in pair:
        initial, default = policy(case)
        for r, choices in enumerate(actions(case, cells[name])):
            for value in choices:
                if value != (default if r == j else initial[r]):
                    kind = "tie" if value is None else "default" if value == default else "alternative"
                    bad[r][kind] += 1
    return bad


def losses():
    recorded = read(HERE / "evaluate/result.json")
    models = read(HERE / "selection.json")["fits"]
    expected = {(arm, *key) for arm in models for key in recorded["arms"][arm]["retention_losses"]}
    available = defaultdict(dict)
    weakest = defaultdict(set)
    lost = defaultdict(Counter)
    rows = []
    for key, pair in paired_records():
        table, clause, i, j = key
        prior = readout(pair, j, "copy")
        if set(prior) - {j}:
            continue
        margins = {}
        for r in range(4):
            if r == j:
                continue
            values = [abs(q["a"] - q["b"]) for _, cells in pair
                      for q in cells["copy"]["judgments"] if q["row"] == r]
            check(len(values) == 4 and min(values) > 0, (key, r))
            margins[r] = min(values)
            available[r][key] = margins[r]
        for r, value in margins.items():
            if value == min(margins.values()):
                weakest[r].add(key)
        for name in sorted(models):
            damage = readout(pair, j, name)
            affected = sorted(set(damage) - {j})
            if affected:
                expected.remove((name, table, clause, f"set{i}", f"set{j}"))
            for r in affected:
                method = name.split("_")[-1]
                lost[r, method][key] += 1
                rows.append(dict(arm=name, table=table, clause=clause, source=WORLDS[i], destination=WORLDS[j],
                                 affected=WORLDS[r], restored_row=r == i, target_copy=j not in prior,
                                 target_after=j not in damage, copy_margin=margins[r],
                                 minimum_among_protected=key in weakest[r],
                                 chose_default=damage[r]["default"], chose_alternative=damage[r]["alternative"],
                                 tied=damage[r]["tie"]))
    check(not expected, "missing retention losses")
    check(len(rows) == sum(len(recorded["arms"][m]["retention_losses"]) for m in models),
          "one affected row per new loss in this archive")
    export(HERE / "damaged.csv", rows)
    summary = []
    for r in range(4):
        for method in METHODS:
            events = lost[r, method]
            vulnerable = [v for k, v in available[r].items() if k in events]
            stable = [v for k, v in available[r].items() if k not in events]
            summary.append(dict(row=WORLDS[r], method=method, exposed=len(available[r]),
                                minimum_among_protected=len(weakest[r]), damaged_once_or_more=len(events),
                                damaged_at_minimum=len(weakest[r].intersection(events)), occurrences=sum(events.values()),
                                damaged_median=median(vulnerable) if vulnerable else None,
                                preserved_median=median(stable) if stable else None))
    check(sum(map(len, available.values())) == 3 * recorded["arms"]["copy"]["retained"], "row opportunities")
    export(HERE / "protected.csv", summary)


def allocation():
    """Unroll all movement counts and the cases identified before scoring."""
    labels = ("copy", "layerwise_4", *METHODS)
    training = defaultdict(Counter)
    counts = Counter()
    for arm, ids in read(HERE / "selection.json")["fits"].items():
        method = arm.split("_")[-1]
        counts[method] += 1
        for uid in ids:
            _, _, old, new = uid.split(":")
            training[int(old[-1]), int(new[-1])][method] += 1
    counts.update({"copy": 1, "layerwise_4": 1})
    fresh = defaultdict(Counter)
    cases = defaultdict(Counter)
    with (HERE / "evaluate/directions.csv").open(newline="") as stream:
        for line in csv.DictReader(stream):
            i, j = int(line["from"][-1]), int(line["to"][-1])
            t, arm = line["table"], line["arm"]
            method = arm if arm in counts else arm.split("_")[-1]
            ok = int(line["full"])
            protected = int(line["old_of_4"]) + int(line["untouched_of_8"]) == 12
            if t != SENTINEL:
                fresh[i, j]["n"] += int(arm == "copy")
                fresh[i, j][method] += ok
            if t in (SENTINEL, "word-transfer-elephants-12") or {i, j} == {0, 3}:
                cases[t, i, j, method].update(fits=1, full=ok, protected=int(protected))
    overview = []
    for i, j in permutations(range(4), 2):
        test = fresh[i, j]
        slots = training[i, j]
        check(slots["collapse"] == slots["matched"] and slots["within"] == slots["random"], (i, j))
        overview.append(dict(source=WORLDS[i], destination=WORLDS[j], directions=test["n"],
                             **{f"train_{m}": slots[m] for m in METHODS},
                             **{f"mean_full_{m}": test[m] / counts[m] for m in labels}))
    check(sum(r["directions"] for r in overview) == read(HERE / "evaluate/result.json")["directions"],
          "all fresh directions")
    for method in METHODS:
        check(sum(r[f"train_{method}"] for r in overview) == 12 * counts[method], method)
    export(HERE / "allocation.csv", overview)
    case_rows = []
    for (table, i, j, method), row in sorted(cases.items()):
        check(row["fits"] == counts[method], (table, i, j, method))
        case_rows.append(dict(table=table, panel="sentinel" if table == SENTINEL else "fresh",
                              source=WORLDS[i], destination=WORLDS[j], method=method, **row))
    export(HERE / "cases.csv", case_rows)


if __name__ == "__main__":
    losses()
    allocation()
