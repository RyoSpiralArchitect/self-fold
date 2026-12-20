"""Apply the two frozen archive diagnostics to the new evaluation panel.

One needs post-update answers, the other only pre-update scores. Neither
uses the correct action to choose a row. Correctness is used for validation
and for the analysis subset where all protected rows started correct.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from statistics import mean

from provenance.active_edit_20261217.audit import WORLDS, actions, check, policy, read, records
from provenance.donor_selection_20261217.audit import tag
from provenance.donor_selection_20261217.summaries import export
from provenance.reverse_selection_20261219 import exceptions, precheck
from provenance.reverse_selection_20261219.onset import inspect_pair
from provenance.row_priority_20261220.audit import HERE, METHODS

METRICS = ("hit", "missed", "false_alarm", "true_negative")


def outcome(before, after, wrong_before, wrong_after):
    """The first two arguments are alerts from the decisions alone."""
    detected = bool(after) and not before
    actual = bool(wrong_after) and not wrong_before
    if actual:
        return "hit" if detected else "missed"
    return "false_alarm" if detected else "true_negative"


def inspect(donors, arm, j):
    (c0, first), (c1, second) = donors
    cells = first[arm], second[arm]
    alerts = inspect_pair(*cells, j)
    # Check the signed-margin implementation using literal action names.
    a, b = [actions(c, x) for c, x in zip((c0, c1), cells, strict=True)]
    original, roles = zip(policy(c0), policy(c1), strict=True)
    check(original[0] == original[1] and roles[0] != roles[1], "donors")
    row_answers = {r: a[r]+b[r] for r in range(4) if r != j}
    check(alerts == {r for r, v in row_answers.items() if None in v or len(set(v)) > 1}, "contradictions")
    wrong = {r for r, values in row_answers.items() if values != [original[0][r]]*4}
    check(alerts.issubset(wrong), "alert despite correct answers")
    return alerts, wrong, a[j]+b[j] == [roles[0]]*2 + [roles[1]]*2


def panel():
    result = read(HERE / "evaluate/result.json")
    cases = {c["id"]: c for p in HERE.glob("*/candidates.json") for c in read(p)["cases"]}
    data = defaultdict(dict)
    for row in records(HERE / "evaluate"):
        case = cases[row["id"]]
        key = tag(case, row)
        check(case["donor"] not in data[key] and row["cells"].keys() == result["arms"].keys(), key)
        data[key][case["donor"]] = case, row["cells"]
    check(len(data) == result["directions"], "paired inventory")
    return {k: (v[0], v[1]) for k, v in data.items()}, result


def display(rows):
    return "|".join(WORLDS[r] for r in sorted(rows))


def diagnose(data, result):
    labels = sorted(set(result["arms"])-{"copy"})
    groups = {m: [k for k in labels if k.endswith("_"+m)] for m in METHODS}
    groups["all"] = labels
    counts, unique = defaultdict(Counter), defaultdict(set)
    events = []
    at_risk = {}
    damage = Counter()
    seen = defaultdict(set)
    for key, donors in sorted(data.items()):
        table, clause, i, j = key
        before, wrong_before, target_before = inspect(donors, "copy", j)
        if not wrong_before:
            c0 = donors[0][0]
            votes = precheck.priority([d[1]["copy"] for d in donors], j)
            at_risk[key] = (tuple(c0["rows"]), c0["menu"], votes)
        for label in labels:
            after, wrong_after, target_after = inspect(donors, label, j)
            category = outcome(before, after, wrong_before, wrong_after)
            new = bool(wrong_after) and not wrong_before
            if new:
                seen[label].add((table, clause, f"set{i}", f"set{j}"))
            for method in (label.split("_")[-1], "all"):
                counts[method].update({category: 1, "new": int(new), "alerts": int(bool(after) and not before),
                                       "wrong": int(bool(wrong_after)), "shared_wrong": int(bool(wrong_after) and not after),
                                       "bad_target_repaired_with_loss": int(new and not target_before and target_after)})
                if new:
                    unique[method].add(key)
                    for r in wrong_after:
                        damage[key, r, method] += 1
            if new or category == "false_alarm" or (wrong_after and not after):
                events.append(dict(table=table, clause=clause, source=WORLDS[i], destination=WORLDS[j], arm=label,
                                   status=category, before_alert=display(before), after_alert=display(after),
                                   before_wrong=display(wrong_before), after_wrong=display(wrong_after),
                                   target_before=int(target_before), target_after=int(target_after)))
    for label in labels:
        check(seen[label] == set(map(tuple, result["arms"][label]["retention_losses"])), label)
    check(len(at_risk) == result["arms"]["copy"]["retained"], "protection denominator")
    table = []
    for m, fits in groups.items():
        n = len(fits)*len(data)
        values = counts[m]
        check(sum(values[k] for k in METRICS) == n and values["new"] == values["hit"] + values["missed"], m)
        table.append(dict(method=m, fits=len(fits), directions=len(data), initially_protected=len(at_risk),
                          evaluated=n, distinct_losses=len(unique[m]), distinct_tables=len({k[0] for k in unique[m]}),
                          **{k: values[k] for k in (*METRICS, "new", "alerts", "wrong", "shared_wrong",
                                                    "bad_target_repaired_with_loss")}))
    return table, events, at_risk, damage


def protected_rows(at_risk, damage):
    groups = defaultdict(list)
    for key, (layout, name, vote) in at_risk.items():
        groups[(*key[1:], layout)].append(key)
    rows = []
    for key, (layout, name, vote) in sorted(at_risk.items()):
        t, c, i, j = key
        controls = [k for k in groups[c, i, j, layout] if at_risk[k][1] != name]
        check(sum(vote.values()) == 1 and j not in vote, "priority allocation")
        for r, v in sorted(vote.items()):
            w = mean(at_risk[k][2][r] for k in controls) if controls else None
            rows.append(dict(table=t, clause=c, initial="".join(map(str, layout)), source=WORLDS[i],
                             destination=WORLDS[j], row=WORLDS[r], votes=v, old=int(r == i),
                             matches=len(controls), control=w, **{m: damage[key, r, m] for m in (*METHODS, "all")}))
    return rows


def forecasts(rows, detection):
    out = []
    for line in detection:
        m = line["method"]
        for repeated in (False, True):
            losses = [dict(r, repetitions=r[m]) for r in rows if r[m]]
            result = precheck.summary(HERE.name, losses, repeated)
            copies = line["fits"] if repeated else 1
            votes = sum((r["votes"] for r in rows), Fraction()) * copies
            check(votes == line["initially_protected"] * copies, "forecast coverage")
            out.append(dict(method=m, opportunities=len(rows)*copies, votes_allocated=votes,
                            available_matches=sum(r["matches"] > 0 for r in rows)*copies,
                            alternative_vote=sum((r["votes"] for r in rows if not r["old"]), Fraction())*copies,
                            **{k: v for k, v in result.items() if k != "archive"}))
    return out


def main():
    data, result = panel()
    detection, events, at_risk, damage = diagnose(data, result)
    rows = protected_rows(at_risk, damage)
    prediction = forecasts(rows, detection)
    # Re-run the exact old detector on the new archive and require agreement.
    archived, errors = exceptions.evaluate(HERE)
    overall = detection[-1]
    check(all(archived[k] == overall[k] for k in METRICS)
          and archived["new_loss"] == overall["new"]
          and archived["after_consistent_wrong"] == overall["shared_wrong"]
          and archived["distinct_loss"] == overall["distinct_losses"], "original diagnostic replay")
    export(HERE / "detection.csv", detection)
    export(HERE / "events.csv", events)
    export(HERE / "shared_errors.csv", errors)
    export(HERE / "protected_rows.csv", rows)
    export(HERE / "forecasts.csv", prediction)
    print(overall)
    print(prediction[0])


if __name__ == "__main__":
    main()
