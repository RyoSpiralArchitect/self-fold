"""One record per newly damaged row, with both orders aligned to physical option zero."""

from collections import Counter
import csv

from provenance.active_edit_20261217.audit import WORLDS, check, policy
from provenance.donor_selection_20261217.summaries import export
from provenance.reverse_selection_20261219.priority_check import spread
from provenance.row_priority_20261220.audit import HERE
from provenance.row_priority_20261220.protection import panel


def gaps(donors, arm, row):
    values = {}
    for d, (_, cells) in enumerate(donors):
        for q in cells[arm]["judgments"]:
            if q["row"] == row:
                o = q["order"]
                values[f"d{d}_order{o}"] = (q["a"]-q["b"])*(1-2*o)
    check(len(values) == 4, "incomplete row")
    return dict(sorted(values.items()))


def main():
    data, report = panel()
    rows = []
    with (HERE/"events.csv").open(newline="") as stream:
        events = list(csv.DictReader(stream))
    actual = [r for r in events if r["status"] in {"hit", "missed"}]
    check(len(actual) == sum(len(v["retention_losses"]) for v in report["arms"].values()), "loss replay")
    for e in actual:
        t, c, i, j = e["table"], int(e["clause"]), WORLDS.index(e["source"]), WORLDS.index(e["destination"])
        donors = data[t, c, i, j]
        case = donors[0][0]
        correct, _ = policy(case)
        scores = {r: gaps(donors, "copy", r) for r in range(4) if r != j}
        widths = {r: spread(list(v.values())) for r, v in scores.items()}
        for name in e["after_wrong"].split("|"):
            r = WORLDS.index(name)
            aligned = 1 if case["options"][0] == correct[r] else -1
            changed = gaps(donors, e["arm"], r)
            check(min(aligned*x for x in scores[r].values()) > 0 and min(aligned*x for x in changed.values()) <= 0,
                  "not newly damaged")
            rows.append(dict(table=t, clause=c, source=e["source"], destination=e["destination"], arm=e["arm"],
                             row=name, option0=case["options"][0], option1=case["options"][1], answer=correct[r],
                             width=widths[r], max_width=max(widths.values()),
                             priority="|".join(WORLDS[x] for x in widths if widths[x] == max(widths.values())),
                             **{"copy_"+k: v for k, v in scores[r].items()}, **changed))
    export(HERE/"damage_margins.csv", rows)
    print("Newly damaged rows by table", dict(Counter(r["table"] for r in rows)))


if __name__ == "__main__":
    main()
