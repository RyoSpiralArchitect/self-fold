"""Reconstruct transferred edit targets and compare row hits with the archived CSV.

Run at the repository root with PYTHONPATH=src:scripts:. and Python 3.11+.
This is a post-run check. No part of it enters selection or fitting.
"""

import argparse
import csv
from pathlib import Path

from provenance.active_edit_20261217.audit import actions, check, policy, read, records


def score_case(case, record, cell):
    """The stored label concerns edit i. The transfer must restore i and edit j."""
    initial, default = policy(case)
    i, j = (record[key] for key in ("recipient_op", "source_op"))
    ops = [f"set{r}" for r in range(4)]
    check(i in ops and j in ops and i != j, (i, j))
    votes = actions(case, cell)
    changes = 0
    for q in cell["judgments"]:
        row, order = q["row"], q["order"]
        check(order in (0, 1) and row in range(4), (row, order))
        before = default if ops[row] == i else initial[row]
        after = default if ops[row] == j else initial[row]
        old_label = "A" if case["options"][order] == before else "B"
        check(q["op"] == i and q["gold"] == old_label, (case["id"], row, order))
        changes += before != after
    hits = [pair.count(default if ops[r] == j else initial[r]) for r, pair in enumerate(votes)]
    return hits, changes


def reconstruct(folder, bank_root):
    banks, totals, donors = {}, {}, {}
    changes = 0
    for record in records(folder):
        bank = record["bank"]
        if bank not in banks:
            bank_cases = read(bank_root / bank / "candidates.json")["cases"]
            banks[bank] = {case["id"]: case for case in bank_cases}
            check(len(bank_cases) == len(banks[bank]), bank)
        case = banks[bank][record["id"]]
        check(record["text_sha256"] == case["text_sha256"] and
              record["menu_order"] == case["menu_order"] == 0, case["id"])
        first = case["id"] if case["donor"] == 0 else case["partner_id"]
        move = f"{first}:0:{record['recipient_op']}:{record['source_op']}"
        for fit, cell in record["cells"].items():
            key = move, fit
            seen = donors.setdefault(key, set())
            check(case["donor"] not in seen, key)
            seen.add(case["donor"])
            hits, changed = score_case(case, record, cell)
            changes += changed
            counts = totals.setdefault(key, [0] * 4)
            for r, count in enumerate(hits):
                counts[r] += count
    check(all(seen == {0, 1} for seen in donors.values()), "both donors")
    check(16 * len(totals) == read(folder / "closed.json")["judgments"], "answer count")
    return totals, changes


def audit(study):
    totals, changes = reconstruct(study / "evaluate", study)
    n = len(totals)
    with (study / "directions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["direction"], row["fit"]
            hits = totals.pop(key)
            check(hits == [int(row[f"row{r}"]) for r in range(4)], key)
            check(int(row["full"]) == (sum(hits) == 16), key)
    check(not totals and n > 0, "missing direction rows")
    return dict(judgments=n * 16, different_labels=changes, direction_fit_pairs=n)


def audit_reciprocal(study):
    """Check the two fresh panels only. Each raw copy cell occurs in 24 exported fits."""
    fits = read(study / "selection.json")["fits"]
    check(len(fits) == 24, "fit count")
    judgments = changed = 0
    for panel in ("cove", "reef"):
        totals, changes = reconstruct(study / panel, study)
        changed += changes
        judgments += 16 * len(totals)
        expected = {(uid, fit) for uid, label in totals if label == "copy" for fit in fits}
        check(expected, panel)
        with (study / f"{panel}_moves.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                uid, fit = row["uid"], row["fit"]
                check(row["panel"] == panel and (uid, fit) in expected, (panel, uid, fit))
                expected.remove((uid, fit))
                for column in ("copy", "start", "uniform6", "paired6", "uniform8", "paired8"):
                    if column == "copy":
                        hits = totals[uid, "copy"]
                    else:
                        prefix = fit.removesuffix("_uniform")
                        name = fit + "_s2" if column == "start" else f"{prefix}_{column[:-1]}_s{column[-1]}"
                        hits = totals.pop((uid, name))
                    check(row[column] == "".join(map(str, hits)), (panel, uid, fit, column))
        check(not expected and all(label == "copy" for _, label in totals), panel)
    return dict(judgments=judgments, different_labels=changed, direction_fit_pairs=judgments // 16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--reciprocal", action="store_true", help="check Cove and Reef exports")
    args = parser.parse_args()
    print(audit_reciprocal(args.study) if args.reciprocal else audit(args.study))
