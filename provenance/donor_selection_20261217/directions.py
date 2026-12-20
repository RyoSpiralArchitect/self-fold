"""One record per movement. Did a stable copy collapse keep the initial action at j?

This is a diagnostic only. Selection never uses whether the collapsed action was
the initial value, the action at i or either donor's correct answer.
"""

import argparse
from collections import defaultdict
import csv
from statistics import mean
import sys

from provenance.active_edit_20261217.audit import WORLDS, actions, check, policy, read, records
from provenance.donor_selection_20261217.audit import HERE, OLD, METHODS, POOLS, blocks, tag, unit_id


def direction_data(stage):
    cases = {}
    for block in blocks(stage):
        path = OLD / "test4" if block == "boards" else HERE / block
        cases.update({c["id"]: c for c in read(path / "candidates.json")["cases"]})
    units = defaultdict(dict)
    for row in records(HERE / stage):
        case = cases[row["id"]]
        key = tag(case, row)
        units[key][case["donor"]] = actions(case, row["cells"]["copy"])
    counts = defaultdict(dict)
    with (HERE / stage / "directions.csv").open(newline="") as stream:
        for line in csv.DictReader(stream):
            key = line["table"], int(line["clause"]), int(line["from"][-1]), int(line["to"][-1])
            counts[key][line["arm"]] = line
    check(counts.keys() == units.keys(), "direction coverage")
    selected = read(HERE / "selection.json")["fits"]
    for key, answers in units.items():
        table, clause, i, j = key
        a, b = answers[0], answers[1]
        case = cases[f"{table}-c{clause}-d0"]
        earlier, _ = policy(case)
        row = counts[key]["copy"]
        if int(row["copy_flips"]):
            s = "flip"
        elif int(row["copy_tied_pairs"]):
            s = "tie"
        elif a[j] == b[j]:
            s = "kept" if a[j][0] == earlier[j] else "opposite"
        else:
            s = "split_only" if any(a[r] != b[r] for r in range(4) if r != j) else "consistent"
        check(s == "consistent" or not int(row["full"]), "necessary condition")
        item = dict(block=row["block"], table=table, clause=clause,
                    old=WORLDS[i], destination=WORLDS[j], old_action=earlier[i], destination_action=earlier[j],
                    initial_same=int(earlier[i] == earlier[j]), copy_status=s, copy_full=int(row["full"]),
                    donor0_default=case["options"][0], donor0_order0=a[j][0] or "TIE", donor0_order1=a[j][1] or "TIE",
                    donor1_default=case["options"][1], donor1_order0=b[j][0] or "TIE", donor1_order1=b[j][1] or "TIE")
        if stage == "screen":
            for m in METHODS:
                item[f"{m}_draws"] = sum(unit_id(key) in ids for k, ids in selected.items() if k.endswith("_"+m))
        else:
            for p in POOLS:
                for m in METHODS:
                    sample = [int(x["full"]) for k, x in counts[key].items()
                              if k.startswith(p+"_") and k.endswith("_"+m)]
                    item[f"{p}_{m}"] = mean(sample) if sample else None
        yield item


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("screen", "evaluate"))
    writer = None
    for row in direction_data(cli.parse_args().stage):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
