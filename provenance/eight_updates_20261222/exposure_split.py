"""Descriptive Field partition by edit pairs that occur in any gain-training batch.

The exposure condition was fixed before qualification.
The same partition applies to every candidate. A row pair absent from training
may still have appeared in eligibility, the copy screen and inspection.
"""

from collections import defaultdict
import csv
from fractions import Fraction as Q
from statistics import mean

from experiments.relay_distillation.eight_panel import HERE, read, require
from experiments.relay_distillation.eight_score import compare
from .tables import export


def data(name):
    with (HERE / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def pair(row):
    return row["origin"], row["destination"]


def measure(rows):
    by_table = defaultdict(list)
    for row in rows:
        by_table[row["table"]].append(int(row["full"]))
    return dict(full=sum(int(row["full"]) for row in rows),
                table=mean(Q(sum(v), len(v)) for v in by_table.values()),
                target=sum(int(row["target"]) for row in rows),
                losses=sum(int(row["new_loss"]) for row in rows))


def split():
    trained = set(map(pair, data("exposure")))
    require(trained == {(j, i) for i, j in trained} and len(trained) <= 12, "Unexpected training coverage")
    decisions = read(HERE / "look1/decision.json")["choices"]
    result = read(HERE / "result.json")
    groups = {name: defaultdict(list) for name in ("in_any_batch", "in_no_batch")}
    for row in data("directions"):
        key = "in_any_batch" if pair(row) in trained else "in_no_batch"
        groups[key][row["fit"]].append(row)
    report = []
    for key, models in groups.items():
        if not models:
            continue
        coverage = models["copy"]
        rows = {r["direction"] for r in coverage}
        require(len(rows) == len(coverage) and all({r["direction"] for r in sample} == rows
                and len(sample) == len(rows) for sample in models.values()), key)
        observed = {k: measure(v) for k, v in models.items()}
        baseline = observed.pop("copy")
        require(observed.keys() == result["candidates"].keys(), "Candidate coverage")
        policies = compare(observed, decisions)["means"]
        for rule, metrics in {"copy": baseline, **policies}.items():
            report.append(dict(group=key, rule=rule, tables=len({r["table"] for r in coverage}),
                               directions=len(coverage), protected=sum(int(r["kept"]) for r in coverage),
                               **metrics))
    for label, totals in {"copy": result["copy"], **result["means"]}.items():
        for k in ("full", "target", "losses"):
            require(sum(r[k] for r in report if r["rule"] == label) == Q(totals[k]), "Totals do not match")
    return report


if __name__ == "__main__":
    export("pair_exposure", split())
