"""Descriptive support for each fixed winner. Never choose or score a different fit."""

from collections import defaultdict
from itertools import groupby

from experiments.relay_distillation.active_edit_panel import read, require, rows
from experiments.relay_distillation.allocation_choice import project, violation
from experiments.relay_distillation.eight_panel import HERE, SEEDS, POOLS, fit_id
from .signals import stripped
from .tables import export


def votes():
    folder = HERE / "look1"
    by_group = defaultdict(list)
    for row in rows(folder / "records.jsonl.gz"):
        key = (row["id"].rsplit("-d", 1)[0], row["recipient_op"], row["source_op"])
        by_group[key].append(stripped(row))
    for k in sorted(by_group):
        pair = by_group[k]
        (j, patterns), = project(pair, {k: pair[0]["bank"]}, 1)
        yield k[0].rsplit("-c", 1)[0], {f: int(violation(j, q)) for f, q in patterns.items()}


def support(records, plans):
    for seed in SEEDS:
        plan = plans[str(seed)]
        wins = plan["winner"]
        counts = plan["alerts"]
        second = min(v for p, v in counts.items() if p != wins)
        totals = {p: sum(q[fit_id(p, seed)] for _, q in records) for p in POOLS}
        require(totals == counts, "Different full-panel ranking")
        disagreed = sum(len({q[fit_id(p, seed)] for p in POOLS}) > 1 for _, q in records)
        for group, fn in (("table", lambda table: table), ("noun", lambda table: table.rsplit("-", 1)[0])):
            gaps = []
            def key(item):
                return fn(item[0])

            for _, block in groupby(sorted(records, key=key), key=key):
                removed = list(block)
                subset = {p: v - sum(q[fit_id(p, seed)] for _, q in removed) for p, v in counts.items()}
                gaps.append(min(v for p, v in subset.items() if p != wins) - subset[wins])
            yield dict(seed=seed, chosen=wins, directions=len(records), different_flags=disagreed,
                       gap=second-counts[wins], omitted_unit=group, omissions=len(gaps),
                       still_lowest_alone=sum(x > 0 for x in gaps), tied_for_lowest=sum(x == 0 for x in gaps),
                       above_minimum=sum(x < 0 for x in gaps), worst_gap=min(gaps), best_gap=max(gaps))


if __name__ == "__main__":
    decision = read(HERE / "look1/decision.json")
    records = list(votes())
    require(len(records) == decision["directions"], "Incomplete inspection")
    export("inspection_support", support(records, decision["choices"]))
