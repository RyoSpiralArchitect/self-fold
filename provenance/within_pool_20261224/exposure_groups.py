"""Descriptive control after locking the protocol, using no new fits or decisions.

Before reading the inspection decisions, partition directions by joint support
in the two matched batches. Keep the original total-violation selector.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction as Q
import csv

from experiments.relay_distillation.allocation_choice import violation
from .audit import HERE, SEEDS, SIDES, bank, check, read
from .flag_sources import group
from .tables import export

NAMES = ("same_cell", "other_layout_or_clause", "unseen_pair", "unseen_endpoint")


def category(examples, mask, clause, i, j):
    """examples contains reciprocal directions as (mask, clause, origin, destination)."""
    check(i != j and 0 <= i < 4 and 0 <= j < 4, "bad comparison")
    if (mask, clause, i, j) in examples:
        return NAMES[0]
    if any((u, v) == (i, j) for _, _, u, v in examples):
        return NAMES[1]
    endpoints = {v for _, _, _, v in examples}
    return NAMES[2] if {i, j} <= endpoints else NAMES[3]


def support(stage):
    strata = defaultdict(lambda: defaultdict(Counter))
    with (HERE / "exposure.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            cell = int(r["mask"]), int(r["clause"]), int(r["origin"][-1]), int(r["destination"][-1])
            strata[int(r["seed"])][r["side"]][cell] += 1
    _, _, addresses, _ = bank(stage)
    check(set(strata) == set(SEEDS), "missing seed")
    out = {}
    for seed, sides in strata.items():
        seen = sides["left"]
        check(seen == sides["right"] and sum(seen.values()) == 12 and
              all(n == seen[m, c, j, i] for (m, c, i, j), n in seen.items()), seed)
        out[seed] = {f"{t}-c{c}-d0:0:set{i}:set{j}": category(seen, int(t.rsplit("-", 1)[1]), c, i, j)
                     for t, c, i, j in addresses}
        check(len(out[seed]) == len(addresses), "incomplete partition")
    return out


def describe(stage):
    split = support(stage)
    plan = read(HERE / "selection.json")["draws"]
    data = [dict(seed=seed, pool=plan[str(seed)]["pool"], template=plan[str(seed)]["template"],
                 **{k: sum(g == k for g in split[seed].values()) for k in NAMES}) for seed in SEEDS]
    export(stage+"_support", data)
    return {k: sum(d[k] for d in data) for k in NAMES}


def inspection(step):
    split = support("inspect")
    records = group(f"look{step}")
    decisions = read(HERE / f"look{step}/decision.json")["choices"]
    for seed in SEEDS:
        counts = defaultdict(Counter)
        for (rid, a, b), donors in records.items():
            group_name = split[seed][f"{rid}-d0:0:{a}:{b}"]
            for side in SIDES:
                label = f"{side}_{seed}_uniform_s{step}"
                counts[group_name][side] += int(violation(int(b[-1]), [d[label] for d in donors]))
            counts[group_name]["moves"] += 1
        check(all(sum(v[side] for v in counts.values()) == decisions[str(seed)]["alerts"][side]
                  for side in SIDES), "flag partition")
        for name in NAMES:
            row = counts[name]
            yield dict(step=step, seed=seed, exposure=name, moves=row["moves"],
                       left=row["left"], right=row["right"], left_minus_right=row["left"]-row["right"])


def scores():
    split = support("test")
    decisions = read(HERE / "look2/decision.json")["tickets"]
    outcome = read(HERE / "result.json")
    data = defaultdict(dict)
    with (HERE / "directions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            data[row["fit"]][row["direction"]] = (int(row["full"]), int(row["kept"]))
    for seed in SEEDS:
        tickets = decisions[str(seed)]
        counts = {name: Counter() for name in NAMES}
        for uid, name in split[seed].items():
            stats = counts[name]
            before, after = [{s: data[f"{s}_{seed}_uniform_s{step}"][uid] for s in SIDES}
                             for step in (2, 6)]
            current = sum(held[0] for held in before.values())
            risk = data["copy"][uid][1] * all(ok[1] for ok in before.values())
            stats.update(moves=1, both_failed=int(current == 0), both_passed=int(current == 2),
                         separate=int(current == 1), risk=risk)
            for s in SIDES:
                w = Q(tickets[s]-1, 2)
                hit, kept = after[s]
                stats.update(start=w*before[s][0], end=w*hit, gain=w*(hit-before[s][0]),
                             repaired=w*hit*(current == 0), spoiled=w*(1-hit)*(current == 2),
                             separate_end=w*hit*(current == 1), fresh=w*(1-kept)*risk)
        totals = outcome["future"]["paired"][str(seed)]
        keys = ("start", "end", "gain", "repaired", "spoiled", "separate_end", "fresh")
        for k in keys:
            check(sum(v[k] for v in counts.values()) == Q(totals["late6"][k])-Q(totals["blind6"][k]),
                  ("forecast partition", seed, k))
        for name, stats in counts.items():
            check(stats["end"] == stats["repaired"]-stats["spoiled"]+stats["separate_end"], seed)
            yield dict(seed=seed, exposure=name,
                       **{k: stats[k] for k in ("moves", "both_failed", "both_passed", "separate", "risk", *keys)})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("inspect", "look1", "look2", "test", "evaluate"))
    part = cli.parse_args().stage
    if part in ("inspect", "test"):
        print(describe(part))
    elif part.startswith("look"):
        export(part+"_exposure", inspection(int(part[-1])))
    else:
        export("forecast_exposure", scores())
