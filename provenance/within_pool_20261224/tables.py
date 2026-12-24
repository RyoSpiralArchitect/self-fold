"""Readable, exact-value tables for exposure, transfer and selection diagnostics."""

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction as Q
from io import StringIO
from itertools import combinations

from experiments.relay_distillation import within_evidence as evidence
from experiments.relay_distillation.active_edit_panel import identify, read, require
from experiments.relay_distillation.active_edit_score import passes
from experiments.relay_distillation.allocation_choice import checkpoint
from experiments.relay_distillation.within_panel import HERE, MEASURE, PANELS, PLAN, SIDES, SEEDS, TEST, ACQUISITION, collect, fit_id
from provenance.six_updates_20261222.tables import transfer_detail
from experiments.relay_distillation.within_score import CONTROLS, compare, metric, protected


def export(name, data):
    data = list(data)
    require(data, f"No records for {name}")
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    for row in data:
        require(row.keys() == data[0].keys(), f"Incomplete row for {name}")
        writer.writerow(row)
    path = HERE / (name + ".csv")
    raw = stream.getvalue().encode()
    if path.exists():
        require(path.read_bytes() == raw, f"Changed export {name}")
    else:
        path.write_bytes(raw)


def support(stage):
    counts = []
    for group in ("glen" if stage == "inspect" else "vale",):
        blocks = [b for b in PANELS[stage] if b.startswith(group)]
        endpoints = [u for b in blocks for u in read(HERE / b / "qualified.json")["endpoints"]]
        for c in ("all", 0, 1):
            selected = [u for u in endpoints if c == "all" or u["clause"] == c]
            valid = [u for u in selected if u["eligible"]]
            sizes = Counter((u["table"], u["clause"]) for u in valid)
            directions = sum(k*(k-1) for k in sizes.values())
            by_target = Counter(u["op"] for u in valid for _ in range(sizes[u["table"], u["clause"]]-1))
            require(sum(by_target.values()) == directions, "Endpoint inventory")
            hits = sum(sum(u["donor_hits"]) for u in selected)
            counts.append(dict(bank=group, clause=c, tables=len({u["table"] for u in selected}),
                               choices=16*len(selected), correct=hits, endpoints=len(selected),
                               qualified=len(valid), usable_tables=len({t for (t, _), v in sizes.items() if v > 1}),
                               usable_menus=len({t.rsplit("-", 1)[0] for (t, _), v in sizes.items() if v > 1}),
                               directions=directions, **{f"to_{r}": by_target[f"set{r}"] for r in range(4)}))
    require(sum(c["directions"] for c in counts if c["clause"] == "all") == len(collect(PANELS[stage])[0]),
            "Direction inventory")
    export(stage + "_coverage", counts)
    return [c for c in counts if c["clause"] == "all"]


def sampling():
    selections = evidence.selection()
    units, cases, _ = collect(ACQUISITION)
    by_id = {identify(u): u for u in units}
    samples = []
    summary = []
    for pool in ("cedar", "birch"):
        pair_sets, noun_sets = [], []
        for seed, (owner, template) in PLAN.items():
            if pool != owner:
                continue
            across = []
            for side in SIDES:
                keys = selections[fit_id(side, seed)]
                chosen = [by_id[k] for k in keys]
                names = {cases[u["donor_ids"][0], 0]["menu"] for u in chosen}
                pairs = {k for k in keys if by_id[k]["recipient_op"] < by_id[k]["source_op"]}
                require(len(pairs) == len(names) == 6 and len(chosen) == 12, "Invalid sampling unit")
                pair_sets.append(pairs)
                noun_sets.append(names)
                distribution = Counter()
                for k, u in zip(keys, chosen, strict=True):
                    c = cases[u["donor_ids"][0], 0]
                    distribution[c["mask"], c["clause"], u["recipient_op"], u["source_op"]] += 1
                    samples.append(dict(pool=pool, seed=seed, template=template, side=side,
                                        direction=k, noun=c["menu"], mask=c["mask"], clause=c["clause"],
                                        origin=u["recipient_op"], destination=u["source_op"]))
                across.append(distribution)
            require(across[0] == across[1] and noun_sets[-2].isdisjoint(noun_sets[-1]), "Unmatched draws")
        overlaps = [len(a & b) for a, b in combinations(pair_sets, 2)]
        summary.append(dict(pool=pool, pairs=sum(map(len, pair_sets)), distinct_pairs=len(set.union(*pair_sets)),
                            distinct_nouns=len(set.union(*noun_sets)), distinct_batches=len({tuple(sorted(x))
                            for x in pair_sets}), mean_overlap=Q(sum(overlaps), len(overlaps)),
                            max_overlap=max(overlaps), distinct_tables=len(
                                {by_id[k]["table"] for k in set.union(*pair_sets)})))
    export("exposure", samples)
    export("overlap", summary)
    return summary


def ranking(stage):
    choices = evidence.decision(stage)["choices"]
    rows = []
    for seed, record in choices.items():
        rows.append(dict(seed=seed, pool=PLAN[int(seed)][0], template=PLAN[int(seed)][1], **record["alerts"], order="|".join(record["ranking"]),
                         tied="|".join(record["tied"]), fixed=record["winner"]))
    export(stage + "_choices", rows)
    return rows


def detail(result, plans):
    rows = []
    for seed in SEEDS:
        first, plan = (r[str(seed)] for r in plans)
        candidates = result["candidates"]
        for step in evidence.READ_STEPS:
            scores = {p: candidates[checkpoint(fit_id(p, seed), step)] for p in SIDES}
            greatest = max(x["full"] for x in scores.values())
            for p in SIDES:
                rows.append(dict(seed=seed, pool=PLAN[seed][0], side=p, step=step, flags1=first["alerts"][p], flags2=plan["alerts"][p],
                                 weight1=Q(int(p in first["tied"]), len(first["tied"])),
                                 fixed=int(plan["winner"] == p), minimum=int(p in plan["tied"]),
                                 weight2=Q(int(p in plan["tied"]), len(plan["tied"])),
                                 **scores[p], shortfall=greatest-scores[p]["full"]))
    export("candidate_outcomes", rows)
    export("paired_scores", (dict(seed=seed, rule=k, **values)
                              for seed, outcomes in result["paired"].items() for k, values in outcomes.items()))
    export("contrasts", (dict(contrast=k, **values["mean"], wins=values["wins"], ties=values["ties"],
                            defeats=values["losses"], meets=int(values["criterion"]),
                            primary=int(k in {"late6-"+b for b in CONTROLS}))
                         for k, values in result["contrasts"].items()))


def changes(units, plans):
    """Distinguish a newly lost protected row on an already failed move from a full regression."""
    for seed in SEEDS:
        for pool in SIDES:
            model = fit_id(pool, seed)
            for before, after in (("copy", 1), ("copy", 2), ("copy", 6), ("copy", 8), (1, 2), (2, 6), (6, 8)):
                left = "copy" if before == "copy" else checkpoint(model, before)
                right = checkpoint(model, after)
                fixes = sum(passes(u, right) and not passes(u, left) for u in units)
                regressions = sum(passes(u, left) and not passes(u, right) for u in units)
                lost = [u for u in units if protected(u, left) and not protected(u, right)]
                gained = [u for u in units if not protected(u, left) and protected(u, right)]
                each = Counter(r for u in lost for r in range(4)
                               if r != int(u["source_op"][-1]) and u["row_hits"][right][r] < 4)
                start, end = [sum(passes(u, k) for u in units) for k in (left, right)]
                require(start + fixes - regressions == end, "Unreconciled change")
                yield dict(seed=seed, pool=PLAN[seed][0], side=pool, fixed=int(plans[str(seed)]["fit"] == model),
                           minimum=int(pool in plans[str(seed)]["tied"]),
                           before=before, after=after, start=start, end=end, fixes=fixes, regressions=regressions,
                           retention_lost=len(lost), retention_recovered=len(gained),
                           already_incomplete=sum(not passes(u, left) for u in lost),
                           lost_old_address=sum(u["row_hits"][right][int(u["recipient_op"][-1])] < 4 for u in lost),
                           lost_but_target_correct=sum(u["arms"][right]["new_address_hits"] == 4 for u in lost),
                           **{f"lost_row{r}": each[r] for r in range(4)})


def sensitivity(units, result, plans):
    """Reuse the prespecified choices. Every remaining eligible table retains one vote."""
    tables = defaultdict(list)
    for u in units:
        tables[u["table"].rsplit("-", 1)[0]].append(u)

    def point(kind, name, control, d, verdict):
        return dict(unit=kind, omitted=name, control=control, **d,
                    passes=int(verdict["controls"][control]), joint=int(verdict["joint"]),
                    against_focus=verdict["against_focus"])

    for seed, row in result["omissions"].items():
        for key, values in row["deltas"].items():
            yield point("seed", seed, key, values, row["primary"])
    for noun in sorted(tables):
        other = [u for k, rows in tables.items() if k != noun for u in rows]
        if not other or not any(protected(u, "copy") for u in other):
            continue
        scores = {m: metric(other, m) for m in result["candidates"]}
        compared = compare(scores, *plans)
        for k in CONTROLS:
            v = compared["contrasts"]["late6-"+k]["mean"]
            yield point("noun", noun, k, v, compared["primary"])


def subgroups(units, result, plans):
    """Describe support after scoring. Never reselect on a subgroup."""
    cuts = {"clause": lambda u: str(u["clause"]),
            "destination": lambda u: u["source_op"],
            "noun": lambda u: u["table"].rsplit("-", 1)[0],
            "half": lambda u: "1-6" if u["block"] in TEST[:6] else "7-12",
            "layout": lambda u: str(int(u["table"].rsplit("-", 1)[1]))}
    for cut, category in cuts.items():
        groups = defaultdict(list)
        for u in units:
            groups[category(u)].append(u)
        if cut in ("clause", "destination", "layout"):
            require({k: len(v) for k, v in groups.items()} == result["coverage"]["test"][cut],
                    "Scoring breakdown changed")
        sums = Counter()
        for group, part in sorted(groups.items()):
            scores = {fit: metric(part, fit) for fit in result["candidates"]}
            means = compare(scores, *plans)["means"]
            for name in ("copy", *means):
                values = metric(part, "copy") if name == "copy" else means[name]
                sums[name] += values["full"]
                yield dict(cut=cut, group=group, directions=len(part), tables=len({u["table"] for u in part}),
                           protected=sum(protected(u, "copy") for u in part), rule=name, **values)
        for rule, total in sums.items():
            ref = result["copy"] if rule == "copy" else result["means"][rule]
            require(total == Q(ref["full"]), f"Nonadditive complete counts for {rule}")


def final_tables():
    result = read(HERE / "result.json")
    require(result["primary"] is not None, "No scoring support")
    plans = tuple(evidence.decision(k)["choices"] for k in ("look1", "look2"))
    units = evidence.measurements("evaluate")
    labels = ["copy", *result["candidates"]]
    detail(result, plans)
    export("growth", (dict(contrast=k, **values["mean"]) for k, values in result["growth"].items()))
    export("changes", changes(units, plans[1]))
    export("directions", transfer_detail(units, labels))
    export("sensitivity", sensitivity(units, result, plans))
    export("subgroups", subgroups(units, result, plans))
    return dict(eligible=len(units), decisions=result["primary"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("screen", *PANELS, *MEASURE))
    stage = cli.parse_args().stage
    if stage in PANELS:
        print(support(stage))
    elif stage == "screen":
        print(sampling())
    elif stage in evidence.LOOK:
        print(ranking(stage))
    else:
        print(final_tables())
