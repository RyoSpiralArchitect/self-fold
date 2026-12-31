"""Trace one successful six-table read and a narrower contrast available on new nouns."""
import argparse
from collections import Counter
import csv
from itertools import product

from experiments.relay_distillation import role_sources_receipts as r, role_sources_panel as p, role_sources_views as v
from experiments.relay_distillation import row_order_panel as q, row_order_views as plan, row_order_crossing as crossing
from experiments.relay_distillation import row_order_reader_scores as reader
from experiments.relay_distillation.active_edit_panel import require, save_once


def group_names(case):
    return " ".join(name.split()[0] for name in case["options"])


def development():
    panels = r.banks()
    writer = q.writers(panels, r.written(panels))
    raw = plan.old_readouts(panels)
    views = plan.verified(panels, raw)
    cases, scores = reader.visible_grid(panels, views)
    index = {(case["menu"], case["mask"]): cid for (cid, _, _), case in cases.items()}
    require(len(index) == 16*6, "Missing visible assignment")
    qualifying = []
    total = Counter()
    for (t, c, j), case in cases.items():
        noun, m = case["menu"], case["mask"]
        if c or m >= 8:
            continue
        same_pair = [index[noun, h] for h in (m, 15-m)]
        states = list(product(same_pair, p.ORDERS, (j,)))
        isolated = all(reader.aligned_control(raw, key, q.MASKS) for key in states)
        counts = Counter()
        for b, clause, d in product(q.MASKS, p.ORDERS, p.ORDERS):
            visible_table = index[noun, b]
            text = writer[reader.get_id(visible_table, clause, d)]
            require(cases[visible_table, clause, j]["options"] == case["options"], "Different visible names")
            gold = q.visible(case, b, 0)
            counts["original"] += text["original"]["text"] == gold
            second = text["output1"]["text"]
            counts["reset"] += second == q.visible(case, b, 1) and crossing.reset(second) == gold

        by_order = []
        for k in q.SHIFTS:
            units = [scores[key][b, k] for key, b in product(states, q.MASKS)]
            by_order.append(dict(target=sum(x.target_hits for x in units), protected=sum(x.protected_hits for x in units),
                                 complete=sum(x.complete for x in units), greedy=sum(x.greedy_hits for x in units)))
        works = by_order[0]["complete"] == 24 and isolated
        total.update(n=1, isolated=int(isolated), supplied=int(works), original=int(works and counts["original"] == 24),
                     reset=int(works and counts["reset"] == 24), exact_reset=int(counts["reset"] == 24))
        if works:
            answers = {}
            for t0, c0, j0 in states:
                mask = cases[t0, c0, j0]["mask"]
                for visible, k, d in product(q.MASKS, q.SHIFTS, p.ORDERS):
                    rid = reader.get_id(t0, c0, d)
                    cell = views[rid][p.OPS[j0]][f"{visible:02}.{k}"]
                    key = f"{mask}.{c0}.{visible}.{k}.{d}"
                    answers[key] = "".join("?" if x is None else str(x) for x in v.answers(cell["votes"]))
            require(len(answers) == 192, "Missing answer cells")
            qualifying.append(dict(noun=noun, options=case["options"], adjectives=group_names(case), mask=m,
                                   command=j, writes=counts, by_order=by_order, answers=answers))
    require(total["n"] == 192, "Missing matched-clause cohort")
    return dict(counts=total, passing=qualifying)


def fresh():
    def records(filename):
        with (q.HERE/filename).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        keys = {(x["noun"], x["adjectives"], int(x["mask"]), int(x["clause"]), int(x["j"])): x for x in rows}
        require(len(keys) == len(rows) == 1152, "Unpaired record")
        return keys

    main, selected = records("fresh_pairs.csv"), records("selected_pairs.csv")
    require(main.keys() == selected.keys(), "Different selection inputs")
    individual = {}
    groups = {}
    for key in sorted(main):
        noun, words, m, c, j = key
        if c:
            continue
        outcomes = {}
        for name in (*crossing.FORMATS, "cue"):
            source = selected if name == "cue" else main
            pair = [source[noun, words, m, clause, j][name] for clause in p.ORDERS]
            require(set(pair) <= {"True", "False"}, "Unknown paired outcome")
            outcomes[name] = int(pair == ["True", "True"])
        cell = f"{words}.{m}.{j}"
        groups.setdefault(cell, Counter()).update(n=1, **outcomes)
        if cell == "large small.3.1":
            individual[noun] = outcomes
    require(len(individual) == 8 and len(groups) == 72 and all(g["n"] == 8 for g in groups.values()), "Missing noun")
    return dict(same_configuration=individual, comparisons=groups)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("read", "evaluate"))
    stage = cli.parse_args().stage
    result = development() if stage == "read" else fresh()
    save_once(q.HERE/f"{stage}_witness.json", result)
    print(result["counts"] if stage == "read" else result["comparisons"]["large small.3.1"])
