"""A test over all visible tables and a matched check of each unedited row."""
from collections import Counter, defaultdict
import csv
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_views as v, row_order_panel as q
from experiments.relay_distillation import row_order_views as plan
from experiments.relay_distillation.active_edit_panel import require, save_once
from experiments.relay_distillation.row_order_reader_scores import visible_grid
from experiments.relay_distillation.row_order_writer_scores import write_csv


def panels(cases, values):
    with (q.HERE/"history.csv").open(newline="") as stream:
        history = {(s["noun"], int(s["mask"]), int(s["clause"]), int(s["j"])): s
                   for s in csv.DictReader(stream)}
    groups = []
    for key, case in cases.items():
        t, c, j = key
        a = case["mask"]
        if a >= 8:
            continue
        indices = (key, (plan.routes.complementary(case), c, j))
        old = history.pop((case["menu"], a, c, j))
        paired = (a, 15-a)
        joint = {(m, k): [values[h][m, k] for h in indices] for m, k in plan.VIEWS.values()}
        base = [(m, 0) for m in paired]
        new = [mk for mk in joint if mk not in base]

        def number(keys, field):
            def ok(x):
                return x.greedy_hits == 16 if field == "top" else getattr(x, field)
            return sum(all(ok(x) for x in joint[mk]) for mk in keys)

        explored = dict(original=base, rotated=list(product(paired, q.SHIFTS)),
                        six=[(m, 0) for m in q.MASKS], added=new, every=list(joint))
        flags = {label: number(views, "complete") == len(views) for label, views in explored.items()}
        require(flags["original"] == (old["strong"] == "True") and len(new) == 22,
                "Old paired success changed")
        record = dict(table=t, clause=c, j=j, noun=case["menu"], history=int(old["starts_changed_four"]),
                      earlier_written=old["written"] == "True", **flags,
                      both_target=number(joint, "target") == 24,
                      both_kept=number(joint, "protected") == 24, every_top=number(joint, "top") == 24,
                      passed=number(joint, "complete"), extra_passed=number(new, "complete"))
        groups.append(record)
    require(not history and len(groups) == 384, "Different historical support")
    return groups


def summarize(group):
    fields = ("original", "rotated", "six", "added", "every", "every_top", "both_target", "both_kept")
    return dict(n=len(group), **{field: sum(v[field] for v in group) for field in fields},
                histogram=dict(sorted(Counter(str(row["extra_passed"]) for row in group).items())))


def witnesses(group):
    orders = defaultdict(list)
    for line in group:
        orders[line["table"], line["j"]].append(line)
    require(len(orders) == 192 and all(len(g) == 2 for g in orders.values()), "Missing role order")
    fields = ("original", "rotated", "six", "added", "every", "every_top", "both_target", "both_kept")
    return dict(n=len(orders), **{f: sum(all(x[f] for x in g) for g in orders.values()) for f in fields})


def switches(cases, data):
    totals = defaultdict(Counter)
    six = Counter()
    for (t, c, j), case in cases.items():
        maps = {}
        for m in q.MASKS:
            owners = [v.answers(data[f"{t}-c{c}-d{d}"][p.OPS[j]][f"{m:02}.0"]["votes"]) for d in p.ORDERS]
            maps[m] = [all(owners[d][2*h+o] == (d if h == j else (m >> h) & 1)
                           for d, o in product(p.ORDERS, repeat=2)) for h in q.SHIFTS]
        for h in q.SHIFTS:
            if j == h:
                continue
            zeros = [m for m in q.MASKS if not m >> h & 1]
            ones = [m for m in q.MASKS if m >> h & 1]
            require(len(zeros)*len(ones) == 9, "Missing visible switch")
            for left, right in product(zeros, ones):
                other = maps[left][h] and maps[right][h]
                target = maps[left][j] and maps[right][j]
                for label in ("all", f"other{h}", f"destination{j}"):
                    totals[label].update(dict(n=1, follows=other, target=target, joint=other and target))
            other = all(x[h] for x in maps.values())
            target = all(x[j] for x in maps.values())
            six.update(dict(n=1, follows=other, target=target, joint=other and target))
    return dict(pairs=totals, all_six=six)


def main():
    banks = r.banks()
    inputs = plan.verified(banks, plan.old_readouts(banks))
    cases, values = visible_grid(banks, inputs)
    trials = panels(cases, values)
    result = dict(overall=summarize(trials), both_clauses=witnesses(trials),
                  prior_pass=summarize([x for x in trials if x["original"]]),
                  earlier_writer=summarize([x for x in trials if x["earlier_written"]]),
                  all_starts=summarize([x for x in trials if x["history"] == 3]),
                  fewer_starts=summarize([x for x in trials if x["history"] < 3]),
                  per_address={str(j): summarize([x for x in trials if x["j"] == j]) for j in q.SHIFTS},
                  switches=switches(cases, inputs))
    save_once(q.HERE/"robustness.json", result)
    write_csv("robustness.csv", trials)
    for k in ("overall", "both_clauses", "prior_pass", "all_starts"):
        print(k, result[k])
    print("Non-edited switches", result["switches"]["pairs"]["all"])


if __name__ == "__main__":
    main()
