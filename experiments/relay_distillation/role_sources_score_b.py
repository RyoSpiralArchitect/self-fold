"""Audit local and cross-table cooperation independently of the 9B implementation."""

from collections import Counter
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_reports as reports, role_sources_routes as routes
from experiments.relay_distillation import role_sources_units as u
from experiments.relay_distillation.active_edit_panel import require


def outcomes(panels, written, raw):
    """The same physical judgments can be scored against either table. Never change j."""
    intact, _ = u.qualification(panels)
    same = {mode: {} for mode in routes.FOUR}
    twins = {}
    scores = {name: {} for name in routes.ROUTES}
    for panel in panels.values():
        for table, grid in p.tables(panel).items():
            for c in p.ORDERS:
                for mode in routes.FOUR:
                    same[mode][table, c] = reports.pair_flags(grid, c, mode, written)["identical_four"]
                for j, op in enumerate(p.OPS):
                    key = table, c, j
                    case = grid[c, 0]
                    twins[key] = routes.complementary(case), c, j
                    rows = case["rows"]
                    other = [1-a for a in rows]
                    pair = [raw[grid[c, d]["id"]]["edits"][op]["cells"] for d in p.ORDERS]
                    for name in routes.ROUTES:
                        votes = [cell[name]["votes"] for cell in pair]
                        scores[name][key] = u.score(votes, rows, j)
                        if name.endswith((".cross", ".split_cross")) or name in ("P.none", "role.none"):
                            scores.setdefault(name + ".visible", {})[key] = u.score(votes, other, j)
    require(set(twins) == set(intact) and all(twins[twin] == key for key, twin in twins.items()),
            "Missing opposite table")
    for key, twin in twins.items():
        for mode in routes.FOUR:
            require(scores[mode+".split_cross.visible"][key] == scores[mode+".split"][twin],
                    "Role-only edit was not held fixed across the table pair")
            if same[mode][key[:2]]:
                require(not scores[mode+".text"][key].target
                        and scores[mode+".yoke"][key] == scores[mode+".late"][key],
                        "A common text introduced donor information")
    return dict(scores, opposed=intact), twins, same


def witness(joint, cross, text, hidden, hidden_cross, identical, twins):
    """A stronger witness covers two assignments, each read with both report prefixes."""
    valid = {k for k in twins if identical[k[:2]]}
    local = {k for k in valid if joint[k].complete and not hidden[k].complete and not text[k].complete}
    first = {k for k, t in twins.items() if k < t}
    correct_pair = {k for k in first if joint[k].complete and joint[twins[k]].complete}
    same_both = {k for k in correct_pair if k in valid and twins[k] in valid}
    both = {k for k in first if k in local and twins[k] in local}
    strong = {k for k in both if cross[k].complete and cross[twins[k]].complete}
    strict = {k for k in strong if not hidden_cross[k].complete and not hidden_cross[twins[k]].complete}

    def both_orders(keys):
        return sum(c == 0 and (t, 1, j) in keys for t, c, j in keys)

    def partition(keys):
        return dict(total=len(keys), first=sum(k[1] == 0 for k in keys), last=sum(k[1] == 1 for k in keys),
                    nouns=dict(sorted(Counter(u.noun(k) for k in keys).items())))

    return dict(n=len(twins), pairs=len(first), exact_text=partition(valid),
                exact_and_complete=partition({k for k in valid if joint[k].complete}),
                joint_only=partition(local), joint_only_both_orders=both_orders(local),
                paired_complete=partition(correct_pair), paired_exact=partition(same_both),
                paired_joint_only=partition(both), crossed=partition(strong), crossed_strict=partition(strict),
                crossed_both_orders=both_orders(strong), strict_both_orders=both_orders(strict),
                crossed_ids=[list(k) for k in sorted(strong)], joint_only_ids=[list(k) for k in sorted(local)])


def compare_controls(scores, twins, same):
    results = {}
    for mode, step in product(routes.FOUR, ("late", "split")):
        name = f"{mode}.{step}"
        crossed = mode + (".cross.visible" if step == "late" else ".split_cross.visible")
        hidden_name = "P.none" if step == "late" else "role.none"
        joint, hidden, text = scores[name], scores[hidden_name], scores[mode+".text"]
        stats = witness(joint, scores[crossed], text, hidden, scores[hidden_name+".visible"],
                        same[mode], twins)
        results[name] = dict(witness=stats, gate=u.gate(joint, hidden, text, twins),
                             joint_hidden_text=u.three_way(joint, hidden, text, twins))
    return results


def route_summary(scores, keys):
    """Keep clause, half and noun summaries distinct from independent sampling claims."""
    main = {"intact", "opposed", "L", "Z6.cut", "P.none", "role.none", "P4.text", "P4.late",
            "P4.cross.visible", "P4.split", "S4.late", "S4.split", "Z4.late", "Z4.split"}
    return {name: {s: u.total(outcomes[k] for k in subset)
                   for s, subset in u.strata(keys) if name in main or s in ("all", "clause0", "clause1")}
            for name, outcomes in scores.items()}


def shifts(scores, keys):
    interesting = [
        ("L", "Z4.cut"), ("L", "Z6.cut"), ("intact", "P6.text"), ("intact", "P4.late"),
        ("opposed", "intact"), ("opposed", "S4.late"), ("opposed", "P4.late"),
        ("P.none", "intact"), ("P.none", "opposed"), ("P4.late", "P6.late"),
        ("P4.late", "Z4.late"), ("S4.late", "P4.late"), ("P4.late", "P4.split"),
    ]
    for mode in routes.TEXT:
        interesting.extend((mode+"."+before, mode+"."+after)
                           for before, after in (("text", "pre"), ("pre", "late"), ("text", "late")))
    for mode in routes.FOUR:
        interesting.extend([("P.end8", mode+".last8"), (mode+".last8", mode+".late"),
                            (mode+".late", mode+".yoke"), (mode+".late", mode+".cross.visible")])
    return {left+" to "+right: u.compare(scores[left], scores[right], keys) for left, right in interesting}


def diagnostic(scores):
    """Exploratory read of the observed 590 cases with preserved rows and a missed target."""
    opposed = scores["opposed"]
    kept = [k for k, x in opposed.items() if x.protected and not x.target]
    conditions = ("intact", "opposed", "P.none", "S4.late", "P4.late", "S4.split", "P4.split", "L")
    return {kind: {name: u.total(scores[name][k] for k in subset) for name in conditions}
            for kind, subset in (("kept_and_missed", kept),
                                 ("unchanged", [k for k, x in opposed.items() if x.pattern() == "unchanged"]))}


def summary(panels, written, raw):
    scores, twins, same = outcomes(panels, written, raw)
    return dict(routes=route_summary(scores, twins), cooperation=compare_controls(scores, twins, same),
                changes=shifts(scores, twins), exploratory=diagnostic(scores))


def main():
    panels = r.banks()
    written = r.written(panels)
    p.save_once(p.HERE / "reports.json", reports.audit(panels, written))
    result = summary(panels, written, routes.verified(panels, written))
    p.save_once(p.HERE / "readout.json", result)
    for name in ("intact", "opposed", "L", "Z6.cut", "P4.text", "P.none", "P4.late", "P4.split"):
        group = result["routes"][name]["all"]
        print(name, *(group[k] for k in ("complete", "target", "protected", "n")))
    for label, study in result["cooperation"].items():
        out = study["witness"]
        print(label, study["gate"]["passed"], out["joint_only"]["total"], out["crossed"]["total"])


if __name__ == "__main__":
    main()
