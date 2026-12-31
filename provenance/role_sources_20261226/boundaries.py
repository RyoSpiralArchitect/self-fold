"""Descriptive timing and assignment breakdowns on the same closed reads.

No choice here changes the primary P4.late test. The earlier or shorter
joins have no complementary-report intervention, so their counts cannot
satisfy that stronger test.
"""

from collections import Counter, defaultdict
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_routes as routes, role_sources_score_b as scoring
from experiments.relay_distillation import role_sources_units as u
from experiments.relay_distillation.active_edit_panel import require

CONTROLS = {"pre": "Z.none", "late": "P.none", "last8": "P.end8", "split": "role.none"}


def generality(data, keys):
    """Count complete commands over all six assignments within a menu and both orders."""
    groups = defaultdict(list)
    for k in keys:
        _, c, j = k
        groups[u.noun(k), c, j].append(data[k].complete)
    require(len(groups) == 128 and all(len(g) == 6 for g in groups.values()), "Missing assignments")
    complete = {k for k, unit in groups.items() if all(unit)}
    by_order = {f"clause{c}": dict(sorted(Counter(sum(g) for k, g in groups.items()
                                                if k[1] == c).items())) for c in p.ORDERS}
    both = sum(c == 0 and (word, 1, j) in complete for word, c, j in complete)
    repeated = sum(c == 0 and data[t, 0, j].complete and data[t, 1, j].complete for t, c, j in keys)
    return dict(all_six=len(complete), all_six_both_orders=both,
                histogram_six=by_order, table_command_both_orders=repeated)


def compare_timing(scores, keys, same):
    results = {}
    for mode, step in product(routes.TEXT, CONTROLS):
        label = f"{mode}.{step}"
        if label not in scores:
            continue
        hidden = scores[CONTROLS[step]]
        joint = scores[label]
        text = scores[mode+".text"]
        strict = [k for k in keys if mode in routes.FOUR and same[mode][k[:2]]]
        gate = u.gate(joint, hidden, text, keys)
        comparisons = {}
        for group, subset in u.strata(keys):
            if group not in ("all", "clause0", "clause1", "half1", "half2"):
                continue
            comparisons[group] = dict(n=len(subset), hidden=u.compare(hidden, joint, subset),
                                      text=u.compare(text, joint, subset),
                                      joint_hidden_text=u.three_way(joint, hidden, text, subset))
        results[label] = dict(control=CONTROLS[step], comparisons=comparisons,
                              gate_passed=gate["passed"], generality=generality(joint, keys),
                              exact_same_four=u.three_way(joint, hidden, text, strict)
                              if mode in routes.FOUR else None)
    return results


def contrast(scores, keys):
    """Isolate a prefix change at fixed P30, with unchanged role donor and instruction."""
    conditions = ("intact", "opposed", "S4.late", "P4.late", "P6.late", "P.none")
    results = {}
    for left, right in product(conditions, conditions):
        if left == right:
            continue
        x, y = scores[left], scores[right]
        transitions = Counter((x[k].pattern(), y[k].pattern()) for k in keys)
        results[left+" to "+right] = dict(changes=u.compare(x, y, keys),
                                          destination={f"{a} to {b}": n
                                                       for (a, b), n in sorted(transitions.items())})
    return results


def summary(panels, written, raw):
    scores, twins, same = scoring.outcomes(panels, written, raw)
    return dict(timing=compare_timing(scores, twins, same), prefix=contrast(scores, twins),
                by_target={label: {str(j): u.total(data[k] for k in twins if k[2] == j)
                                   for j in range(4)} for label, data in scores.items()
                           if label in ("intact", "opposed", "P.none", "L", "Z6.cut", "role.none",
                                        "P4.late", "P4.split", "S4.late", "S4.split")})


if __name__ == "__main__":
    panels = r.banks()
    written = r.written(panels)
    result = summary(panels, written, routes.verified(panels, written))
    p.save_once(p.HERE / "timing.json", result)
    for name, row in result["timing"].items():
        print(name, row["comparisons"]["all"]["joint_hidden_text"]["100"],
              row["generality"]["all_six_both_orders"], row["gate_passed"])
