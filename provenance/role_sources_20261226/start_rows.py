"""On the same destination, require the supplier switch from all three other rows."""

from collections import Counter
from itertools import product

from experiments.relay_distillation import role_sources_cross as cross, role_sources_panel as p
from experiments.relay_distillation import role_sources_receipts as r, role_sources_routes as routes
from experiments.relay_distillation import role_sources_score_b as scoring, role_sources_units as u
from experiments.relay_distillation.active_edit_panel import require
from provenance.role_sources_20261226 import reversal


def read_success(results, k, condition, measure):
    routes = ["S4.late"]
    if condition == "both_tables":
        routes.append("S4.cross.visible")
    if measure == "top":
        return all(results[name][k].greedy_hits == 16 for name in routes)
    return all(getattr(results[name][k], measure) for name in routes)


def starts(unpatched, moves, keys, condition, measure, match_orders):
    """Keep identities of passing i values until both clause orders have been compared."""
    bins = {name: [0]*4 for name in ("b_pass", "b_fail")}
    ids, nouns = [], Counter()
    for table, c, j in keys:
        if match_orders and c == 1:
            continue
        orders = p.ORDERS if match_orders else (c,)
        ok = all(read_success(unpatched, (table, a, j), condition, measure) for a in orders)
        passed = sum(all(getattr(moves[table, a, i, j], measure) for a in orders)
                     for i in range(4) if i != j)
        bins["b_pass" if ok else "b_fail"][passed] += 1
        if passed == 3:
            nouns[u.noun((table, c, j))] += 1
            if measure == "complete" and match_orders:
                ids.append([table, j, ok])
    whole = [x+y for x, y in zip(*bins.values(), strict=True)]
    return dict(n=sum(whole), by_starts=whole, b_passes=sum(bins["b_pass"]), **bins,
                all_three_nouns=dict(nouns), **({"all_three_ids": sorted(ids)}
                                                if measure == "complete" and match_orders else {}))


def compare(unpatched, moves, switch_counts):
    summary = {}
    labels = {"complete": ("complete", "matched_orders"), "top": ("top", "top_matched_orders"),
              "target": ("target", None), "protected": ("protected", None)}
    for condition, arm in product(("rows", "both_tables"), p.GAINS):
        tests = summary.setdefault(condition, {}).setdefault(arm, {})
        ref = switch_counts[condition]["all"][arm]
        for measure, names in labels.items():
            tests[measure] = {}
            for both, expected in enumerate(names):
                result = starts(unpatched, moves[condition][arm], unpatched["S4.late"], condition, measure, both)
                require(result["n"] == (384 if both else 768), "Wrong destination count")
                if expected is not None:
                    hits = sum(i*n for i, n in enumerate(result["by_starts"]))
                    require(hits == ref[expected], "Destination and direction totals differ")
                tests[measure]["both_orders" if both else "all"] = result
    return summary


if __name__ == "__main__":
    panels = r.banks()
    writer = r.written(panels)
    unpatched, _, _ = scoring.outcomes(panels, writer, routes.verified(panels, writer))
    moves = reversal.units(cross.verified(panels))
    result = compare(unpatched, moves, p.read(p.HERE / "reversal.json"))
    p.save_once(p.HERE / "start_rows.json", result)
    for condition in result:
        for arm in p.GAINS:
            print(condition, arm, [(k, v["by_starts"], v["b_passes"])
                                  for k, v in result[condition][arm]["complete"].items()])
