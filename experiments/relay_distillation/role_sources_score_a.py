"""Report both the full directed panel and the single intact-qualified subset."""

from experiments.relay_distillation import role_sources_factors as f
from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_units as u

# Relative bits in each numeric code refer to supplier donor, supplier clause,
# visible donor and visible clause, in that order. See role_sources_factors.
ANCHORS = ("0000", "0010", "1000", "1010", "rows/0", "rows/1", "bare/0",
           "opposite_rows/0.visible", "neutral_00", "neutral_10")


def grouped(data, keys, detail):
    return {name: u.total((data[k] for k in subset), move=True)
            for name, subset in u.strata(keys) if detail or name in ("all", "clause0", "clause1")}


def on_same_moves(result, keys):
    joint = result["0000"]
    internal = result["rows/0"]
    visible = result["neutral_00"]
    opposite = result["opposite_rows/0.visible"]
    separated = {k for k in keys if internal[k].complete and opposite[k].complete}
    controls = ("0000", "0010", "1000", "1010", "rows/0", "rows/1", "opposite_rows/0.visible",
                "bare/0", "neutral_00", "neutral_10", "neutral_rows")
    return dict(joint_internal_visible=u.three_way(joint, internal, visible, keys),
                gate=u.gate(joint, internal, visible, keys) if f.both_orders(keys) else None,
                cross_prefix_both=len(separated), cross_prefix_both_orders=len(f.both_orders(separated)),
                ids=[list(k) for k in sorted(separated)],
                changes_from_agreement={name: u.compare(joint, result[name], keys) for name in controls[1:]},
                changes_from_previous_condition={name: u.compare(result["0010"], result[name], keys)
                                                 for name in controls if name != "0010"})


def gain_changes(scores, keys):
    result = {}
    for route in scores["copy"]:
        before, after = scores["copy"][route], scores["four"][route]
        changes = {}
        for label, selection in u.strata(keys, omissions=route in ANCHORS):
            if route in ANCHORS or label in ("all", "clause0", "clause1"):
                changes[label] = u.compare(before, after, selection)
        result[route] = changes
    return result


def subpanel(scores, keys):
    summary = {"moves": len(keys), "both_orders": len(f.both_orders(keys)),
               "gain_changes": gain_changes(scores, keys)}
    for g, result in scores.items():
        summary[g] = dict(routes={name: grouped(data, keys, name in ANCHORS) for name, data in result.items()},
                          patterns=f.patterns(result, keys), switches=f.switches(result, keys),
                          cooperation=on_same_moves(result, keys))
    return summary


def summary(panels, scores):
    intact, eligible = u.qualification(panels)
    keys = set(scores["copy"]["0000"])
    return dict(intact={name: u.total(intact[k] for k in group) for name, group in u.strata(intact)},
                all=subpanel(scores, keys), qualified=subpanel(scores, eligible))


def main():
    panels = r.banks()
    result = summary(panels, f.score_moves(panels))
    p.save_once(p.HERE / "exchange.json", result)
    for dataset in ("all", "qualified"):
        print(dataset, result[dataset]["moves"], "moves")
        for arm in p.GAINS:
            routes = result[dataset][arm]["routes"]
            print(arm, {label: routes[label]["all"]["complete"] for label in ANCHORS})
            print(arm, result[dataset][arm]["patterns"]["all_orders"])


if __name__ == "__main__":
    main()
