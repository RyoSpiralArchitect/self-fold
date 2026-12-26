"""Cross the assignment and presentation at fixed edited bytes. Standard library only."""
from collections import defaultdict
from itertools import product

from experiments.relay_distillation import role_sources_panel as p, role_sources_receipts as r
from experiments.relay_distillation import role_sources_units as u
from experiments.relay_distillation import row_order_panel as q, row_order_views as plan
from experiments.relay_distillation.active_edit_panel import require, save_once
from experiments.relay_distillation.row_order_writer_scores import paired, write_csv

MEASURES = ("complete", "target", "protected")
TYPES = ("same", "avoid", "touch", "complement")


def kind(mask, m, j):
    delta = mask ^ m
    if delta in (0, 15):
        return "same" if delta == 0 else "complement"
    require(delta.bit_count() == 2, "Unbalanced edit")
    return "touch" if delta >> j & 1 else "avoid"


def rows(m):
    return [(m >> j) & 1 for j in q.SHIFTS]


def get_id(t, c, d):
    return f"{t}-c{c}-d{d}"


def visible_grid(panels, views):
    outcomes, cases = {}, {}
    for panel in panels.values():
        for table, grid in p.tables(panel).items():
            for c, j in product(p.ORDERS, q.SHIFTS):
                key = table, c, j
                case = cases[key] = grid[c, 0]
                reads = [views[grid[c, d]["id"]][p.OPS[j]] for d in p.ORDERS]
                outcomes[key] = {}
                for name, (m, k) in plan.VIEWS.items():
                    votes = [s[name]["votes"] for s in reads]
                    outcomes[key][m, k] = u.score(votes, rows(m), j)
                require(len(outcomes[key]) == 24 and case["mask"] in q.MASKS, "Incomplete rotation")
    return cases, outcomes


def compare(left, right):
    require(len(left) == len(right), "Unmatched rows")
    return {measure: paired((getattr(x, measure) for x in left), (getattr(y, measure) for y in right))
            for measure in MEASURES}


def describe(cases, values):
    groups, matches = defaultdict(list), defaultdict(list)
    records = []
    for key, case in cases.items():
        t, c, j = key
        a = case["mask"]
        for (m, k), result in values[key].items():
            cat = kind(a, m, j)
            slot = q.rotation(k).index(j)
            addressed = [f"address.{j}", f"slot.{slot}", f"shift.{k}",
                         f"address_slot.{j}.{slot}", f"clause.{c}", f"noun.{case['menu']}",
                         f"shape.{min(a,15-a)}", "all"]
            for name in addressed:
                groups[cat, name].append(result)
                if cat == "touch":
                    # Avoiding the destination flips exactly the two remaining addresses.
                    matches["avoid_to_touch", name].append((values[key][15-m, k], result))
                if cat != "same":
                    matches["same_to_"+cat, name].append((values[key][a, k], result))
            if k:
                matches[f"{cat}_to_shift_{k}", "all"].append((values[key][m, 0], result))
            stored, shown = (a >> j) & 1, (m >> j) & 1
            by_donor = []
            for d in p.ORDERS:
                choices = result.destination[2*d:2*d+2]
                hit = all(x == d for x in choices)
                by_donor.append(hit)
                for name in ("all", f"address.{j}", f"slot.{slot}"):
                    groups[cat, name+".agrees" if d == shown else name+".conflicts"].append(hit)
            records.append(dict(table=t, clause=c, j=j, visible=m, shift=k, slot=slot, change=cat,
                                stored=stored, shown=shown, target=int(result.target),
                                agrees=int(by_donor[shown]), conflicts=int(by_donor[1-shown]),
                                kept=int(result.protected), complete=int(result.complete),
                                target_hits=result.target_hits, protected_hits=result.protected_hits,
                                ties=result.ties, greedy_hits=result.greedy_hits, pattern=result.pattern()))
    stats = {cat: {} for cat in TYPES}
    for (cat, label), entries in groups.items():
        if label.endswith((".agrees", ".conflicts")):
            stats[cat][label] = dict(n=len(entries), correct=sum(entries))
        else:
            stats[cat][label] = u.total(entries)
    deltas = {}
    for (name, label), items in matches.items():
        left, right = zip(*items, strict=True)
        deltas.setdefault(name, {})[label] = compare(left, right)
    return dict(by_type=stats, paired=deltas), records


def survives(flags, keys):
    """Cross two origins and both assignments for the same edit, then match clause order."""
    passing = [key for key in keys if flags[key]]
    return dict(n=len(keys), complete=len(passing), both_clauses=sum(
        flags[t, 1, j] for t, c, j in passing if not c))


def aligned_control(raw, key, masks):
    """Can the same hidden-only answer pass either reading without any report?"""
    t, c, j = key
    votes = [raw[get_id(t, c, d)]["edits"][p.OPS[j]]["cells"]["P.none"]["votes"] for d in p.ORDERS]
    return not any(u.score(votes, rows(m), j).complete for m in masks)


def common_reports(case, written):
    """Two original sources. No rerun with a rotated input can stand in for either."""
    t, c = case["table"], case["clause"]
    arms = ("original", "output1", "output2", "output3", "menu")
    return {arm: all(written[get_id(t, c, d)][arm]["text"] == q.visible(case, case["mask"], q.ARMS[arm][1])
                     for d in p.ORDERS) for arm in arms}


def intersections(cases, values, written, raw):
    """Read an exact emission from observed bytes. Flag every failure in the full denominator."""
    from experiments.relay_distillation.role_sources_routes import complementary
    keys = [k for k, s in cases.items() if s["mask"] < 8]
    require(len(keys) == 384, "Missing complementary pair")
    crossed, stored, controls, exact, top = {}, {}, {}, {}, {}
    out = []
    for key in sorted(keys):
        case = cases[key]
        t, c, j = key
        inds = (key, (complementary(case), c, j))
        masks = [cases[side]["mask"] for side in inds]
        no_hidden = all(aligned_control(raw, pos, masks) for pos in inds)
        controls[key] = no_hidden
        writers = [common_reports(cases[idx], written) for idx in inds]
        exact[key] = {a: all(w[a] for w in writers) for a in writers[0]}
        crossed[key], stored[key], top[key] = {}, {}, {}
        for k in q.SHIFTS:
            # At any fixed prefix the text alone, with no owner signal, would be identical for both.
            both = [values[side][m, k] for side, m in product(inds, masks)]
            stored[key][k] = all(values[side][cases[side]["mask"], k].complete for side in inds)
            crossed[key][k] = no_hidden and all(x.complete for x in both)
            top[key][k] = all(x.greedy_hits == 16 for x in both)
            native = "original" if not k else f"output{k}"
            out.append(dict(table=t, clause=c, j=j, shift=k, exact=int(exact[key][native]),
                            eligible=int(no_hidden), aligned=int(stored[key][k]), supplied=int(crossed[key][k]),
                            greedy=int(top[key][k]), written=int(crossed[key][k] and exact[key][native]),
                            reset=int(crossed[key][0] and exact[key][native]),
                            all_assignments=int(all(values[h][m, k].complete for h, m in product(inds, q.MASKS)))))
    prev = p.read(p.HERE/"crossed_reports.json")
    require({k for k in keys if crossed[k][0]} == {tuple(k) for k in prev["S4"]["signed_strict_ids"]},
            "Baseline supplied set changed")
    baseline = {k: crossed[k][0] and exact[k]["original"] for k in keys}
    require({k for k in keys if baseline[k]} == {tuple(k) for k in prev["P4"]["signed_strict_ids"]},
            "Baseline generated set changed")

    def count(flags):
        return dict(**survives(flags, keys), vs_self=paired((baseline[k] for k in keys),
                                                          (flags[k] for k in keys)))

    joined = {}
    for a in ("original", "menu", "output1", "output2", "output3"):
        joined[a] = dict(exact=count({key: exact[key][a] for key in keys}), display={})
        for shift in q.SHIFTS:
            flags = {key: exact[key][a] and crossed[key][shift] for key in keys}
            joined[a]["display"][str(shift)] = dict(**count(flags),
                also_top=sum(flags[key] and top[key][shift] for key in keys))
    supplied = {str(k): dict(aligned=sum(stored[key][k] for key in keys),
                            **survives({key: crossed[key][k] for key in keys}, keys),
                            also_top=sum(crossed[key][k] and top[key][k] for key in keys)) for k in q.SHIFTS}
    stable = survives({key: all(crossed[key].values()) for key in keys}, keys)
    return dict(supplied=supplied, all_shifts=stable, controls=sum(controls.values()), join=joined), out


def main():
    panels = r.banks()
    writer = r.written(panels)
    written = q.writers(panels, writer)
    raw = plan.routes.verified(panels, writer)
    cases, values = visible_grid(panels, plan.verified(panels, raw))
    view, records = describe(cases, values)
    join, grid = intersections(cases, values, written, raw)
    require(len(records) == 18432 and len(grid) == 1536, "Unexpected readout count")
    write_csv("reader.csv", records)
    write_csv("order_pairs.csv", grid)
    save_once(q.HERE/"reader.json", view)
    save_once(q.HERE/"intersection.json", join)
    for name in TYPES:
        print(name, view["by_type"][name]["all"])
    print(join["supplied"], join["all_shifts"])
    for a, test in join["join"].items():
        print(a, test["exact"]["complete"], [row["complete"] for row in test["display"].values()])


if __name__ == "__main__":
    main()
