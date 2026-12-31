"""Paired position contrasts on identical policies. Equal weight per address and crossing."""

from collections import defaultdict
from itertools import product

from experiments.relay_distillation import row_order_panel as q, stored_start_panel as plan
from experiments.relay_distillation import stored_start_views as design
from experiments.relay_distillation.active_edit_panel import require, save_once
from experiments.relay_distillation.stored_start_summary import compare, NOUNS
from experiments.relay_distillation.stored_start_writing import export

EFFECTS = ("stored", "visible", "address", "matching")
METRICS = ("follow_events", "any_follow", "target", "kept", "passed")
K = plan.STARTS


def edges(grid, kind, effect):
    """Offer the first, named or matching condition second. Keep individual identities."""
    require(effect in EFFECTS, "Unknown effect")
    index = {x["j"]: q.DISPLAY.index(x["j"]) for x in grid[kind, 0, 0].values()}
    commands = {key: key.rsplit("-j", 1)[0] for key in grid[kind, 0, 0]}
    for key, row in grid[kind, 0, 0].items():
        j = row["j"]
        if effect == "address":
            if j != 2:
                continue
            for s, r in product(K, repeat=2):
                block = grid[kind, s, r]
                for h in (0, 1, 3):
                    other = block[f"{commands[key]}-j{h}"]
                    yield other, block[key]
            continue
        for fixed in K:
            focal = fixed if effect == "matching" else index[j]
            for other in K:
                if other == focal:
                    continue
                if effect == "stored":
                    yield grid[kind, other, fixed][key], grid[kind, focal, fixed][key]
                else:
                    yield grid[kind, fixed, other][key], grid[kind, fixed, focal][key]


def grouped(records, effect):
    """Use one address, one noun or one clause as the unit of a sensitivity check."""
    groups = defaultdict(list)
    for left, right in records:
        require(all(left[k] == right[k] for k in ("noun", "clause", "names", "mask")),
                "Different person pair or policy")
        if effect != "address":
            require(left["key"] == right["key"], "Treatment changed destination")
        for label in ("all", "clause."+str(right["clause"]), "noun."+right["noun"],
                      "address."+str(right["j"]), "names."+right["names"]):
            groups[label].append((left, right))
        if effect in ("stored", "visible"):
            unchanged = "r" if effect == "stored" else "s"
            varied = "source_slot" if effect == "stored" else "visible_slot"
            require(left[unchanged] == right[unchanged] and left[varied] and not right[varied],
                    "Incorrect first-place intervention")
            groups["fixed."+str(right[unchanged])].append((left, right))
            groups["other_slot."+str(left[varied])].append((left, right))
        elif effect == "matching":
            require(left["s"] == right["s"] == right["r"] and left["s"] != left["r"], "Bad match")
            groups["fixed."+str(right["s"])].append((left, right))
        else:
            require(left["j"] != 2 and right["j"] == 2 and left["s"] == right["s"]
                    and left["r"] == right["r"], "Bad named contrast")
            groups["other_address."+str(left["j"])].append((left, right))
    require(len(groups["all"]) == 1152*12, "Unbalanced contrast")
    stats = {tag: compare(data, METRICS) for tag, data in groups.items()}
    for noun in NOUNS:
        stats["omit."+noun] = {
            k: {key: value-stats["noun."+noun][k][key] for key, value in full.items()}
            for k, full in stats["all"].items()}
    return stats


def position_check(stats):
    def net(tag):
        return stats[tag]["follow_events"]["net"]

    directions = {k: net(k) for k in stats if k.startswith("address.")}
    checks = dict(overall=net("all") > 0, clauses=min(net(f"clause.{c}") for c in (0, 1)) > 0,
                  omissions=min(net("omit."+w) for w in NOUNS) > 0)
    return dict(passed=all(checks.values()), checks=checks, all=stats["all"]["follow_events"],
                by_address=directions, shared=all(checks.values()) and len(directions) == 4
                and min(directions.values()) > 0)


def position_counts(grid):
    """No repeated comparison here. Count each pair once in its two physical slots."""
    from experiments.relay_distillation.stored_start_summary import counts

    by_slot = defaultdict(list)
    for (kind, s, r), data in grid.items():
        for row in data.values():
            h, k = row["source_slot"], row["visible_slot"]
            by_slot[kind, h, k, row["j"]].append(row)
            by_slot[kind, h, k, "all"].append(row)
    require(len(by_slot) == 2*16*5 and all(len(items) == (1152 if key[-1] == "all" else 288)
                                           for key, items in by_slot.items()), "Slot support differs")
    return [dict(kind=kind, source_slot=h, visible_slot=k, address=j, **counts(items))
            for (kind, h, k, j), items in by_slot.items()]


def tabulate(grid):
    data = []
    results = {}
    for kind in design.KINDS:
        primary = {}
        for effect in EFFECTS:
            stats = grouped(edges(grid, kind, effect), effect)
            for tag, cells in stats.items():
                for metric, item in cells.items():
                    data.append(dict(kind=kind, contrast=effect, group=tag, metric=metric, **item))
            if effect != "matching":
                primary[effect] = position_check(stats)
            else:
                primary[effect] = stats["all"]
        visible, stored = (primary[k]["all"] for k in ("visible", "stored"))
        require(visible["n"] == stored["n"], "Cannot compare unmatched denominators")
        primary["visible_larger"] = visible["net"] > stored["net"]
        primary["visible_larger_magnitude"] = abs(visible["net"]) > abs(stored["net"])
        results[kind] = primary
    return data, results


def main():
    from experiments.relay_distillation.stored_start_summary import from_disk

    grid = from_disk()
    rows, findings = tabulate(grid)
    export("positions.csv", position_counts(grid))
    export("effects.csv", rows)
    save_once(plan.HERE/"effects.json", findings)
    for kind, by_effect in findings.items():
        for effect in EFFECTS[:3]:
            step = by_effect[effect]
            print(kind, effect, step["all"], step["passed"], step["shared"])


if __name__ == "__main__":
    main()
