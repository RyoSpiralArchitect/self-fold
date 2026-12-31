"""Bounds by crossing and consistency checks that see no gold name or source row."""
from collections import Counter
from itertools import product

from experiments.relay_distillation import stored_start_panel as plan, stored_start_summary as summary
from experiments.relay_distillation.active_edit_panel import require, save_once
from experiments.relay_distillation.stored_start_writing import export

K = range(4)
ALL = tuple(product(K, repeat=2))
SETS = dict(original=((0, 0),), reread=tuple((0, k) for k in K), match=tuple((k, k) for k in K), all=ALL)
LEVELS = ("no_destination", "protection", "controls", "writing", "passed")
TWO = range(2)


def consistent(answers, j):
    """Check only the required equalities and inversions, ignoring which action is right."""
    require(len(answers) == 64 and set(answers) <= set("01?") and j in K, "Bad answer block")
    normalized = [set() for _ in K]
    for i, choice in enumerate(answers):
        if choice != "?":
            origin, flip, owner, row = i//32, (i//16)%2, (i//8)%2, (i//2)%4
            normalize = owner if row == j else origin ^ flip
            normalized[row].add(int(choice) ^ normalize)
        else:
            normalized[(i//2)%4].add(None)
    ok = [None not in modes and len(modes) == 1 for modes in normalized]
    return ok[j], all(ok[h] for h in K if h != j)


def level(given, written):
    require(given["exact"] and (not written["exact"] or all(
        given[k] == written[k] for k in ("answers", "controls", "passed", "greedy"))),
        "An exact quartet must give identical routes")
    if not given["target"]:
        return 0
    if not given["kept"]:
        return 1
    if not given["controls"]:
        return 2
    require(given["passed"] and written["passed"] == written["exact"], "Inconsistent pass")
    return 3 + written["passed"]


def check_answers(grid):
    checks = []
    levels = {}
    for kind in ("given", "written"):
        for s, r in ALL:
            tally = Counter()
            for key, x in grid[kind, s, r].items():
                if kind == "written":
                    levels.setdefault(key, {})[s, r] = level(grid["given", s, r][key], x)
                dest, keep = consistent(x["answers"], x["j"])
                require(dest == x["coherent"] and (keep or not x["kept"]), "Check lost an exact answer")
                joint = dest and keep
                tally.update(dict(n=1, destination=dest, protected=keep, joint=joint,
                                  destination_false=dest and not x["target"],
                                  protected_false=keep and not x["kept"],
                                  joint_wrong=joint and not (x["target"] and x["kept"]),
                                  joint_bad_report=joint and not x["exact"],
                                  joint_bad_control=joint and not x["controls"],
                                  joint_failed=joint and not x["passed"], passed=x["passed"]))
            require(tally["joint"] == tally["joint_failed"]+tally["passed"], "Lost a successful pair")
            checks.append(dict(kind=kind, s=s, r=r, **tally))
    return checks, levels


def reach(left, right, cells):
    """One physical cell for both clauses. A different cell per clause is a looser bound."""
    same = max(min(left[cell], right[cell]) for cell in cells)
    free = min(max(left[cell] for cell in cells), max(right[cell] for cell in cells))
    return same, free


def breakdown(grid, levels):
    cohorts = plan.cohorts()
    items = grid["written", 0, 0]
    groups = {"all": list(items)}
    for label in ("focus", "own", "success"):
        groups[label] = [key for key, flags in cohorts.items() if flags[label]]
    groups.update({f"j.{j}": [k for k, x in items.items() if x["j"] == j] for j in K})
    require(len(levels) == 1152 and all(set(x) == set(ALL) for x in levels.values()), "Missing cells")
    result, trace = {}, []
    for key, row in items.items():
        scores = levels[key]
        line = dict(key=key, levels="".join(str(scores[h]) for h in ALL))
        for scope, cells in SETS.items():
            line[scope] = LEVELS[max(scores[h] for h in cells)]
        trace.append(line)
    joint = {}
    for key, row in items.items():
        unit = (row["noun"], row["names"], row["mask"], row["j"])
        joint.setdefault(unit, {})[row["clause"]] = levels[key]
    require(len(joint) == 576 and all(set(u) == set(TWO) for u in joint.values()), "Missing clause")

    def count(scores):
        tally = Counter(scores)
        return dict(n=sum(tally.values()), **{v: tally[k] for k, v in enumerate(LEVELS)})

    for scope, cells in SETS.items():
        separate = {label: count(max(levels[k][h] for h in cells) for k in keys)
                    for label, keys in groups.items()}
        both, free = zip(*(reach(u[0], u[1], cells) for u in joint.values()), strict=True)
        result[scope] = dict(**separate, both=count(both), different_allowed=count(free))
    return result, trace


def main():
    grid = summary.from_disk()
    checks, levels = check_answers(grid)
    result, trace = breakdown(grid, levels)
    export("consistency.csv", checks)
    export("reach.csv", trace)
    save_once(plan.HERE/"reach.json", result)
    for scope, rows in result.items():
        print(scope, rows["all"], rows["both"])


if __name__ == "__main__":
    main()
