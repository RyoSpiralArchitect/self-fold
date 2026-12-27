"""Descriptive comparisons on saved choices. Never change selection or primary scores."""
from collections import Counter, defaultdict
from itertools import product

from experiments.relay_distillation import stored_start_panel as plan, stored_start_summary as summary
from experiments.relay_distillation.active_edit_panel import require, save_once
from experiments.relay_distillation.stored_start_writing import export
from . import reach, reuse

K = range(4)
SIZES = dict(noun=8, names=6, mask=3)
METRICS = ("passed", "target", "kept")
MATCH = ("s", "j", "clause", *SIZES)


def permuted(items, varied):
    """Sum within-block cross products. Marginal display frequencies stay fixed."""
    groups = defaultdict(list)
    size = SIZES[varied]
    for x, menu in items:
        key = tuple(x[k] for k in MATCH if k != varied)
        groups[key].append((x, menu))
    numerators = Counter()
    for block in groups.values():
        require(len(block) == size == len({x[varied] for x, _ in block}), "Bad exchange block")
        counts = Counter(x["r"] for x, _ in block)
        for _, menu in block:
            for r, freq in counts.items():
                for metric in METRICS:
                    numerators[metric] += freq*menu[r][metric]
    return dict(blocks=len(groups), denominator=size, numerators=dict(numerators))


def inspection(grid):
    items = []
    for s in K:
        for p in reuse.pick_orders(grid, s):
            menu = tuple(grid["written", s, r][p["key"]] for r in K)
            items.append((menu[p["r"]], menu))
    require(len(items) == 4608, "Short selector replay")
    cohorts = plan.cohorts()
    subsets = defaultdict(list)
    for x, menu in items:
        tags = ["all", "clause."+str(x["clause"]), "noun."+x["noun"], "s."+str(x["s"])]
        if x["s"] == 0:
            tags.extend("original."+k for k, v in cohorts[x["key"]].items() if v)
        for tag in tags:
            subsets[tag].append((menu[0], x))
    fixed = {tag: summary.compare(rows, METRICS) for tag, rows in subsets.items()}
    baselines = {}
    for c in (0, 1, "all"):
        data = [(x, menu) for x, menu in items if c in ("all", x["clause"])]
        baselines[str(c)] = {k: permuted(data, k) for k in SIZES}
    return dict(from_fixed=fixed, shuffled=baselines)


def wrong_rows(x):
    errors = Counter()
    for i, decision in enumerate(x["answers"]):
        j = i//2 % 4
        gold = i//8 % 2 if j == x["j"] else ((x["mask"] >> j) & 1) ^ (i//32) ^ (i//16 % 2)
        if decision != str(gold):
            errors[j] += 1
    require(errors[x["j"]] == 16-x["target_hits"] and
            sum(errors.values())-errors[x["j"]] == 48-x["kept_hits"], "Different row scoring")
    return " ".join(f"{j}x{errors[j]}" for j in sorted(errors))


def failures(grid):
    rows = []
    for data in grid.values():
        for x in data.values():
            dest, kept = reach.consistent(x["answers"], x["j"])
            if dest and (not x["target"] or (kept and not x["passed"])):
                selected = {k: x[k] for k in ("key", "names", "s", "r", "kind", "exact", "controls",
                                                "target_hits", "kept_hits", "motion")}
                rows.append(dict(**selected, joint=int(kept), errors=wrong_rows(x)))
    return rows


def layout(grid):
    cohorts = plan.cohorts()
    groups = defaultdict(Counter)
    for key, x in grid["written", 0, 3].items():
        if x["j"] != 2:
            continue
        alternating = x["mask"] == 6
        words = x["names"] in ("large small", "big little")
        given = [grid["given", s, r][key] for s, r in product(K, repeat=2)]
        written = [grid["written", s, r][key] for s, r in product(K, repeat=2)]
        for label in ("all", "focus", "own"):
            if label == "all" or cohorts[key][label]:
                groups[label, words, alternating].update(dict(
                    n=1, preceding=x["passed"], any_target=any(t["target"] for t in given),
                    any_given=any(t["passed"] for t in given), any_written=any(t["passed"] for t in written)))
    return [dict(group=g, two_names=int(w), alternating=int(a), **dict(v))
            for (g, w, a), v in sorted(groups.items())]


def both_names(answers, j):
    """The three unchanged addresses must still include both actions."""
    require(len(answers) == 64 and j in K, "Invalid answer block")
    return all({answers[offset+2*k+order] for k in K if k != j} == {"0", "1"}
               for offset, order in product(range(0, 64, 8), range(2)))


def balance_check(grid):
    totals = defaultdict(Counter)
    for (kind, _, _), data in grid.items():
        for x in data.values():
            dest, kept = reach.consistent(x["answers"], x["j"])
            check = kept and both_names(x["answers"], x["j"])
            require(not x["kept"] or check, "Lost a valid protected set")
            totals[kind].update(dict(n=1, kept=x["kept"], protected_check=kept,
                                     protected_with_balance=check, protected_false=check and not x["kept"],
                                     joint=dest and kept, joint_with_balance=dest and check,
                                     joint_false=dest and check and not x["passed"], passed=x["passed"]))
    return {k: dict(v) for k, v in totals.items()}


def main():
    grid = summary.from_disk()
    info = inspection(grid)
    adverse = failures(grid)
    save_once(plan.HERE/"balance_check.json", balance_check(grid))
    save_once(plan.HERE/"reassigned.json", info)
    export("consistency_failures.csv", adverse)
    export("layout.csv", layout(grid))
    print("Fixed order against selector", info["from_fixed"]["all"])
    print("False admissions", len(adverse))


if __name__ == "__main__":
    main()
