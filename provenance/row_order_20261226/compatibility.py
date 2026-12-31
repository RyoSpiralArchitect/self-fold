"""Oracle bounds for holding each visible report fixed across its two hidden origins."""
from collections import Counter, defaultdict
from itertools import product

from experiments.relay_distillation import row_order_panel as q
from experiments.relay_distillation.active_edit_panel import require
from experiments.relay_distillation.role_sources_routes import complementary

FIELDS = ("complete", "target", "protected")


def classify(grid):
    """The columns are the two visible assignments. Each entry holds viable orders."""
    categories = Counter(n=1)
    if not all(cell for column in grid["complete"] for cell in column):
        return categories

    def common(metric):
        return tuple(set.intersection(*column) for column in grid[metric])

    categories["individually"] = 1
    columns = common("complete")
    if all(columns):
        categories["identical"] = 1
        both = set.intersection(*columns)
        categories["uniform"] = int(bool(both))
        categories["original"] = int(0 in both)
    else:
        missing = [field for field in ("target", "protected") if not all(common(field))]
        categories["blocked_" + ("_and_".join(missing) or "joint")] = 1
    return categories


def combine(grids):
    """Intersections within each cell require the same order in both clauses."""
    return {f: [[set.intersection(*(g[f][v][h] for g in grids)) for h in range(2)]
                for v in range(2)] for f in FIELDS}


def best(grids, orders):
    candidates = product(orders, repeat=2)
    return max(sum(all(k in cell for column, k in zip(g["complete"], ks, strict=True)
                       for cell in column) for g in grids) for ks in candidates)


def summary(cases, values, controls, orders):
    by_table = defaultdict(dict)
    for (t, c, j), case in cases.items():
        a = case["mask"]
        if a >= 8:
            continue
        origins = ((t, c, j), (complementary(case), c, j))
        eligible = all(controls[key] for key in origins)
        grid = {f: [[{k for k in orders if eligible and getattr(values[key][b, k], f)}
                     for key in origins] for b in (a, 15-a)] for f in FIELDS}
        by_table[t][c, j] = grid
    task, both, histogram = Counter(), Counter(), Counter()
    for grids in by_table.values():
        require(len(grids) == 8, "Missing clause or command")
        for grid in grids.values():
            task.update(classify(grid))
        for j in q.SHIFTS:
            both.update(classify(combine([grids[c, j] for c in (0, 1)])))
        histogram[best(grids.values(), orders)] += 1
    fixed = sum(k*n for k, n in histogram.items())
    require(task["original"] <= fixed <= task["identical"] <= task["individually"] <= task["n"],
            "Inconsistent upper bounds")
    return dict(pairs=task, both_clauses=both, with_one_rendering_per_table=fixed, per_table=histogram)
