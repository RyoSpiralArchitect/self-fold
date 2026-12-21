"""Post-scoring check. Do the two final updates help both directions on the same table?"""

from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
import json

from .depth import HERE, changes, directions, read_csv, require
from .tables import export

ROWS = tuple(f"set{i}" for i in range(4))


def index(rows):
    """Match the two operations within a table and clause, preserving the destination."""
    out = {}
    for r in rows:
        if r["fit"] != "copy":
            continue
        i, j = r["origin"], r["destination"]
        key = (r["table"], r["clause"], i, j)
        require(key not in out and i in ROWS and j in ROWS and i != j, "Duplicate or invalid move")
        out[key] = r["direction"]
    require(len(set(out.values())) == len(out), "Repeated direction id")
    for t, c, i, j in out:
        require((t, c, j, i) in out, "Missing reciprocal move")
    return out


def reciprocal(grid, moves, fits, a, b):
    """The first bit is success moving to a, the second is success moving to b."""
    pairs = [(key, moves[t, c, a, b]) for (t, c, i, j), key in moves.items() if (i, j) == (b, a)]
    counts = Counter()
    for fit in fits:
        for x, y in pairs:
            s4, s6 = (tuple(int(grid[d][f"{fit}_s{k}"][0]) for d in (x, y)) for k in (4, 6))
            counts.update(to_a4=s4[0], to_b4=s4[1], to_a6=s6[0], to_b6=s6[1],
                          both4=all(s4), both6=all(s6), both_fixed=not all(s4) and all(s6),
                          both_broken=all(s4) and not all(s6),
                          a_to_b=s4 == (1, 0) and s6 == (0, 1),
                          b_to_a=s4 == (0, 1) and s6 == (1, 0))
    require(counts["both4"] + counts["both_fixed"] - counts["both_broken"] == counts["both6"],
            "Reciprocal accounting")
    return dict(a=a, b=b, pairs=len(pairs), observations=len(fits)*len(pairs), **counts)


def calculate():
    records = read_csv(HERE / "directions.csv")
    moves = index(records)
    grid = directions(records, 188)
    require(set(grid) == set(moves.values()), "Missing copy metadata")
    choices = json.loads((HERE / "look1/decision.json").read_bytes())["choices"]
    fits = {f"{r['pool']}_{r['seed']}_uniform" for r in read_csv(HERE / "candidate_outcomes.csv")}
    selected = {c["fit"] for c in choices.values()}
    require(len(fits) == 24 and len(selected) == 8 and selected <= fits, "Incomplete fits")
    by_dest = {(r["group"], r["rule"]): r for r in read_csv(HERE / "subgroups.csv")
               if r["cut"] == "destination"}
    totals = json.loads((HERE / "depth.json").read_bytes())["changes"]
    results, matched = [], []
    for group, models in (("all", fits), ("selected", selected)):
        prefix = "blind" if group == "all" else "selected"
        rows = []
        pairs = [dict(group=group, **reciprocal(grid, moves, models, a, b)) for a, b in combinations(ROWS, 2)]
        require(2 * sum(p["pairs"] for p in pairs) == len(grid), "Pair count")
        for j in ROWS:
            subset = {key: grid[key] for (*_, dst), key in moves.items() if dst == j}
            stats = changes(subset, models)
            diffs = [sum(int(g[m + "_s6"][0]) - int(g[m + "_s4"][0]) for g in subset.values())
                     for m in models]
            require(sum(diffs) == stats["fixed"] - stats["regressed"], "Move count")
            for step in ("4", "6"):
                check = by_dest[j, prefix + step]
                all_hits = sum(p["to_" + side + step] for p in pairs for side in ("a", "b") if p[side] == j)
                require(len(subset) == int(check["directions"]), "Destination support")
                require(stats["complete" + step] == Q(check["full"])*len(models) == all_hits, "Full count")
                require(stats["lost" + step] == Q(check["losses"])*len(models), "Loss count")
            rows.append(dict(group=group, destination=j, directions=len(subset), improved=sum(d > 0 for d in diffs),
                             tied=diffs.count(0), declined=sum(d < 0 for d in diffs), **stats))
        for key, n in totals[group].items():
            if key != "candidates":
                require(sum(row[key] for row in rows) == n, f"Destination totals differ on {key}")
        results.extend(rows)
        matched.extend(pairs)
    return results, matched


if __name__ == "__main__":
    by_destination, by_pair = calculate()
    export("destination_depth", by_destination)
    export("reciprocal_depth", by_pair)
