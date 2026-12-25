"""Directional changes on identical moves at registered checkpoints.

The unit is a table, clause order and ordered pair of edits. One fit can
lose several non-destination answers on a move, which still counts once.
An unordered pair keeps both moves together at both checkpoints.
"""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations
from typing import NamedTuple

from provenance.six_updates_20261222.depth import read_csv
from provenance.six_updates_20261222.destination_depth import index
from .tables import HERE, POOLS, SEEDS, export, fit_id, read, require

DESTINATIONS = tuple(f"set{i}" for i in range(4))
FITS = tuple(fit_id(p, s) for s in SEEDS for p in POOLS)
STEPS = (4, 6, 8)
LABELS = {"copy", *(f"{m}_s{k}" for m in FITS for k in STEPS)}


class Outcome(NamedTuple):
    full: bool
    target: bool
    kept: bool
    old: bool
    other: bool
    new_loss: bool


def grid(rows, n):
    ids = index(rows)
    require(len(ids) == n, "Direction count")
    result = defaultdict(dict)
    for r in rows:
        meta = r["table"], r["clause"], r["origin"], r["destination"]
        key = ids[meta]
        fit = r["fit"]
        require(key == r["direction"] and fit in LABELS and fit not in result[key], "Duplicate or mismatched move")
        i, j = (int(s[-1]) for s in meta[2:])
        hits = [int(r[f"row{k}"]) for k in range(4)]
        require(all(0 <= v <= 4 for v in hits), "Expected four questions per row")
        old, target = hits[i] == 4, hits[j] == 4
        other = all(z == 4 for k, z in enumerate(hits) if k not in (i, j))
        kept = old and other
        full = target and kept
        require(tuple(int(r[c]) for c in ("full", "target", "kept")) == (full, target, kept), key)
        result[key][fit] = Outcome(full, target, kept, old, other, bool(int(r["new_loss"])))
    for key, row in result.items():
        require(set(row) == LABELS, "Incomplete fit coverage")
        require(all(v.new_loss == (row["copy"].kept and not v.kept) for v in row.values()), "Loss baseline")
    return ids, result


def compare_moves(subset, fit, a, b):
    c = Counter()
    for row in subset:
        x, y = row[f"{fit}_s{a}"], row[f"{fit}_s{b}"]
        c.update(start=x.full, end=y.full, fixed=not x.full and y.full, regressed=x.full and not y.full,
                 target_start=x.target, target_end=y.target, target_fixed=not x.target and y.target,
                 target_lost=x.target and not y.target,
                 lost_start=x.new_loss, lost_end=y.new_loss, newly_lost=y.new_loss and not x.new_loss,
                 recovered=x.new_loss and not y.new_loss, persistent=x.new_loss and y.new_loss,
                 old_row_failed=y.new_loss and not y.old, other_row_failed=y.new_loss and not y.other,
                 failed_despite_target=y.new_loss and y.target,
                 already_incomplete_at_copy=y.new_loss and not row["copy"].full)
    require(c["end"] - c["start"] == c["fixed"] - c["regressed"] and
            c["target_end"] - c["target_start"] == c["target_fixed"] - c["target_lost"] and
            c["lost_end"] == c["newly_lost"] + c["persistent"] and
            c["lost_start"] == c["recovered"] + c["persistent"], "Change accounting")
    return c


def pair_transition(grid, pairs, fit, a, b):
    c = Counter()
    for x, y in pairs:
        left, right = (tuple(grid[key][f"{fit}_s{k}"].full for key in (x, y)) for k in (a, b))
        c.update(to_x_before=left[0], to_y_before=left[1], to_x_after=right[0], to_y_after=right[1],
                 both_before=all(left), both_after=all(right),
                 gained_both=not all(left) and all(right), lost_both=all(left) and not all(right),
                 x_only_to_y_only=left == (1, 0) and right == (0, 1),
                 y_only_to_x_only=left == (0, 1) and right == (1, 0))
    require(c["both_before"] + c["gained_both"] - c["lost_both"] == c["both_after"], "Reciprocal change")
    return c


def weights(decision):
    tickets = decision["tickets"]
    fixed = {r["fit"] for r in decision["choices"].values()}
    w = {fit_id(p, s): Q(tickets[str(s)][p], 6) for p in POOLS for s in SEEDS}
    require(len(fixed) == 8 and sum(w.values()) == 8 and all(w[m] > 0 for m in fixed), "Selection support")
    return {"all": dict.fromkeys(FITS, 1), "minima": w, "fixed": {k: int(k in fixed) for k in FITS}}


def aggregate(data, w):
    require(set(data) == set(w) and len({tuple(c) for c in data.values()}) == 1, "Missing candidate")
    return {k: sum(w[m] * data[m][k] for m in w) for k in next(iter(data.values()))}


def panels(ids, cells, decision, official):
    destinations, matched, changes = [], [], []
    directions = {j: [cells[key] for (*_, dst), key in ids.items() if dst == j] for j in DESTINATIONS}
    labels = {"all": "blind", "minima": "tie", "fixed": "selected"}
    for a, b in zip(STEPS, STEPS[1:]):
        moves = {j: {m: compare_moves(rows, m, a, b) for m in FITS}
                 for j, rows in directions.items() if rows}
        pairs = {}
        for x, y in combinations(DESTINATIONS, 2):
            keys = [(key, ids[t, c, x, y]) for (t, c, i, j), key in ids.items() if (i, j) == (y, x)]
            if keys:
                pairs[x, y] = (len(keys), {m: pair_transition(cells, keys, m, a, b) for m in FITS})
        require(sum(size for size, _ in pairs.values()) * 2 == len(ids), "Missing reciprocal move")
        for j, values in moves.items():
            for m, r in values.items():
                changes.append(dict(fit=m, destination=j, before=a, after=b, directions=len(directions[j]), **r))
        for group, w in weights(decision).items():
            meta = dict(group=group, before=a, after=b, fits=sum(w.values()))
            two_way = []
            for (x, y), (n, data) in pairs.items():
                two_way.append(dict(**meta, x=x, y=y, reciprocal_pairs=n, observations=n*sum(w.values()),
                                    **aggregate(data, w)))
            matched.extend(two_way)
            totals = defaultdict(int)
            for dst, data in moves.items():
                summary = aggregate(data, w)
                signed = Counter()
                for m, v in data.items():
                    key = "increase" if v["end"] > v["start"] else "decrease" if v["end"] < v["start"] else "flat"
                    signed[key] += w[m]
                require(sum(signed.values()) == sum(w.values()), "Uncounted fit")
                for suffix, k in (("before", "start"), ("after", "end")):
                    require(sum(r[f"to_{axis}_{suffix}"] for r in two_way for axis in ("x", "y")
                                if r[axis] == dst) == summary[k], "Pair and destination sums")
                destinations.append(dict(**meta, destination=dst, directions=len(directions[dst]),
                                         observations=len(directions[dst])*sum(w.values()),
                                         increase=signed["increase"], flat=signed["flat"],
                                         decrease=signed["decrease"], **summary))
                for k, val in summary.items():
                    totals[k] += val
            for key, step in (("start", a), ("end", b)):
                label = labels[group] + str(step)
                if label in official:
                    for recorded, check in (("full", key), ("losses", "lost_" + key), ("target", "target_" + key)):
                        require(totals[check] == Q(official[label][recorded])*sum(w.values()), label)
    return destinations, matched, changes


if __name__ == "__main__":
    result = read(HERE / "result.json")
    ids, cells = grid(read_csv(HERE / "directions.csv"), result["coverage"]["test"]["directions"])
    decision = read(HERE / "look1/decision.json")
    by_dest, by_pair, by_fit = panels(ids, cells, decision, result["means"])
    export("destination_depth", by_dest)
    export("reciprocal_depth", by_pair)
    export("fit_depth", by_fit)
    for r in by_dest:
        if r["group"] == "all":
            print(r["before"], r["after"], r["destination"], r["increase"], r["flat"], r["decrease"],
                  r["start"], r["end"])
