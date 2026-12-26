"""Identify exact destination patterns and matched one-factor changes.

One key is (table, original clause order, i, j). A full route uses relative
flips. For interventions on an order, construct both sides from absolute
orders. For a change of editor alone, reverse the second donor axis too.
"""

from collections import Counter
from itertools import product

from experiments.relay_distillation import role_sources_cross as cross, role_sources_panel as p
from experiments.relay_distillation import role_sources_units as u
from experiments.relay_distillation.active_edit_panel import require

AXES = ("editor", "supplier", "visible", "editor_order", "supplier_order", "visible_order")
OWNER = (0, 0, 1, 1)
INVERSE = (1, 1, 0, 0)


def code(s, a, v, b):
    """Supplier donor, supplier clause, visible donor, visible clause, relative to editor."""
    return f"{s}{a}{v}{b}"


def absolute(c, s, sc, v, vc):
    return code(s, sc ^ c, v, vc ^ c)


def answers(row, g, c, d, route):
    moves = row["moves"]
    if route.startswith("neutral_"):
        if route == "neutral_rows":
            prefix = "rows"
        else:
            flip, order = map(int, route[-2:])
            prefix = cross.ROLE[c ^ order, d ^ flip]
        return moves["rows-rows"]["arms"][g]["answers"][prefix]
    own = cross.ROLE[c, d]
    if route.isnumeric():
        s, a, v, b = map(int, route)
        supplier = cross.ROLE[c ^ a, d ^ s]
        prefix = cross.ROLE[c ^ b, d ^ v]
    else:
        prefix, flip = route.split("/")
        supplier = cross.ROLE[c, d ^ int(flip)]
    return moves[own+"-"+supplier]["arms"][g]["answers"][prefix]


FULL = tuple(code(*bits) for bits in p.PAIRINGS)
PROBES = tuple(f"{name}/{s}" for name, s in product(p.PROBES, p.ORDERS))
NEUTRAL = ("neutral_rows", "neutral_00", "neutral_01", "neutral_10", "neutral_11")


def score_moves(panels):
    """Reduce native triples to paired physical choices before fitting any description."""
    results = {g: {} for g in p.GAINS}
    for row, grid in cross.verified(panels):
        i, j = row["i"], row["j"]
        for c, g in product(p.ORDERS, p.GAINS):
            rows = grid[c, 0]["rows"]
            key = row["table"], c, i, j
            for label in (*FULL, *PROBES, *NEUTRAL):
                votes = [answers(row, g, c, d, label) for d in p.ORDERS]
                results[g].setdefault(label, {})[key] = u.score(votes, rows, j, i)
                if label.startswith("opposite_rows/"):
                    results[g].setdefault(label + ".visible", {})[key] = u.score(
                        votes, [1-a for a in rows], j, i)
    require(all(len(s) == 2304 for by_gain in results.values() for s in by_gain.values()),
            "Missing directed moves")
    return results


def paired(bit):
    return INVERSE if bit else OWNER


def predictions(c, s, sc, v, vc, initial, *, all_orders):
    rules = dict(editor=OWNER, supplier=paired(s), visible=paired(v), visible_alt=paired(v ^ 1),
                 editor_alt=INVERSE, supplier_alt=paired(s ^ 1),
                 unchanged=(initial,)*4, opposite_initial=(initial ^ 1,)*4)
    if all_orders:
        for name, bit in (("editor", c), ("supplier", s ^ sc), ("visible", v ^ vc)):
            rules[name + "_first"] = paired(bit)
            rules[name + "_last"] = paired(bit ^ 1)
    return rules


def classify(cells, all_orders=False):
    """Require the entire physical choice vector, along with a separate retention flag."""
    possible = None
    protected = True
    tie = False
    count = 0
    for (c, s, sc, v, vc), decision in cells:
        rules = predictions(c, s, sc, v, vc, decision.original, all_orders=all_orders)
        hits = {name for name, pattern in rules.items() if decision.destination == pattern}
        possible = hits if possible is None else possible & hits
        protected &= decision.protected
        tie |= None in decision.destination
        count += 1
    require(count == (32 if all_orders else 4) and len(possible) <= 1, "Incomplete or ambiguous crossing")
    return ("ties" if tie else next(iter(possible), "mixed")), protected


def cells(result, key, sc, vc):
    c = key[1]
    for s, v in product(p.ORDERS, repeat=2):
        yield (c, s, sc, v, vc), result[absolute(c, s, sc, v, vc)][key]


def both_orders(keys):
    return {(t, i, j) for t, c, i, j in keys if c == 0 and (t, 1, i, j) in keys}


def count_labels(iterable):
    counts, preserved = Counter(), Counter()
    for name, ok in iterable:
        counts[name] += 1
        if ok:
            preserved[name] += 1
    return dict(n=sum(counts.values()), patterns=dict(counts), protected=dict(preserved))


def patterns(result, keys):
    def every(t, i, j):
        for c, sc, vc in product(p.ORDERS, repeat=3):
            yield from cells(result, (t, c, i, j), sc, vc)

    labels = {"aligned": count_labels(classify(cells(result, k, k[1], k[1])) for k in keys)}
    for c, sc, vc in product(p.ORDERS, repeat=3):
        labels[f"{c}{sc}{vc}"] = count_labels(classify(cells(result, k, sc, vc)) for k in keys if k[1] == c)
    labels["all_orders"] = count_labels(classify(every(*triple), True) for triple in both_orders(keys))
    return labels


def contrasts(keys, axis):
    """Yield left, right, whether to reverse owners on the right, and reference direction.

    An order contrast starts with the default first in the relevant text.
    For the first-name rule its predicted change begins with that text's
    default and ends with its alternative. The last-name rule reverses this.
    """
    for k in keys:
        t, c, i, j = k
        for s, sc, v, vc in product(p.ORDERS, repeat=4):
            left = (absolute(c, s, sc, v, vc), k)
            if axis == "editor" and s == 0:
                yield left, (absolute(c, 1, sc, 1-v, vc), k), True, 0
            elif axis == "supplier" and s == 0:
                yield left, (absolute(c, 1, sc, v, vc), k), False, 0
            elif axis == "visible" and v == 0:
                yield left, (absolute(c, s, sc, 1, vc), k), False, 0
            elif axis == "editor_order" and c == 0 and (t, 1, i, j) in keys:
                yield left, (absolute(1, s, sc, v, vc), (t, 1, i, j)), False, 0
            elif axis == "supplier_order" and sc == 0:
                yield left, (absolute(c, s, 1, v, vc), k), False, s
            elif axis == "visible_order" and vc == 0:
                yield left, (absolute(c, s, sc, v, 1), k), False, v


def changed(left, right, swap, reference):
    a, b = left.destination, right.destination
    if swap:
        b = b[2:] + b[:2]
    if None in a or None in b:
        return "tie"
    if any(x[0] != x[1] or x[2] != x[3] for x in (a, b)):
        return "answer_order"
    if a == b:
        return "same"
    if any(x == y for x, y in zip(a, b, strict=True)):
        return "one_switched"
    if a == paired(reference):
        return "follows"
    if a == paired(1-reference):
        return "inverse"
    return "both_same_action_switched"


def switches(result, keys):
    def checks(axis):
        for (x, k), (y, m), swap, reference in contrasts(keys, axis):
            lft, rgt = result[x][k], result[y][m]
            yield changed(lft, rgt, swap, reference), lft.protected and rgt.protected
    return {axis: count_labels(checks(axis)) for axis in AXES}
