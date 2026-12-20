"""Select a whole fit from anonymized, order-normalized action choices."""

from collections import Counter
from hashlib import sha256
import math

from experiments.relay_distillation.allocation_panel import POOLS, SEEDS, fit_id, require
from experiments.relay_distillation.edit_learning_score import digest


def actions(questions):
    """The eight decisions of one donor in physical action space. A tie is -1."""
    choices = {}
    for q in questions:
        row, order, a, b = (q[k] for k in ("row", "order", "a", "b"))
        require((row, order) not in choices and math.isfinite(a) and math.isfinite(b),
                "Repeated cell or non-finite logit")
        choices[row, order] = -1 if a == b else int(b > a) ^ order
    keys = [(r, o) for r in range(4) for o in (0, 1)]
    require(set(choices) == set(keys), "Incomplete two-order donor")
    return tuple(choices[k] for k in keys)


def violation(j, pair):
    """Only one row should differ. No direction of that difference is specified."""
    require(j in range(4) and len(pair) == 2 and
            all(len(x) == 8 and set(x) <= {-1, 0, 1} for x in pair), "Invalid inspection input")
    for r in range(4):
        (a, b), (c, d) = (seq[2*r:2*r+2] for seq in pair)
        if min(a, b, c, d) < 0 or a != b or c != d or (a != c) != (r == j):
            return True
    return False


def checkpoint(fit, step):
    return f"{fit}_s{step}"


def project(records, expected, step):
    """Join the two donors, discard their identities, and strip all answer keys."""
    fits = [fit_id(p, s) for p in POOLS for s in SEEDS]
    labels = {"copy", *(checkpoint(fit, step) for fit in fits)}
    pairs = {}
    for row in records:
        prefix, donor = row["id"].rsplit("-d", 1)
        key = (prefix, row["recipient_op"], row["source_op"])
        group = pairs.setdefault(key, {})
        require(key in expected and donor in ("0", "1") and donor not in group and
                row["menu_order"] == 0 and row["bank"] == expected[key] and
                set(row["cells"]) == labels, "Unexpected inspection record")
        group[donor] = {fit: actions(row["cells"][checkpoint(fit, step)]["judgments"]) for fit in fits}
    require(pairs.keys() == expected.keys() and all(set(group) == {"0", "1"} for group in pairs.values()),
            "Missing inspection directions or donors")
    # Order the two answer patterns independently of donor index for each candidate.
    for key in sorted(pairs):
        yield (int(key[2][-1]), {fit: sorted(d[fit] for d in pairs[key].values()) for fit in fits})


def tie_order(seed):
    return sorted(POOLS, key=lambda p: sha256(f"allocation-v1/{seed}/{p}".encode("ascii")).digest())


def choose(counts, n):
    require(n > 0 and set(counts) == {fit_id(p, s) for p in POOLS for s in SEEDS} and
            all(type(k) is int and 0 <= k <= n for k in counts.values()), "Missing candidate or inspection")
    choices = {}
    for seed in SEEDS:
        scores = {pool: counts[fit_id(pool, seed)] for pool in POOLS}
        order = sorted(tie_order(seed), key=scores.get)
        best = [p for p in order if scores[p] == scores[order[0]]]
        choices[str(seed)] = dict(alerts=scores, ranking=order, tied=best, winner=order[0],
                                  fit=fit_id(order[0], seed))
    return choices


def select(anonymous):
    counts = Counter()
    require(len(anonymous) > 0, "No inspection support")
    expected = {fit_id(p, s) for p in POOLS for s in SEEDS}
    for j, donors in anonymous:
        require(donors.keys() == expected, "Partial inspection")
        for model, pair in donors.items():
            counts[model] += int(violation(j, pair))
    return dict(directions=len(anonymous), anonymous_sha256=digest(anonymous),
                choices=choose(counts, len(anonymous)))
