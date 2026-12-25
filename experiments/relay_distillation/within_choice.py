"""Select a whole fit from anonymized, order-normalized choices within a matched draw."""

from collections import Counter
from hashlib import sha256
from experiments.relay_distillation.allocation_choice import actions, checkpoint, violation
from experiments.relay_distillation.within_panel import SIDES, SEEDS, fit_id, require
from experiments.relay_distillation.edit_learning_score import digest


def project(records, expected, step):
    """Join the two donors, discard their identities, and strip all answer keys."""
    require(step in (1, 2), "Inspect only step one or step two")
    fits = [fit_id(p, s) for p in SIDES for s in SEEDS]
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
    return sorted(SIDES, key=lambda p: sha256(f"allocation-v1/{seed}/{p}".encode("ascii")).digest())


def choose(counts, n):
    require(n > 0 and set(counts) == {fit_id(p, s) for p in SIDES for s in SEEDS} and
            all(type(k) is int and 0 <= k <= n for k in counts.values()), "Missing candidate or inspection")
    choices = {}
    for seed in SEEDS:
        scores = {side: counts[fit_id(side, seed)] for side in SIDES}
        order = sorted(tie_order(seed), key=scores.get)
        best = [p for p in order if scores[p] == scores[order[0]]]
        choices[str(seed)] = dict(alerts=scores, ranking=order, tied=best, winner=order[0],
                                  fit=fit_id(order[0], seed))
    return choices


def select(anonymous):
    counts = Counter()
    require(len(anonymous) > 0, "No inspection support")
    expected = {fit_id(p, s) for p in SIDES for s in SEEDS}
    for j, donors in anonymous:
        require(donors.keys() == expected, "Partial inspection")
        for model, pair in donors.items():
            counts[model] += int(violation(j, pair))
    return dict(directions=len(anonymous), anonymous_sha256=digest(anonymous),
                choices=choose(counts, len(anonymous)))
