"""Study 35. Can an aligned donor contrast anticipate survival of a new table?"""
from collections import Counter
from itertools import product

from experiments.relay_distillation import role_sources_panel as p
from experiments.relay_distillation.active_edit_panel import require

PAIRINGS = (3, 5, 6)
FEATURES = ("gap", "floor", "average", "overwrite", "keep", "preserve", "low_bias", "low_order")


def summarize(votes, j):
    """Four observations of the donor contrast, two origins by two answer orders.

    votes[mask, donor] gives the eight triples for the aligned prefix of THAT origin.
    Only the scorer knows the expected action. The term 'gap' requires the
    direction of the opposed pair, so this is a supervised diagnostic.
    """
    masks = sorted({m for m, _ in votes})
    require(len(masks) == 2 and sum(masks) == 15 and set(votes) == set(product(masks, p.ORDERS)),
            "Need both assignments and both owners")
    target, changed, unchanged, rest = [], [], [], []
    gaps, shifts, offsets = [], [], []
    for m in masks:
        margins = []
        for d in p.ORDERS:
            own = []
            require(len(votes[m, d]) == 8, "Missing menu order")
            for z, (a, b, _) in enumerate(votes[m, d]):
                row, order = divmod(z, 2)
                stored = (m >> row) & 1
                correct = d if row == j else stored
                margin = (a-b) if order == correct else (b-a)
                if row == j:
                    target.append(margin)
                    own.append(margin)
                    (changed if d != stored else unchanged).append(margin)
                else:
                    rest.append(margin)
            offsets.append(abs(own[0]-own[1]))
            margins.append(own)
        for a, b in zip(*margins, strict=True):
            gaps.append((a+b)/2)
            shifts.append(abs(a-b)/2)
    return dict(gap=min(gaps), floor=min(target), average=sum(target)/8, overwrite=min(changed),
                keep=min(unchanged), preserve=min(rest), low_bias=-max(shifts), low_order=-max(offsets))


def rank(rows, feature, strata=(), label="strong"):
    """Pairwise concordance with half credit for ties. No pooling across unmatched strata."""
    from collections import defaultdict
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in strata)].append(row)
    counts = Counter()
    for group in groups.values():
        hits = [x[feature] for x in group if x[label]]
        misses = [x[feature] for x in group if not x[label]]
        counts["with_contrast"] += bool(hits and misses)
        for a, b in product(hits, misses):
            counts["higher" if a > b else "tied" if a == b else "lower"] += 1
    n = counts["higher"]+counts["tied"]+counts["lower"]
    return dict(with_contrast=counts["with_contrast"], n=n, higher=counts["higher"],
                tied=counts["tied"], lower=counts["lower"],
                concordance=(counts["higher"]+.5*counts["tied"])/n if n else None)


def cross_counts(entries):
    data = list(entries)
    return dict(n=len(data), aligned=sum(row["aligned"] for row in data),
                common=sum(row["common"] for row in data),
                both=sum(row["common"] and row["aligned"] for row in data),
                strong=sum(row["strong"] for row in data),
                written=sum(row["written"] for row in data),
                top=sum(row["top"] for row in data))


def groups(rows, fields):
    return {f: {str(value): cross_counts(x for x in rows if x[f] == value)
                for value in sorted({x[f] for x in rows})} for f in fields}


def comparisons(rows, prefix=""):
    good = [x for x in rows if x["aligned"]]
    return {label: {f: rank(good, prefix+f, strata) for f in FEATURES}
            for label, strata in (("pooled", ()), ("within_pair", ("adjectives",)),
                                  ("within_noun_pair", ("noun", "adjectives")),
                                  ("within_task", ("noun", "adjectives", "j", "clause")))}
