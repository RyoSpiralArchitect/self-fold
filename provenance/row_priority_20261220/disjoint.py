"""Count alerts on one half and score the resulting choice of whole fits on the other."""

from collections import Counter, defaultdict
from fractions import Fraction
from statistics import mean

from experiments.relay_distillation.active_edit_panel import save_once
from provenance.active_edit_20261217.audit import check, records
from provenance.donor_selection_20261217.summaries import export
from provenance.reverse_selection_20261219.onset import inspect_pair
from provenance.row_priority_20261220 import summaries
from provenance.row_priority_20261220.audit import HALVES, HERE, METHODS, POOLS, SEEDS

FIELDS = ("losses", "full", "table", "target")
RULES = ("minimum", "equiprobable", "fixed_uniform")


def inspect_half(half):
    """Discard all target choices and annotations. Never query policy or correctness."""
    pairs = defaultdict(list)
    for row in records(HERE / "evaluate"):
        if not row["bank"].startswith(half):
            continue
        donor_group = row["id"].rsplit("-d", 1)[0]
        j = int(row["source_op"][-1])
        fields = ("row", "order", "a", "b")
        clean = {m: {"judgments": [{k: q[k] for k in fields}
                                    for q in v["judgments"] if q["row"] != j]}
                 for m, v in row["cells"].items()}
        pairs[donor_group, row["recipient_op"], j].append(clean)
    counts = Counter()
    for (_, _, j), donors in pairs.items():
        a, b = donors
        check(a.keys() == b.keys(), "two complete records")
        before = inspect_pair(a["copy"], b["copy"], j)
        for label in a:
            if label != "copy":
                after = inspect_pair(a[label], b[label], j)
                counts[label] += int(bool(after) and not before)
    return counts, len(pairs)


def choose(counts):
    """Return choice probabilities. No performance numbers enter the selector."""
    check(set(counts) == set(METHODS) and all(n >= 0 for n in counts.values()), "incomplete comparison")
    fewest = min(counts.values())
    top = [k for k in METHODS if counts[k] == fewest]
    return {k: Fraction(int(k in top), len(top)) for k in METHODS}


def select(trials):
    selected = []
    for p in POOLS:
        for seed in SEEDS:
            labels = {m: f"{p}_{seed}_{m}" for m in METHODS}
            if not any(k in trials for k in labels.values()):
                continue
            check(all(k in trials for k in labels.values()), "missing method")
            counts = {m: trials[k] for m, k in labels.items()}
            choice = choose(counts)
            selected.append(dict(pool=p, seed=seed, ties=sum(v > 0 for v in choice.values()),
                                 **{m+"_alerts": v for m, v in counts.items()},
                                 **{m+"_prob": v for m, v in choice.items()}))
    return selected


def score_draw(pick, totals):
    labels = {m: f"{pick['pool']}_{pick['seed']}_{m}" for m in METHODS}
    rows = []
    rules = {
        "minimum": {m: pick[m+"_prob"] for m in METHODS},
        "equiprobable": {m: Fraction(1, len(METHODS)) for m in METHODS},
        "fixed_uniform": {m: Fraction(int(m == "uniform")) for m in METHODS},
    }
    for rule, probs in rules.items():
        check(sum(probs.values()) == 1, "mixture weights")
        scores = {k: sum(prob * totals[labels[m]][k] for m, prob in probs.items()) for k in FIELDS}
        rows.append(dict(pool=pick["pool"], seed=pick["seed"], rule=rule, **scores))
    return rows


def main():
    choices, sizes = {}, {}
    for half in HALVES:
        counts, sizes[half] = inspect_half(half)
        choices[half] = select(counts)
    measured = all(sizes.values()) and all(choices.values())
    save_once(HERE / "inspection_budget.json", dict(measured=measured, **{
        h: dict(directions=n, draws=len(choices[h]), answers=12*n*(1+3*len(choices[h]))) for h, n in sizes.items()}))
    if not measured:
        print("Unmeasured inspection contrast")
        return
    export(HERE / "inspection.csv", [dict(inspected=h, **r) for h, rows in choices.items() for r in rows])
    # Join to scored results only after fixing both selections.
    data, blocks = summaries.load()
    labels = sorted(next(iter(data.values())))
    heads = {h: {key[0].rsplit("-", 1)[0] for key, block in blocks.items() if block.startswith(h)} for h in HALVES}
    check(not heads[HALVES[0]] & heads[HALVES[1]], "shared action menu")
    detail, table = [], []
    for source, test in zip(HALVES, HALVES[::-1], strict=True):
        local = {k: v for k, v in data.items() if blocks[k].startswith(test)}
        check(len(local) == sizes[test], test)
        totals, _ = summaries.totals(local, labels)
        picks = choices[source]
        for pick in picks:
            for r in score_draw(pick, totals):
                detail.append(dict(inspected=source, scored=test, **r))
        for rule in RULES:
            rows = [r for r in detail if r["inspected"] == source and r["rule"] == rule]
            check(len(rows) == len(picks), "missing scores")
            table.append(dict(inspected=source, scored=test, rule=rule, n=len(rows), directions=len(local),
                              **{f"minima_{j}": sum(r["ties"] == j for r in picks) for j in (1, 2, 3)},
                              **{k: mean(r[k] for r in rows) for k in FIELDS}))
    export(HERE / "cross_scores.csv", detail)
    export(HERE / "cross_summary.csv", table)
    for r in table:
        print(r["inspected"], r["scored"], r["rule"], *(f"{k}={r[k]}" for k in FIELDS))


if __name__ == "__main__":
    main()
