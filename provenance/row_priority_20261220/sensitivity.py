"""Descriptive robustness to deleting one draw or an entire held-out action menu."""

from collections import Counter, defaultdict
from fractions import Fraction

from provenance.active_edit_20261217.audit import check, read
from provenance.donor_selection_20261217.summaries import export
from provenance.row_priority_20261220.audit import HERE, POOLS, SEEDS
from provenance.row_priority_20261220.summaries import COMPARISONS, load, passes

FIELDS = ("losses", "full", "table", "target")


def contributions(data, left, right):
    counts = Counter(k[0] for k in data)
    parts = defaultdict(Counter)
    tables = defaultdict(set)
    for (t, *_), arms in data.items():
        name = t.rsplit("-", 1)[0].removeprefix("word-transfer-")
        tables[name].add(t)
        kept_a, target_a = arms[left]
        kept_b, target_b = arms[right]
        delta = int(kept_a and target_a) - int(kept_b and target_b)
        parts[name].update(dict(losses=int(arms["copy"][0])*(int(kept_b)-int(kept_a)),
                                full=delta, table=Fraction(delta, counts[t]), target=int(target_a)-int(target_b)))
    return parts, {name: len(group) for name, group in tables.items()}


def summaries(data, pairs):
    """Use one common deletion across all fits. Retain the sign of the table difference exactly."""
    contributions_by_draw = {}
    counts = {}
    for key, (a, b) in pairs.items():
        parts, counts = contributions(data, a, b)
        contributions_by_draw[key] = parts
    if not counts:
        return []
    all_draws, all_names = list(pairs), sorted(counts)
    n_tables = sum(counts.values())
    totals = Counter()
    by_draw, by_name = defaultdict(Counter), defaultdict(Counter)
    for draw, parts in contributions_by_draw.items():
        for name, values in parts.items():
            totals.update(values)
            by_draw[draw].update(values)
            by_name[name].update(values)

    def omission(kind, label, skipped, n, tables):
        changes = {f: Fraction(totals[f]-skipped[f], n*(tables if f == "table" else 1)) for f in FIELDS}
        return dict(omission=kind, omitted=label, n=n, tables=tables, **changes, joint=int(passes(changes)))

    rows = [omission("none", "", Counter(), len(pairs), n_tables)]
    if len(all_draws) > 1:
        rows.extend(omission("draw", d, by_draw[d], len(pairs)-1, n_tables) for d in all_draws)
    if len(all_names) > 1:
        rows.extend(omission("menu", name, by_name[name], len(pairs), n_tables-counts[name]) for name in all_names)
    return rows


def main():
    report = read(HERE / "evaluate/result.json")
    data, _ = load()
    rows = []
    for p in (*POOLS, "all"):
        for a, b in COMPARISONS:
            ids = [f"{pool}_{seed}" for pool in (POOLS if p == "all" else (p,)) for seed in SEEDS
                   if f"{pool}_{seed}_{a}" in report["arms"]]
            parts = summaries(data, {k: (k+"_"+a, k+"_"+b) for k in ids})
            if parts and a == "own" and p != "all" and report["comparison"][p][b]:
                registered = report["comparison"][p][b]
                check(all(parts[0][k] == Fraction(registered["means"][k]) for k in FIELDS)
                      and bool(parts[0]["joint"]) == registered["criterion"], (p, a, b))
            rows.extend(dict(pool=p, left=a, right=b, **row) for row in parts)
    export(HERE / "sensitivity.csv", rows)
    for a, b in COMPARISONS:
        for unit in ("draw", "menu"):
            panel = [r for r in rows if r["pool"] == "all" and r["left"] == a and r["right"] == b
                     and r["omission"] == unit]
            if panel:
                print(a, b, unit, len(panel), {k: (float(min(r[k] for r in panel)),
                      float(max(r[k] for r in panel))) for k in FIELDS})


if __name__ == "__main__":
    main()
