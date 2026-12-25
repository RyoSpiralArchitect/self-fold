"""Count possible within-pool layouts using acquisition only. No new fits or score reads."""

from collections import Counter, defaultdict
from itertools import combinations, combinations_with_replacement
from experiments.relay_distillation.timing_panel import POOLS, last, HERE, read, require, save_once
from provenance.six_updates_20261222.depth import read_csv

def existing():
    samples = defaultdict(lambda: defaultdict(list))
    for row in read_csv(HERE / "exposure.csv"):
        if row["origin"] < row["destination"]:
            samples[row["pool"]][row["seed"]].append(row)

    def layout(rows):
        return Counter((r["mask"], r["clause"], r["origin"], r["destination"]) for r in rows)

    summary = {}
    for pool in POOLS:
        pairs = list(combinations(samples[pool].values(), 2))
        matched = [(a, b) for a, b in pairs if layout(a) == layout(b)]
        distinct = sum(len({v["noun"] for v in a+b}) == 12 for a, b in matched)
        summary[pool] = dict(combinations=len(pairs), matched=len(matched), disjoint_and_matched=distinct)
    return summary


def supports(pool, rows):
    cases = {c["id"]: c for block in POOLS[pool] for c in read(HERE / block / "candidates.json")["cases"]}
    flags = {s["id"]: s["priority"] for s in rows}
    pairs = last.reciprocal.pairs(rows)
    strata = defaultdict(set)
    for a, b in combinations(sorted(pairs), 2):
        ca, cb = [cases[k.split(":")[0]] for k in (a, b)]
        if (ca["menu"] == cb["menu"] or ca["mask"] != cb["mask"] or
                pairs[a]["stratum"] != pairs[b]["stratum"]):
            continue
        if any(flags[x] != flags[y] for x, y in zip(pairs[a]["ids"], pairs[b]["ids"], strict=True)):
            strata[ca["mask"], pairs[a]["stratum"]].add(frozenset((ca["menu"], cb["menu"])))
    blocks = {k: {a|b for a, b in combinations(items, 2) if a.isdisjoint(b)} for k, items in strata.items()}
    blocks = {k: sorted(v, key=lambda group: tuple(sorted(group))) for k, v in blocks.items() if v}
    # A matched group on each side consumes four different nouns in the same stratum.
    # Any surviving pair of disjoint matches can be oriented left/right independently.
    def name(k):
        return f"layout{k[0]:02d}/{k[1]}"

    feasible = []
    for i, j, k in combinations_with_replacement(sorted(blocks), 3):
        ok = any((a|b).isdisjoint(c) for a in blocks[i] for b in blocks[j] if a.isdisjoint(b)
                 for c in blocks[k])
        if ok:
            feasible.append([name(x) for x in (i, j, k)])
    return dict(pairs={name(k): len(v) for k, v in strata.items()},
                distinct_quartets={name(k): len(v) for k, v in blocks.items()},
                feasible_stratum_multisets=feasible)


if __name__ == "__main__":
    selection = read(HERE / "selection.json")
    trial = {p: supports(p, signals) for p, signals in selection["signals"].items()}
    for p, v in trial.items():
        require({sum(v["pairs"].values())} ==
                {d["options"] for d in selection["draws"].values() if d["pool"] == p}, p)
    summary = dict(existing=existing(), repacking=trial)
    save_once(HERE / "feasibility.json", summary)
    print(summary["existing"], {p: len(v["feasible_stratum_multisets"]) for p, v in trial.items()})
