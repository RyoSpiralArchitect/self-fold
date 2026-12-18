"""Dry run only. Can the protected-row weights differ under exact matching on the two edit addresses?"""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from math import exp
from statistics import mean

from experiments.relay_distillation.reciprocal_selection_panel import pairs
from experiments.relay_distillation.reverse_selection_panel import layouts
from provenance.active_edit_20261217.audit import check, read, records
from provenance.donor_selection_20261217.summaries import export
from provenance.reciprocal_selection_20261218.double_priority import identity
from provenance.reverse_selection_20261219.audit import HERE, SEEDS


def spread(scores):
    """Probability range across donors and orders, invariant to relabeling the actions."""
    lo, hi = min(scores), max(scores)
    # Use the mirrored representation for large positive scores to reduce cancellation.
    if lo + hi > 0:
        lo, hi = -hi, -lo
    return 1/(1+exp(-hi)) - 1/(1+exp(-lo))


def weights(gaps, target):
    """Allocate three units to the protected rows. One unit always goes to the destination."""
    check(set(gaps) == set(range(4)) - {target} and all(len(v) == 4 for v in gaps.values()), "protected prompts")
    widths = {r: spread(values) for r, values in gaps.items()}
    chosen = {r for r in gaps if widths[r] == max(widths.values())}
    return tuple(1 if r == target else .5 + (1.5 / len(chosen) if r in chosen else 0) for r in range(4))


def rotation(batch, priorities):
    """Move the vector to the next sorted direction with the same i and j, including singleton groups."""
    groups = defaultdict(list)
    for uid in sorted(batch):
        groups[tuple(uid.split(":")[-2:])].append(uid)
    result = {}
    for (_, destination), group in groups.items():
        for i, uid in enumerate(group):
            result[uid] = priorities[group[i-1]]
            check(result[uid][int(destination[-1])] == 1 and sum(result[uid]) == 4, uid)
        check(sorted(priorities[k] for k in group) == sorted(result[k] for k in group), group)
    check(len(result) == len(batch), "duplicate training direction")
    return result


def copy_scores():
    gaps, seen = defaultdict(lambda: defaultdict(list)), set()
    for row in records(HERE / "screen"):
        rid = row["id"].rsplit("-d", 1)[0] + "-d0"
        i, j = row["recipient_op"], row["source_op"]
        uid = f"{rid}:0:{i}:{j}"
        for q in row["cells"]["copy"]["judgments"]:
            r, o = q["row"], q["order"]
            if r == int(j[-1]):
                continue
            key = uid, row["id"], r, o
            check(key not in seen, key)
            seen.add(key)
            gaps[uid][r].append((q["a"] - q["b"])*(1 - 2*o))
    return gaps, {uid: weights(v, int(uid[-1])) for uid, v in gaps.items()}


def inspect(gaps, priorities):
    draws = read(HERE / "selection.json")["fits"]
    results = []
    for arm, batch in sorted(draws.items()):
        pool, seed, method = arm.split("_")
        control = rotation(batch, priorities)
        changed = [uid for uid in batch if priorities[uid] != control[uid]]
        widths = [max(spread(x) for x in gaps[uid].values()) for uid in batch]
        results.append(dict(pool=pool, seed=seed, method=method, n=len(batch), changed=len(changed),
                            mean_max_range=mean(widths), max_range=max(widths),
                            **{f"high_{r}": sum(priorities[u][r] > 1 for u in batch) for r in range(4)}))
    return results


def matched(pool, signals, priorities, assignments):
    """Second feasibility check. Pick three matched pairs of reciprocal examples, without reusing any noun."""
    groups = pairs(signals)
    options = []
    for a, b in combinations(sorted(groups), 2):
        if groups[a]["stratum"] != groups[b]["stratum"]:
            continue
        if assignments[a.split(":")[0]] != assignments[b.split(":")[0]]:
            continue
        if identity(a)[0] == identity(b)[0]:
            continue
        n = sum(priorities[x] != priorities[y] for x, y in zip(groups[a]["ids"], groups[b]["ids"], strict=True))
        if n:
            options.append((a, b, n))

    def distinct(block):
        return len({identity(k)[0] for a, b, _ in block for k in (a, b)}) == 6

    for seed in SEEDS:
        def rank(v):
            return sha256(f"{seed}/risk/{v[0]}/{v[1]}".encode()).digest()

        order = sorted(options, key=rank)
        chosen = next((sample for sample in combinations(order, 3) if distinct(sample)), ())
        slots = [k for a, b, _ in chosen for k in (a, b)]
        changed = 0
        for a, b, n in chosen:
            batch = groups[a]["ids"]+groups[b]["ids"]
            shuffled = rotation(batch, priorities)
            difference = sum(priorities[k] != shuffled[k] for k in batch)
            check(difference == 2*n, "different row exposures")
            changed += difference
        yield dict(pool=pool, seed=seed, options=len(options), pairs=len(slots), directions=2*len(slots),
                   changed=changed, slots="|".join(slots))


if __name__ == "__main__":
    gaps, priorities = copy_scores()
    export(HERE / "screen/priority_check.csv", inspect(gaps, priorities))
    assignments = layouts()
    samples = [v for pool, signals in read(HERE / "selection.json")["signals"].items()
               for v in matched(pool, signals, priorities, assignments)]
    export(HERE / "screen/priority_matched.csv", samples)
