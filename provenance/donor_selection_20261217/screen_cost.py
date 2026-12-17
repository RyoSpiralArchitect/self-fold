"""Count logical queries of an early-stop policy from archived, full-batch copy records."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from statistics import mean

from provenance.active_edit_20261217.audit import check, read, records
from provenance.donor_selection_20261217.audit import HERE, POOLS, SEEDS


def costed_flag(choices, i, j):
    """Short-circuit only when a necessary condition is already violated."""
    seen = set()

    def both(r, order):
        seen.add((r, order))
        return (choices[r, order, 0], choices[r, order, 1])

    a, b = both(j, 0)
    if a is None or a != b or both(j, 1) != (a, a):
        return False, False, seen
    for r in (i, *sorted(set(range(4)) - {i, j})):
        first, second = both(r, 0), both(r, 1)
        if None in first or first != second:
            return False, True, seen
    return True, True, seen


def extract(stage):
    data = defaultdict(dict)
    for row in records(HERE / stage):
        if row["bank"] == "boards":
            continue
        donor = int(row["id"][-1])
        uid = f'{row["id"][:-1]}0:0:{row["recipient_op"]}:{row["source_op"]}'
        for q in row["cells"]["copy"]["judgments"]:
            key = q["row"], q["order"], donor
            check(key not in data[uid], "duplicate choice")
            data[uid][key] = (None if q["a"] == q["b"] else q["order"] ^ int(q["a"] < q["b"]))
    result = {}
    for uid, choices in data.items():
        check(len(choices) == 16, uid)
        i, j = (int(op[-1]) for op in uid.split(":")[-2:])
        passed, reduced, seen = costed_flag(choices, i, j)
        result[uid] = passed, reduced, seen
    return result


def draw(signals, seed, k, short=False):
    ordered = sorted(signals, key=lambda uid: sha256(f"{seed}/{uid}".encode()).digest())
    visits, positives, remaining, queries = 0, [], [], set()
    for uid in ordered:
        if len(positives) == k:
            break
        visits += 1
        passed, reduced, used = signals[uid]
        queries.update((uid, r, o) for r, o in used)
        (positives if (reduced if short else passed) else remaining).append(uid)
    return sorted((positives+remaining)[:k]), visits, queries


def analyze(stage):
    data = extract(stage)
    check(len(data) == read(HERE / stage / "result.json")["directions"], "fresh panel count")
    result = dict(n=len(data), stable=sum(x[0] for x in data.values()), target_only=sum(x[1] for x in data.values()),
                  changed=sorted(uid for uid, (full, target, _) in data.items() if full != target))
    if stage == "evaluate":
        return result
    plan = read(HERE / "selection.json")
    result["pools"] = {}
    for pool in POOLS:
        signals = {x["id"]: data[x["id"]] for x in plan["signals"][pool]}
        check(all(signals[x["id"]][0] == x["stable_collapse"] for x in plan["signals"][pool]), "full signal")
        if not signals:
            continue
        k = min(12, len(signals))
        counts, common, visited = [], set(), set()
        for seed in SEEDS:
            original = plan["fits"][f"{pool}_{seed}_collapse"]
            selected, n, used = draw(signals, seed, k)
            check(original == selected, "changed acquisition")
            alternate, n_short, _ = draw(signals, seed, k, short=True)
            common.update(used)
            visited.update(uid for uid, _, _ in used)
            counts.append(dict(seed=seed, visited=n, exact_full=16*n, exact_early=2*len(used),
                               target_only=4*n_short, overlap=len(set(selected) & set(alternate)),
                               same=alternate == selected))
        result["pools"][pool] = dict(
            draws=counts, screen=16*len(signals), union_exact_full=16*len(visited),
            union_exact_early=2*len(common),
            same_target_only=sum(x["same"] for x in counts), mean_exact_early=mean(x["exact_early"] for x in counts))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("screen", "evaluate"))
    print(json.dumps(analyze(cli.parse_args().stage), indent=2, sort_keys=True))
