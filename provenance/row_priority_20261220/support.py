"""Count how matched opportunities, training and held-out scores vary by row pair."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

from provenance.active_edit_20261217.audit import WORLDS, check, read
from provenance.donor_selection_20261217.summaries import export
from provenance.row_priority_20261220 import summaries
from provenance.row_priority_20261220.audit import HERE, METHODS, POOLS, SEEDS

PAIRS = tuple(combinations(range(4), 2))


def key_pair(uid):
    return tuple(sorted(int(k[-1]) for k in uid.split(":")[-2:]))


def supports():
    cases = {c["id"]: c for p in POOLS for i in range(1, 6)
             for c in read(HERE / f"{p}{i}" / "candidates.json")["cases"]}
    plan = read(HERE / "selection.json")
    out = []
    for p, signals in plan["signals"].items():
        by_pair = defaultdict(dict)
        for q in signals:
            rid = q["id"].split(":")[0]
            i, j = [int(k[-1]) for k in q["id"].split(":")[-2:]]
            by_pair[key_pair(q["id"]), rid][i] = tuple(q["priority"])
        cnt = Counter()
        for pair in PAIRS:
            local = {rid: v for (ab, rid), v in by_pair.items() if ab == pair}
            check(all(set(v) == set(pair) for v in local.values()), pair)
            same, contrast = 0, 0
            for rid1, rid2 in combinations(sorted(local), 2):
                a, b = cases[rid1], cases[rid2]
                if a["menu"] == b["menu"] or a["clause"] != b["clause"] or a["rows"] != b["rows"]:
                    continue
                same += 1
                contrast += local[rid1] != local[rid2]
            old = sum(v[i][i] == 2 for v in local.values() for i in pair)
            keys = [k for s in SEEDS for k in plan["draws"][f"{p}_{s}"]["slots"] if key_pair(k) == pair]
            out.append(dict(pool=p, row_a=WORLDS[pair[0]], row_b=WORLDS[pair[1]], candidates=len(local),
                            directions=len(local)*2, old_priority=old, structural_matches=same,
                            different_priorities=contrast, used=len(keys), unique_used=len(set(keys))))
            cnt.update(pairs=len(local), matches=contrast, used=len(keys))
        d = [plan["draws"][f"{p}_{s}"] for s in SEEDS]
        check(cnt["used"] == sum(r["pairs"] for r in d) and cnt["pairs"]*2 == len(signals)
              and all(draw["options"] == cnt["matches"] for draw in d), "matching support")
    return out


def evaluate(rows):
    used = {(v["row_a"], v["row_b"]) for v in rows if v["used"]}
    data, blocks = summaries.load()
    if not data:
        return
    by_group = defaultdict(dict)
    for k, values in data.items():
        pair = tuple(sorted(int(r[-1]) for r in k[2:]))
        names = tuple(WORLDS[i] for i in pair)
        by_group[" | ".join(names)][k] = values
        by_group["seen" if names in used else "unseen"][k] = values
        by_group["all"][k] = values
    labels = sorted(next(iter(data.values())))
    methods = {"copy": ["copy"], **{m: [k for k in labels if k.endswith("_"+m)] for m in METHODS}}
    out = []
    for group, group_data in sorted(by_group.items()):
        results, _ = summaries.totals(group_data, labels)
        sums = {}
        for m, fits in methods.items():
            if not fits:
                continue
            fields = ("full", "table", "target", "pair_full", "safe_repairs", "losses", "retained")
            sums[m] = {k: mean(results[f][k] for f in fits) for k in fields}
            out.append(dict(movement=group, method=m, fits=len(fits), directions=len(group_data),
                            tables=results["copy"]["tables"], risk=results["copy"]["risk"], **sums[m]))
    for m in methods:
        total = next((r for r in out if r["movement"] == "all" and r["method"] == m), None)
        if total is not None:
            for field in ("directions", "full", "target", "pair_full", "safe_repairs", "losses"):
                parts = [r[field] for r in out if r["movement"] in {"seen", "unseen"} and r["method"] == m]
                check(abs(total[field]-sum(parts)) < 1e-10, (m, field))
    export(HERE / "movement_scores.csv", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("screen", "evaluate"))
    data = supports()
    export(HERE / "screen/matching_support.csv", data)
    if cli.parse_args().stage == "evaluate":
        evaluate(data)
