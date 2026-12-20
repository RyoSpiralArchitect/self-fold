"""Audit what changes between paired fits before looking at held-out transfers."""

from collections import Counter, defaultdict
from itertools import combinations
from math import exp, log1p
from statistics import mean

from provenance.active_edit_20261217.audit import check, read, records
from provenance.donor_selection_20261217.audit import tag, unit_id
from provenance.donor_selection_20261217.summaries import export
from provenance.row_priority_20261220.audit import HERE, METHODS, POOLS, SEEDS, read_bank


def initial_terms():
    cases, teachers, expected, _ = read_bank("screen")
    losses = defaultdict(list)
    for row in records(HERE / "screen"):
        rid = row["id"]
        key = tag(cases[rid], row)
        teacher = teachers[rid, key[-1]]["judgments"]
        signs = {q["prompt_sha256"]: 1 if q["a"] > q["b"] else -1 for q in teacher}
        for q in row["cells"]["copy"]["judgments"]:
            signed = signs[q["prompt_sha256"]] * (q["a"]-q["b"])
            losses[unit_id(key), q["row"]].append(log1p(exp(1-signed)))
    check(len(losses) == 4*len(expected) and all(len(v) == 4 for v in losses.values()), "initial terms")
    return cases, {k: mean(v) for k, v in losses.items()}


def vector_text(v):
    return "|".join(f"{w:g}" for w in v)


def acquisition(plan):
    cases, costs = initial_terms()
    rows, draws, overview, exposure = [], [], [], []
    for p in POOLS:
        used, names, unique, allkeys = Counter(), set(), set(), []
        eligible = {s["id"] for s in plan["signals"][p]}
        for seed in SEEDS:
            label = f"{p}_{seed}"
            draw = plan["draws"][label]
            if not draw["slots"]:
                continue
            keys = plan["fits"][label+"_own"]
            allocation = {m: plan["weights"][label+"_"+m] for m in METHODS}
            check(all(plan["fits"][label+"_"+m] == keys and sorted(vectors) == keys
                      for m, vectors in allocation.items()) and set(keys) <= eligible, "identical fit inputs")
            check(len(keys) == len(set(keys)) == 12, "one full draw")
            used.update(keys)
            unique.add(tuple(keys))
            allkeys.append(set(keys))
            total = {m: Counter() for m in METHODS}
            diff, high_old, before = 0, 0, Counter()
            for uid in keys:
                rid, _, src, dst = uid.split(":")
                case = cases[rid]
                names.add(case["menu"])
                clause, layout = case["clause"], "".join(map(str, case["rows"]))
                i, j = int(src[-1]), int(dst[-1])
                a, b = [allocation[m][uid] for m in ("own", "swap")]
                changed = a != b
                diff += changed
                high_old += a[i] > 1
                for m, vectors in allocation.items():
                    check(vectors[uid][j] == 1 and sum(vectors[uid]) == 4, "destination dose")
                    for r, w in enumerate(vectors[uid]):
                        total[m][clause, layout, i, j, r] += 4*w
                        before[m] += w * costs[uid, r] / 48
                rows.append(dict(pool=p, seed=seed, table=case["table"], clause=clause,
                                 layout=layout, source=i, destination=j, own=vector_text(a), swap=vector_text(b),
                                 changed=int(changed), **{f"loss_{r}": round(costs[uid, r], 9) for r in range(4)}))
            check(len({cases[k.split(":")[0]]["menu"] for k in keys}) == 6, "name reuse")
            check(total["own"] == total["swap"] and all(sum(v.values()) == 192 for v in total.values()),
                  "different exposure totals")
            check(diff == draw["changed"], "number of changed vectors")
            for c, lay, i, j, r in sorted(total["own"]):
                exposure.append(dict(pool=p, seed=seed, clause=c, layout=lay, source=i, destination=j,
                                     row=r, **{m: total[m][c, lay, i, j, r] for m in METHODS}))
            draws.append(dict(pool=p, seed=seed, matches=draw["options"], changed=diff,
                              old_priority=high_old, **{m+"_loss": round(before[m], 9) for m in METHODS}))
        shared = [len(a & b) for a, b in combinations(allkeys, 2)]
        section = [r for r in draws if r["pool"] == p]
        overview.append(dict(pool=p, directions=len(eligible), candidates=len(eligible)//2,
                             matches=plan["draws"][f"{p}_{SEEDS[0]}"]["options"],
                             draws=len(allkeys), distinct_batches=len(unique), used_pairs=len(used)//2, names=len(names),
                             all_directions=sum(used.values()), exchanged=sum(v["changed"] for v in section),
                             mean_pair_overlap=round(mean(shared)/2, 4) if shared else None,
                             max_draws_per_pair=max(used.values(), default=0)))
    return rows, draws, overview, exposure


if __name__ == "__main__":
    data = acquisition(read(HERE / "selection.json"))
    for name, entries in zip(("weights", "acquisition", "support", "exposure"), data, strict=True):
        export(HERE / "screen" / (name+".csv"), entries)
    for line in data[2]:
        print(line)
