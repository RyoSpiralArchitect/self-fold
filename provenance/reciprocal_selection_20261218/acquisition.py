"""Count how often reciprocal priority can change a pair or the directions seen in training."""

from collections import Counter
import csv
from fractions import Fraction
from math import comb
from statistics import mean

from experiments.relay_distillation.active_edit_panel import model_id, ranking, read, require, save_once
from experiments.relay_distillation.reciprocal_selection_panel import (
    HERE, METHODS, PAIRS, POOLS, RECIPROCAL, SEEDS, pairs,
)
from provenance.donor_selection_20261217.summaries import export


def opportunity(n, f, k):
    require(0 <= f <= n and 0 <= k <= n, "Invalid finite population")
    m = min(f, k)
    same = Fraction(comb(f, m) * comb(n - f, k - m), comb(n, k))
    swaps = m - Fraction(k*f, n) if n else Fraction(0)
    return dict(pairs=n, flagged=f, sample=k, same_probability=float(same), expected_replaced=float(swaps))


def check_draw(data, a, b, by_kind):
    """Use the flagged deficit to check the shared ordering and movement controls."""
    def chosen(ids):
        selected = {k for k, item in data.items() if item["ids"][0] in ids}
        require({uid for k in selected for uid in data[k]["ids"]} == set(ids), "Lost a reciprocal direction")
        return selected

    kinds = {key: pair["stratum"] if by_kind else "all" for key, pair in data.items()}
    active, baseline = chosen(a), chosen(b)
    quota = Counter(kinds[k] for k in baseline)
    require(quota == Counter(kinds[k] for k in active), "Quota changed")
    available = Counter(kinds[k] for k in data if data[k]["flagged"])
    maximum = sum(min(n, available[k]) for k, n in quota.items())
    before = sum(data[k]["flagged"] for k in baseline)
    after = sum(data[k]["flagged"] for k in active)
    require(after == maximum and len(active - baseline) == maximum - before, "Unexpected replacement count")
    return len(active - baseline)


def scan(signals, seed, reciprocal):
    """Replay one sequential acquisition, spending all 16 judgments per visited direction."""
    passed = {x["id"]: x["stable_collapse"] for x in signals}
    groups = {"pair/"+k: v["ids"] for k, v in pairs(signals).items()} if reciprocal else {k: [k] for k in passed}
    chosen, remaining, visits = [], [], []
    for key in sorted(groups, key=lambda uid: ranking(seed, uid)):
        ids = groups[key]
        for uid in ids:
            visits.append(uid)
            if passed[uid]:
                chosen.extend(ids)
                break
        else:
            remaining.extend(ids)
        if len(chosen) == 2*PAIRS:
            break
    return sorted((chosen+remaining)[:2*PAIRS]), visits


def summarize():
    selection = read(HERE / "selection.json")
    costs = []
    stats = read(HERE / "screen/result.json")["selection"]
    draws, items, pools, pairs_log = [], [], {}, []
    with (HERE / "screen/directions.csv").open(newline="") as stream:
        full = {f"{q['table']}-c{q['clause']}-d0:0:{q['from']}:{q['to']}": bool(int(q["full"]))
                for q in csv.DictReader(stream) if q["arm"] == "copy"}
    for pool in POOLS:
        signals = selection["signals"][pool]
        by_id = {s["id"]: s for s in signals}
        data = pairs(signals)
        f = sum(v["flagged"] for v in data.values())
        n = len(data)
        counts = Counter(sum(by_id[x]["stable_collapse"] for x in v["ids"]) for v in data.values())
        state = opportunity(n, f, min(n, PAIRS))
        state.update(zero=counts[0], one=counts[1], two=counts[2])
        singles = Counter()
        selected = {m: Counter(uid for name, ids in selection["fits"].items()
                               if name.startswith(pool + "_") and name.endswith("_" + m)
                               for uid in ids) for m in RECIPROCAL}
        for key, pair in sorted(data.items()):
            status = []
            for uid in pair["ids"]:
                r = by_id[uid]
                if r["stable_collapse"]:
                    require(not full[uid], "A flagged direction cannot be complete")
                    status.append("flagged")
                elif full[uid]:
                    status.append("complete")
                else:
                    status.append("flip" if r["flips"] else "tie" if r["tied_pairs"] else "other")
            if status.count("flagged") == 1:
                singles[next(s for s in status if s != "flagged")] += 1
            pairs_log.append(dict(pool=pool, low_to_high_id=key, kind=pair["stratum"],
                                  low_to_high=status[0], high_to_low=status[1],
                                  **{m: selected[m][key] for m in RECIPROCAL}))
        state["other_direction"] = dict(singles)
        cache = {"single": set(), "active": set()}
        for seed in SEEDS:
            if not n:
                break
            batch = {m: selection["fits"][model_id(pool, seed, m)] for m in METHODS}
            for method, seen in cache.items():
                sample_ids, visits = scan(signals, seed, method == "active")
                require(sample_ids == batch[method] and len(set(visits)) == len(visits), "Changed draw")
                costs.append(dict(pool=pool, seed=seed, method=method, candidates=len(signals),
                                  queried=len(visits), queries=16*len(visits), uncached=16*len(set(visits)-seen)))
                seen.update(visits)
            items.append(dict(pool=pool, seed=seed,
                              active_vs_random=check_draw(data, batch["active"], batch["random"], False),
                              active_vs_matched=check_draw(data, batch["active"], batch["matched"], True),
                              within_vs_random=check_draw(data, batch["within"], batch["random"], True)))
            for m, ids in batch.items():
                sample = stats[pool]["draws"][model_id(pool, seed, m)]
                draws.append(dict(pool=pool, seed=seed, method=m, reciprocal=m in RECIPROCAL,
                                  directions=len(ids), tables=sample["tables"], menus=sample["menus"],
                                  pairs=sample["reverse_pairs"], priority_pairs=sample["flagged_pairs"],
                                  double=sample["double_flags"], flags=sample["composition"].get("collapse", 0),
                                  failures=sample["failed"], imbalance=sample["imbalance"],
                                  **{f"write_{i}": sample["by_target"].get(f"set{i}", 0) for i in range(4)},
                                  **{f"restore_{i}": sample["restores"].get(f"set{i}", 0) for i in range(4)}))
        if n:
            values = [r["active_vs_random"] for r in items if r["pool"] == pool]
            state.update(observed_replaced=mean(values), identical=values.count(0))
        pools[pool] = state
    export(HERE / "screen/pairs.csv", pairs_log)
    export(HERE / "screen/prefix_costs.csv", costs)
    export(HERE / "acquisition.csv", draws)
    export(HERE / "replacements.csv", items)
    save_once(HERE / "screen/opportunity.json", pools)


if __name__ == "__main__":
    summarize()
