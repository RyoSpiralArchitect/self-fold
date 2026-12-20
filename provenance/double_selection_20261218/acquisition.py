"""Count flags, overlap and the copy judgments needed to recover each matched selection."""

from collections import Counter
import csv

from experiments.relay_distillation.active_edit_panel import model_id, ranking, read, require, save_once
from experiments.relay_distillation.double_selection_panel import HERE, METHODS, PAIRS, POOLS, SEEDS
from experiments.relay_distillation.reciprocal_selection_panel import pairs
from provenance.donor_selection_20261217.summaries import export
from provenance.reciprocal_selection_20261218.double_priority import identity, pattern


def scan(signals, seed):
    """Cold start in each draw. Screen only compatible candidates, lower row first."""
    flags = {s["id"]: s["stable_collapse"] for s in signals}
    data = pairs(signals)
    order = sorted(data, key=lambda uid: ranking(seed, "pair/"+uid))
    current = order[:PAIRS]
    queries = set()

    def inspect(uid):
        queries.add(uid)
        return flags[uid]

    def either(k):
        return any(inspect(uid) for uid in data[k]["ids"])

    def both(k):
        return all(inspect(uid) for uid in data[k]["ids"])

    def visit(step):
        preferred = either if step == 1 else both
        for i, original in enumerate(current):
            if (step == 1 and either(original)) or (step == 2 and (not either(original) or both(original))):
                continue
            for key in order:
                if key in current or data[key]["stratum"] != data[original]["stratum"]:
                    continue
                new = current[:i]+[key]+current[i+1:]
                if pattern(new, data) != pattern(current, data):
                    continue
                if preferred(key):
                    current[i] = key
                    break

    results = {"random": (current.copy(), set())}
    for step, method in enumerate(("either", "both"), 1):
        visit(step)
        results[method] = current.copy(), queries.copy()
    return results


def draw_stats(selection, full):
    costs, pairs_log, draws, changes = {}, [], [], []
    for pool in POOLS:
        signals = selection["signals"][pool]
        by_id = {s["id"]: s for s in signals}
        data = pairs(signals)
        if not signals:
            continue
        union = {m: set() for m in METHODS}
        selected = {m: Counter() for m in METHODS}
        for seed in SEEDS:
            scans = scan(signals, seed)
            for m, (keys, used) in scans.items():
                reference = selection["draws"][model_id(pool, seed, m)]
                require(keys == reference["slots"], "Early screening changed slots")
                sample = reference["ids"]
                flags = reference["counts"]
                kinds = Counter(k.split(":")[-1] for k in sample)
                require(kinds == Counter(k.split(":")[-2] for k in sample), "Movement imbalance")
                names = [identity(k) for k in keys]
                require(sum(flags) == sum(by_id[k]["stable_collapse"] for k in sample), "Wrong donor flags")
                selected[m].update(keys)
                union[m].update(used)
                draws.append(dict(pool=pool, seed=seed, method=m, pairs=len(keys), directions=len(sample),
                                  tables=len({t for n, t in names}), menus=len({n for n, t in names}),
                                  zero=flags.count(0), one=flags.count(1), two=flags.count(2),
                                  flagged_directions=sum(flags), copy_full=sum(full[k] for k in sample),
                                  scan_directions=len(used), scan_choices=16*len(used),
                                  **{f"write_and_restore_{r}": kinds[f"set{r}"] for r in range(4)}))
            for i, (d, e, b) in enumerate(zip(*(scans[m][0] for m in METHODS), strict=True)):
                changes.append(dict(pool=pool, seed=seed, slot=i+1, kind=data[d]["stratum"],
                                    random=d, either=e, both=b, **{m+"_flags": sum(
                                        by_id[u]["stable_collapse"] for u in data[k]["ids"])
                                        for k, m in zip((d, e, b), METHODS, strict=True)}))
        costs[pool] = dict(actual=16*len(signals), reused={m: 16*len(q) for m, q in union.items()})
        for key, pair in sorted(data.items()):
            status = []
            for uid in pair["ids"]:
                r = by_id[uid]
                status.append("flagged" if r["stable_collapse"] else "complete" if full[uid] else
                              "flip" if r["flips"] else "tie" if r["tied_pairs"] else "other")
                require(not (r["stable_collapse"] and full[uid]), "A flag must imply a transfer failure")
            pairs_log.append(dict(pool=pool, key=key, kind=pair["stratum"], low_to_high=status[0],
                                  high_to_low=status[1], **{m: selected[m][key] for m in METHODS}))
    return draws, pairs_log, changes, costs


def summarize():
    selection = read(HERE / "selection.json")
    with (HERE / "screen/directions.csv").open(newline="") as stream:
        full = {f"{q['table']}-c{q['clause']}-d0:0:{q['from']}:{q['to']}": bool(int(q["full"]))
                for q in csv.DictReader(stream) if q["arm"] == "copy"}
    draws, items, changes, costs = draw_stats(selection, full)
    require(sum(v["actual"] for v in costs.values()) == read(HERE / "screen/closed.json")["judgments"],
            "Unexpected copy cost")
    export(HERE / "acquisition.csv", draws)
    export(HERE / "screen/pairs.csv", items)
    export(HERE / "screen/slots.csv", changes)
    save_once(HERE / "screen/query_counts.json", costs)


if __name__ == "__main__":
    summarize()
