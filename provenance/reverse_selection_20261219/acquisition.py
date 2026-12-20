"""Count flags, overlap and the copy judgments needed to recover each matched selection."""

from collections import Counter
import csv

from experiments.relay_distillation.active_edit_panel import model_id, ranking, read, require, save_once
from experiments.relay_distillation.reverse_selection_panel import HERE, METHODS, PAIRS, POOLS, SEEDS, layouts
from experiments.relay_distillation.reciprocal_selection_panel import pairs
from provenance.donor_selection_20261217.summaries import export
from provenance.reciprocal_selection_20261218.double_priority import identity, pattern


def clean(signal):
    return not (signal["tied_pairs"] or signal["flips"] or signal["stable_other_split"])


def scan(signals, seed, assignments):
    """Charge each distinct direction once per draw. Skip structural mismatches before looking at answers."""
    observed = {s["id"]: s for s in signals}
    data = pairs(signals)
    order = sorted(data, key=lambda uid: ranking(seed, "pair/"+uid))
    current = order[:PAIRS]
    queries = set()

    def inspect(uid):
        queries.add(uid)
        return observed[uid]

    def either(k):
        return any(inspect(uid)["stable_collapse"] for uid in data[k]["ids"])

    def options(i, original):
        for key in order:
            if key in current or data[key]["stratum"] != data[original]["stratum"]:
                continue
            new = current[:i]+[key]+current[i+1:]
            if pattern(new, data) == pattern(current, data):
                yield key

    results = {"random": (current.copy(), set())}
    for i, original in enumerate(current):
        if not either(original):
            current[i] = next((k for k in options(i, original) if either(k)), original)
    results["either"] = current.copy(), queries.copy()
    for i, original in enumerate(current):
        before = [inspect(uid) for uid in data[original]["ids"]]
        flags = [s["stable_collapse"] for s in before]
        if sum(flags) != 1 or all(map(clean, before)):
            continue
        for key in options(i, original):
            if assignments[key.split(":")[0]] != assignments[original.split(":")[0]]:
                continue
            for uid, expected in zip(data[key]["ids"], flags, strict=True):
                answer = inspect(uid)
                if answer["stable_collapse"] != expected or not clean(answer):
                    break
            else:
                current[i] = key
                break
    results["reverse"] = current.copy(), queries.copy()
    return results


def draw_stats(selection, full):
    assignments = layouts()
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
            scans = scan(signals, seed, assignments)
            require(scans["either"][1] <= scans["reverse"][1], "Lost a prior query")
            for m, (keys, used) in scans.items():
                reference = selection["draws"][model_id(pool, seed, m)]
                require(keys == reference["slots"], "Early screening changed slots")
                sample = reference["ids"]
                flags = reference["counts"]
                kinds = Counter(k.split(":")[-1] for k in sample)
                require(kinds == Counter(k.split(":")[-2] for k in sample), "Movement imbalance")
                names = [identity(k) for k in keys]
                require(sum(flags) == sum(by_id[k]["stable_collapse"] for k in sample), "Wrong donor flags")
                stable_one = sum(f == 1 and all(clean(by_id[u]) for u in data[k]["ids"])
                                 for k, f in zip(keys, flags, strict=True))
                selected[m].update(keys)
                union[m].update(used)
                draws.append(dict(pool=pool, seed=seed, method=m, pairs=len(keys), directions=len(sample),
                                  tables=len({t for n, t in names}), menus=len({n for n, t in names}),
                                  zero=flags.count(0), one=flags.count(1), two=flags.count(2),
                                  stable_one=stable_one, flagged_directions=sum(flags), copy_full=sum(full[k] for k in sample),
                                  scan_directions=len(used), scan_choices=16*len(used),
                                  **{f"write_and_restore_{r}": kinds[f"set{r}"] for r in range(4)}))
            for i, (d, e, b) in enumerate(zip(*(scans[m][0] for m in METHODS), strict=True)):
                if e != b:
                    require(assignments[e.split(":")[0]] == assignments[b.split(":")[0]],
                            "Changed initial layout")
                    require([by_id[u]["stable_collapse"] for u in data[b]["ids"]] ==
                            [by_id[u]["stable_collapse"] for u in data[e]["ids"]], "Changed flag side")
                changes.append(dict(pool=pool, seed=seed, slot=i+1, kind=data[d]["stratum"],
                                    random=d, either=e, reverse=b, changed=int(e != b), **{m+"_flags": sum(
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
                                  high_to_low=status[1], stable_one=int(status.count("flagged") == 1 and
                                  all(clean(by_id[u]) for u in pair["ids"])), **{m: selected[m][key] for m in METHODS}))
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
