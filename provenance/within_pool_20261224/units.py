"""Count whole tasks and intermediate failures on the exact same frozen answers."""

from collections import defaultdict
from csv import DictReader
from fractions import Fraction as Q
from statistics import mean

from .audit import HERE, SEEDS, SOURCE, check, read
from .tables import export


def banks(path):
    data = defaultdict(dict)
    table, pair = {}, {}
    with (path / "directions.csv").open(newline="") as stream:
        for r in DictReader(stream):
            k, t = r["fit"], r["direction"]
            hits = sum(int(r[f"row{i}"]) for i in range(4))
            ok, held = int(r["full"]), int(r["kept"])
            check(t not in data[k] and (hits == 16) == bool(ok) and
                  ok == held * int(r["target"]), (k, t))
            data[k][t] = (hits, ok, held)
            tab = r["table"]
            check(table.setdefault(t, tab) == tab, t)
            address = (tab, r["clause"], *sorted([r["origin"], r["destination"]]))
            check(pair.setdefault(t, address) == address, t)
    check(all(set(v) == set(table) for v in data.values()), "coverage")
    return data, table, pair


def groups(keys):
    grouped = defaultdict(list)
    for k, label in keys.items():
        grouped[label].append(k)
    return list(grouped.values())


def inspect(data, table, pair, fits):
    by_table, by_pair = groups(table), groups(pair)
    check(all(len(p) == 2 for p in by_pair), "orphan reciprocal move")
    out = {}
    for model in fits:
        t1, t2, t6, t8 = (data[f"{model}_s{i}"] for i in (1, 2, 6, 8))
        summary = {}
        for step, points in ((1, t1), (2, t2), (6, t6), (8, t8)):
            summary[f"answers{step}"] = sum(row[0] for row in points.values())
            summary[f"complete{step}"] = sum(row[1] for row in points.values())
            summary[f"reciprocal{step}"] = sum(all(points[x][1] for x in g) for g in by_pair)
            summary[f"strict{step}"] = sum(all(points[x][1] for x in g) for g in by_table)
        past = [t1, t2]
        ever = {u for u in table if data["copy"][u][2] and not all(s[u][2] for s in past)}
        final = {u for u in table if t6[u][1]}
        recovered = {u for u in ever if t6[u][2]}
        clean = {u for u in final if all(s[u][1] for s in past)}
        summary.update(early_damage=len(ever), restored_by6=len(recovered),
                       restored_and_complete=len(recovered & final),
                       complete_1_2_6=len(clean), complete6_only_or_partial=len(final-clean),
                       strict_1_2_6=sum(set(g) <= clean for g in by_table),
                       reciprocal_1_2_6=sum(set(g) <= clean for g in by_pair),
                       damage6=sum(data["copy"][u][2] and not t6[u][2] for u in table))
        out[model] = summary
    return dict(answers=16*len(table), complete=len(table), reciprocal=len(by_pair),
                strict=len(by_table), protected=sum(row[2] for row in data["copy"].values())), out


def rank(summary, records):
    result = []
    for r in records:
        a, b = summary[r["fit_a"]], summary[r["fit_b"]]
        sign = (int(r["flags_a"]) < int(r["flags_b"])) - (int(r["flags_a"]) > int(r["flags_b"]))
        gap = {key: sign*(a[key]-b[key]) for key in a}
        if "end" in r:
            check(gap["complete6"] == int(r["end"]) and gap["complete2"] == int(r["start"]), r)
        order = ["answers", "complete", "reciprocal", "strict"]
        for key in order:
            gap[key+"_gain"] = gap[key+"6"]-gap[key+"2"]
        result.append(dict(fit_a=r["fit_a"], fit_b=r["fit_b"], pool=r["pool"],
                           step=int(r["step"]), chosen={0: "none", 1: r["fit_a"], -1: r["fit_b"]}[sign], **gap))
    return result


def compare(rows):
    for step in (1, 2):
        sample = [r for r in rows if r["step"] == step]
        separated = [r for r in sample if r["chosen"] != "none"]
        for key in sample[0]:
            if key in ("fit_a", "fit_b", "pool", "step", "chosen"):
                continue
            yield dict(step=step, metric=key, n=len(sample), check_ties=len(sample)-len(separated),
                       positive=sum(r[key] > 0 for r in separated), zero=sum(r[key] == 0 for r in separated),
                       negative=sum(r[key] < 0 for r in separated),
                       chosen_minus_uniform=mean(Q(r[key], 2) for r in sample))


def scoring(archive=False):
    root, prefix = (SOURCE, "historical_") if archive else (HERE, "")
    if archive:
        with (HERE / "historical_pairs.csv").open(newline="") as stream:
            rows = [r for r in DictReader(stream) if int(r["same_joint"])]
    else:
        draws = read(HERE / "selection.json")["draws"]
        rows = []
        for step in (1, 2):
            decisions = read(HERE / f"look{step}/decision.json")["choices"]
            for seed in SEEDS:
                flags = decisions[str(seed)]["alerts"]
                rows.append(dict(fit_a=f"left_{seed}_uniform", fit_b=f"right_{seed}_uniform",
                                 pool=draws[str(seed)]["pool"], step=step,
                                 flags_a=flags["left"], flags_b=flags["right"]))
    expected = read(root / "result.json")
    data, table, pair = banks(root)
    fits = sorted({r[key] for r in rows for key in ("fit_a", "fit_b")})
    denom, summary = inspect(data, table, pair, fits)
    check(denom["complete"] == expected["coverage"]["test"]["directions"] and
          denom["strict"] == expected["coverage"]["test"]["eligible_tables"], "unit denominators")
    for k, entry in summary.items():
        for step in (1, 2, 6, 8):
            check(entry[f"complete{step}"] == expected["candidates"][f"{k}_s{step}"]["full"], (k, step))
    differences = rank(summary, rows)
    export(prefix+"units_by_fit", (dict(fit=k, **values) for k, values in summary.items()))
    export(prefix+"units_paired", differences)
    export(prefix+"units", compare(differences))
    print(denom, len(summary), "distinct fits")


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--historical", action="store_true")
    scoring(parser.parse_args().historical)
