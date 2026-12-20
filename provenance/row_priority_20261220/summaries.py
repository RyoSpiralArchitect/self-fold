"""Paired direction-level counts and sensitivity to shared evaluation menus."""

from collections import Counter, defaultdict
import csv
from fractions import Fraction
from statistics import mean

from experiments.relay_distillation.active_edit_panel import save_once
from provenance.active_edit_20261217.audit import check, read
from provenance.donor_selection_20261217.summaries import export
from provenance.row_priority_20261220.audit import HALVES, HERE, METHODS, POOLS, SEEDS

METRICS = ("losses", "full", "table", "target", "pair_full", "safe_repairs")
COMPARISONS = (("own", "uniform"), ("own", "swap"), ("swap", "uniform"))


def difference(a, b):
    return {k: a[k]-b[k] for k in METRICS}


def passes(d):
    return d["losses"] < 0 and min(d["full"], d["table"], d["target"]) >= 0


def load():
    data = defaultdict(dict)
    blocks = {}
    with (HERE / "evaluate/directions.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            k = r["table"], int(r["clause"]), r["from"], r["to"]
            check(blocks.setdefault(k, r["block"]) == r["block"] and r["arm"] not in data[k], k)
            kept = int(r["old_of_4"])+int(r["untouched_of_8"]) == 12
            target = int(r["target_of_4"]) == 4
            check((kept and target) == bool(int(r["full"])), "full")
            data[k][r["arm"]] = kept, target
    return data, blocks


def totals(data, labels):
    result, pairs = {}, {}
    for label in labels:
        by_table = defaultdict(list)
        row = Counter()
        for (t, c, i, j), arms in data.items():
            kept, target = arms[label]
            a, b = arms["copy"]
            by_table[t].append(kept and target)
            row.update(dict(full=kept and target, target=target, retained=kept,
                            losses=a and not kept, risk=a, repaired=not b and target,
                            safe_repairs=a and not b and target and kept,
                            repaired_with_loss=a and not b and target and not kept,
                            pair_full=i < j and kept and target and all(data[t, c, j, i][label])))
        pairs[label] = {t: Fraction(sum(v), len(v)) for t, v in by_table.items()}
        result[label] = dict(directions=len(data), tables=len(by_table), **row,
                             table=mean(pairs[label].values()) if data else None)
    return result, pairs


def deltas(data, a, b):
    result = Counter()
    for arms in data.values():
        ra, ta = arms[a]
        rb, tb = arms[b]
        r, _ = arms["copy"]
        result.update(dict(full_gain=ra and ta and not (rb and tb), full_loss=rb and tb and not (ra and ta),
                           protected_only_left=r and ra and not rb, protected_only_right=r and rb and not ra,
                           damaged_both=r and not ra and not rb, target_gain=ta and not tb,
                           target_loss=tb and not ta))
    return dict(result)


def compare(data, labels, report=None):
    sums, _ = totals(data, labels)
    draw_rows, paired, overview = [], [], []
    for label, x in sums.items():
        p, seed, m = label.split("_") if label != "copy" else ("base", 0, "copy")
        draw_rows.append(dict(pool=p, seed=seed, method=m, **x))
        if report:
            arm = report["arms"][label]
            check(all(arm[k] == x[k] for k in ("full", "target", "retained", "safe_repairs", "pair_full"))
                  and len(arm["retention_losses"]) == x["losses"] and abs(arm["table_mean"]-x["table"]) < 1e-12,
                  label)
    for pool in POOLS:
        for seed in SEEDS:
            for left, right in COMPARISONS:
                a, b = [f"{pool}_{seed}_{m}" for m in (left, right)]
                if a not in sums or b not in sums:
                    continue
                d = difference(sums[a], sums[b])
                gross = deltas(data, a, b)
                check((gross["full_gain"]-gross["full_loss"], gross["target_gain"]-gross["target_loss"],
                       gross["protected_only_right"]-gross["protected_only_left"]) ==
                      (d["full"], d["target"], d["losses"]), "unbalanced changes")
                paired.append(dict(pool=pool, seed=seed, left=left, right=right,
                                   **d, **gross, joint=int(passes(d))))
    for pool in (*POOLS, "all"):
        for left, right in COMPARISONS:
            block = [r for r in paired if (pool == "all" or r["pool"] == pool)
                     and r["left"] == left and r["right"] == right]
            if not block:
                continue
            d = {k: mean(Fraction(r[k]) for r in block) for k in METRICS}
            row = dict(pool=pool, left=left, right=right, n=len(block), **d,
                       better=sum(r["losses"] < 0 for r in block), tied=sum(r["losses"] == 0 for r in block),
                       worse=sum(r["losses"] > 0 for r in block), joint=sum(r["joint"] for r in block))
            overview.append(row)
            if pool != "all" and left == "own" and report:
                ref = report["comparison"][pool][right]
                if ref:
                    check(passes(d) == ref["criterion"] and {k: str(v) for k, v in d.items()} == ref["means"],
                          "draw-level replay")
    return draw_rows, paired, overview


def by_menu(data, labels):
    # All rows within a table contribute together. Deletion is a descriptive
    # diagnostic, never a choice of the panel used for the primary comparison.
    tables = Counter(k[0] for k in data)
    methods = {m: [x for x in labels if x.endswith("_"+m)] for m in METHODS}
    groups = defaultdict(Counter)
    for (t, _, _, _), arms in data.items():
        name = t.rsplit("-", 1)[0].removeprefix("word-transfer-")
        for method, fitted in methods.items():
            for fit in fitted:
                keep, target = arms[fit]
                groups[name, method].update(dict(full=keep and target, target=target,
                    losses=arms["copy"][0] and not keep, table=Fraction(int(keep and target), tables[t])))
    out = []
    for name in sorted({k[0] for k in groups}):
        section = [k for k in data if k[0].rsplit("-", 1)[0] == "word-transfer-"+name]
        for a, b in COMPARISONS:
            diff = {k: groups[name, a][k]-groups[name, b][k] for k in ("full", "target", "losses", "table")}
            out.append(dict(menu=name, left=a, right=b, directions=len(section),
                            tables=len({k[0] for k in section}), **diff))
    return out


def budget():
    stages = {name: read(HERE / name / "closed.json") for name in ("fit", "screen", "evaluate")}
    receipts = [read(path) for path in sorted(HERE.glob("*/qualification/closed.json"))]
    check(len(receipts) == 27 and all(r["judgments"] == 3072 for r in receipts), "intake budget")
    raw = [*receipts, *stages.values()]
    check(all(r["final_opened"] is False and not r["model_updates"] and not r["generations"] for r in raw),
          "unexpected generation, model update or challenge")
    training = list(stages["fit"]["budgets"].values())
    return dict(native_runs=len(raw), generations=0, model_updates=0,
                qualification=dict(screen=15*3072, evaluate=12*3072),
                transfers={k: stages[k]["judgments"] for k in ("screen", "evaluate")},
                training=dict(fits=len(training), updates=sum(t["updates"] for t in training),
                              choices=sum(t["training_choices"] for t in training)),
                checks=dict(calibration=sum(s["calibration_judgments"] for s in raw),
                            parity=sum(t["copy_parity_choices"] for t in training),
                            intact={k: v["replay_judgments"] for k, v in stages.items()}))


def main():
    report = read(HERE / "evaluate/result.json")
    labels = sorted(report["arms"])
    data, blocks = load()
    save_once(HERE / "budget.json", budget())
    if not data:
        print("No eligible test directions")
        return
    draws, paired, overview = compare(data, labels, report)
    export(HERE / "draws.csv", draws)
    export(HERE / "paired.csv", paired)
    export(HERE / "contrasts.csv", overview)
    export(HERE / "menu_deltas.csv", by_menu(data, labels))
    halves = []
    for name in HALVES:
        restricted = {k: d for k, d in data.items() if blocks[k].startswith(name)}
        if restricted:
            halves.extend(dict(panel=name, **row) for row in compare(restricted, labels)[2])
    export(HERE / "halves.csv", halves)
    for r in overview:
        if r["pool"] == "all":
            print(r["left"], r["right"], *(f"{k}={r[k]}" for k in METRICS))


if __name__ == "__main__":
    main()
