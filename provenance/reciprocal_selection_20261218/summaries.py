"""Readable, model-free summaries of paired draws, both directions, donor choices and row losses."""

from collections import Counter, defaultdict
import csv
from statistics import mean

from experiments.relay_distillation.active_edit_panel import OPS, model_id, read, require, save_once
from experiments.relay_distillation.donor_selection_score import stratum
from experiments.relay_distillation.pilot_panel import WORLDS
from experiments.relay_distillation.reciprocal_selection_panel import (
    ACQUISITION, HERE, METHODS, SENTINEL, TEST, prior,
)
from experiments.relay_distillation.reciprocal_selection_score import measurements, pair_units
from provenance.donor_selection_20261217.donors import parts
from provenance.donor_selection_20261217.summaries import decomposition, export


def historical_pairs():
    """Rescore the preceding study's 224 directions in pairs, keeping its methods and panel separate."""
    groups = defaultdict(Counter)
    with (prior.HERE / "evaluate/directions.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            if r["block"] == prior.SENTINEL:
                continue
            key = (r["table"], r["clause"], *sorted((r["from"], r["to"])))
            groups[r["arm"]][key] += int(r["full"])
    old = read(prior.HERE / "evaluate/result.json")
    require(old["directions"] == 224 and set(groups) == set(old["arms"]), "Unexpected earlier evaluation")
    for arm, pairs in groups.items():
        require(len(pairs) == 112 and sum(pairs.values()) == old["arms"][arm]["full"], arm)
    for m in ("copy", "layerwise_4", *prior.METHODS):
        models = [Counter(v.values()) for k, v in groups.items() if k == m or k.endswith("_"+m)]
        yield dict(method=m, fits=len(models), pairs=112, zero=mean(c[0] for c in models),
                   one=mean(c[1] for c in models), both=mean(c[2] for c in models))


def labels(names):
    for method in ("copy", "layerwise_4", *METHODS):
        group = [k for k in names if k == method or k.endswith("_"+method)]
        if group:
            yield method, group


def averages(counters):
    return {k: mean(c[k] for c in counters) for k in counters[0]}


def pairs_summary(units, names):
    groups = pair_units(units)
    for count in (None, 0, 1, 2):
        pairs = [(a, b) for a, b in groups if count is None or sum(
            u["signal"]["stable_collapse"] for u in (a, b)) == count]
        for method, models in labels(names):
            results = []
            for name in models:
                hits = Counter(sum(u["arms"][name]["category"] == "source" for u in pair) for pair in pairs)
                results.append(dict(zero=hits[0], one=hits[1], both=hits[2], directions=2*hits[2]+hits[1]))
            yield dict(flags="all" if count is None else count, method=method, fits=len(models),
                       pairs=len(pairs), **averages(results))


def movements(units, names):
    groups = defaultdict(list)
    for u in units:
        groups[u["recipient_op"], u["source_op"]].append(u)
    for (i, j), subset in sorted(groups.items()):
        for method, models in labels(names):
            full = [sum(u["arms"][k]["category"] == "source" for u in subset) for k in models]
            yield dict(source=WORLDS[OPS.index(i)], destination=WORLDS[OPS.index(j)], method=method,
                       fits=len(models), n=len(subset), full=mean(full))


def protected_losses(result):
    protected = {tuple(key) for key in result["retention_losses"]}
    lost = [key for key in result["individual_row_losses"] if tuple(key[:4]) in protected]
    require({tuple(key[:4]) for key in lost} == protected, "Lost directions must have a lost row")
    return lost


def draws(units, report):
    fits = read(HERE / "selection.json")["fits"]
    acquisition = read(HERE / "screen/result.json")["selection"]
    traces = read(HERE / "fit/traces.json")
    for name in sorted(fits):
        pool, seed, method = name.split("_")
        sample = acquisition[pool]["draws"][name]
        arm = report["arms"][name]
        exposed = report["sentinel"]["arms"][name]
        donors = Counter()
        for u in units:
            donors.update(parts(u, name))
        require((donors["full"], donors["both"], donors["protected"]) ==
                (arm["full"], arm["target"], arm["retained"]), name)
        require(arm["gain"]-arm["loss"] == arm["full"]-report["arms"]["copy"]["full"], name)
        require(arm["full"] >= 2*arm["pair_full"] and
                arm["full"]-arm["pair_full"] <= report["pairs"], name)
        lost = protected_losses(arm)
        yield dict(pool=pool, seed=seed, method=method, training_directions=len(fits[name]),
                   training_pairs=sample["reverse_pairs"], training_tables=sample["tables"],
                   training_flags=sample["composition"].get("collapse", 0), training_failed=sample["failed"],
                   pre_update_1=traces[name][0]["loss_before"], pre_update_4=traces[name][-1]["loss_before"],
                   directions=arm["n"], pairs=report["pairs"], full=arm["full"], pair_full=arm["pair_full"],
                   tables=report["tables"], table_mean=arm["table_mean"], complete_tables=len(arm["complete_tables"]),
                   gained=arm["gain"], lost=arm["loss"], switch=donors["switch"], stay=donors["stay"],
                   both=arm["target"], i_restored=arm["old"], others=arm["others"], retained=arm["retained"],
                   retention_losses=len(arm["retention_losses"]), row_losses=len(lost),
                   old_row_losses=sum(OPS[r] == i for t, c, i, j, r in lost), on_off=arm["row_losses"]["set2"],
                   strict=arm["criterion"], recurrence_full=exposed["full"], recurrence_target=exposed["target"],
                   recurrence_losses=len(exposed["retention_losses"]), recurrence_on_off=exposed["row_losses"]["set2"])


def damage(report):
    for arm, result in sorted(report["arms"].items()):
        if arm in ("copy", "layerwise_4"):
            continue
        pool, seed, method = arm.split("_")
        for t, c, i, j, r in protected_losses(result):
            yield dict(pool=pool, seed=seed, method=method, table=t, clause=c,
                       source=WORLDS[OPS.index(i)], destination=WORLDS[OPS.index(j)],
                       affected=WORLDS[r], kind="restoration" if i == OPS[r] else "untouched")


def sentinel(units, names):
    for u in units:
        require(u["source_op"] != "set2" and parts(u, "copy")["protected"], "Changed recurrence panel")
        for method, models in labels(names):
            scores = [parts(u, k) for k in models]
            yield dict(table=u["table"], clause=u["clause"], source=WORLDS[OPS.index(u["recipient_op"])],
                       destination=WORLDS[OPS.index(u["source_op"])], method=method, fits=len(models),
                       full=sum(s["full"] for s in scores), target=sum(s["both"] for s in scores),
                       retained=sum(s["protected"] for s in scores),
                       on_off_lost=sum(u["row_hits"][k][2] < 4 for k in models))


def failure(cells):
    """Where the losing method missed, counting a direction in exactly one category."""
    if cells["full"]:
        return None
    if not cells["protected"]:
        return "off_target" if cells["both"] else "mixed"
    if cells["stay"]:
        return "switch"
    return "stay" if cells["switch"] else "both_donors"


def disagreements(units, report):
    """Decompose each paired difference in complete transfers. Only a sole winner contributes."""
    require(all(u["block"] in TEST for u in units), "Only fresh directions enter paired contrasts")
    for pool, data in report["comparison"]["pools"].items():
        for contrast, comparison in data["contrasts"].items():
            if comparison is None:
                continue
            left, right = contrast.split("_vs_")
            counts = defaultdict(Counter)
            for draw in comparison["paired"]:
                names = [model_id(pool, draw["seed"], m) for m in (left, right)]
                total = Counter()
                for u in units:
                    a, b = [failure(parts(u, name)) for name in names]
                    if (a is None) == (b is None):
                        continue
                    side = "gain" if a is None else "loss"
                    ref = parts(u, "copy")
                    initial = "original_success" if ref["full"] else stratum(u)
                    counts[initial, ref["protected"], a or b][side] += 1
                    total[side] += 1
                require(all(total[k] == draw[k] for k in ("gain", "loss")), (pool, contrast, draw["seed"]))
            for (initial, protected, why), count in sorted(counts.items()):
                yield dict(pool=pool, contrast=contrast, draws=len(comparison["paired"]), copy_group=initial,
                           copy_retained=int(protected), missed_by_loser=why, gain=count["gain"], loss=count["loss"],
                           net=count["gain"]-count["loss"])


def contrasts(report):
    for pool, props in report["comparison"]["pools"].items():
        arms = props["methods"]
        if not arms["random"]:
            continue
        for field in ("full", "table_mean", "retention_losses", "pair_full", "on_off"):
            vals = [(arms[m]["row_losses"]["set2"] if field == "on_off" else arms[m][field])
                    for m in ("active", "matched", "within", "random")]
            yield dict(pool=pool, measure=field, **decomposition(*vals))


def budget(report):
    closures = {stage: read(HERE / stage / "closed.json") for stage in ("screen", "fit", "evaluate")}
    counts = {key: [read(HERE / b / "qualification/closed.json") for b in blocks]
              for key, blocks in (("screen", ACQUISITION), ("evaluate", TEST))}
    reports = [*closures.values(), *counts["screen"], *counts["evaluate"]]
    budgets = list(closures["fit"]["budgets"].values())
    fresh = report["directions"] * len(report["arms"]) * 16
    recurrence = report["sentinel"]["directions"] * len(report["sentinel"]["arms"]) * 16
    require(fresh+recurrence == closures["evaluate"]["judgments"], "Unexpected transfer count")
    replay = {k: v["replay_judgments"] for k, v in closures.items()}
    checks = dict(archive_controls=sum(x["calibration_judgments"] for x in reports),
                  intact_replays=replay, native_parity=sum(x["copy_parity_choices"] for x in budgets))
    return dict(intake={k: sum(x["judgments"] for x in v) for k, v in counts.items()},
                transfers=dict(screen=closures["screen"]["judgments"], fresh=fresh, recurrence=recurrence),
                training=dict(fits=len(budgets), updates=sum(x["updates"] for x in budgets),
                              choices=sum(x["training_choices"] for x in budgets),
                              choices_per_fit=sorted({x["training_choices"] for x in budgets})),
                checks=checks, model_updates=sum(x["model_updates"] for x in reports),
                generations=sum(x["generations"] for x in reports))


def summarize():
    export(HERE / "historical_pairs.csv", list(historical_pairs()))
    report = read(HERE / "evaluate/result.json")
    units = measurements("evaluate")
    fresh = [u for u in units if u["block"] in TEST]
    exposed = [u for u in units if u["block"] == SENTINEL]
    names = report["arms"]
    export(HERE / "draws.csv", list(draws(fresh, report)))
    export(HERE / "pairs.csv", list(pairs_summary(fresh, names)))
    export(HERE / "movements.csv", list(movements(fresh, names)))
    export(HERE / "damage.csv", list(damage(report)))
    export(HERE / "recurrence.csv", list(sentinel(exposed, names)))
    export(HERE / "contrasts.csv", list(contrasts(report)))
    export(HERE / "disagreements.csv", list(disagreements(fresh, report)))
    save_once(HERE / "budget.json", budget(report))


if __name__ == "__main__":
    summarize()
