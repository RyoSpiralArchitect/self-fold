"""Secondary paired comparisons computed only after the native evaluation has closed."""

from collections import Counter, defaultdict
import csv
from statistics import mean

from experiments.relay_distillation.active_edit_panel import OPS, model_id, read, require, save_once
from experiments.relay_distillation.donor_selection_score import stratum
from experiments.relay_distillation.reverse_selection_panel import ACQUISITION, HERE, METHODS, TEST
from experiments.relay_distillation.reverse_selection_score import measurements, partition
from experiments.relay_distillation.pilot_panel import WORLDS
from experiments.relay_distillation.reciprocal_selection_score import pair_units
from provenance.donor_selection_20261217.donors import parts
from provenance.donor_selection_20261217.summaries import export
from provenance.double_selection_20261218.summaries import averages, by_replacement, paired_draws
from provenance.reciprocal_selection_20261218.summaries import damage, failure, protected_losses


def labels(names):
    for method in ("copy", *METHODS):
        group = [k for k in names if k == method or k.endswith("_"+method)]
        if group:
            yield method, group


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


def draws(units, report):
    fits = read(HERE / "selection.json")["fits"]
    with (HERE / "acquisition.csv").open(newline="") as stream:
        acquisition = {model_id(r["pool"], r["seed"], r["method"]): r for r in csv.DictReader(stream)}
    traces = read(HERE / "fit/traces.json")
    for name in sorted(fits):
        pool, seed, method = name.split("_")
        sample = acquisition[name]
        arm = report["arms"][name]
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
                   training_pairs=sample["pairs"], training_tables=sample["tables"], menus=sample["menus"],
                   flagged=sample["flagged_directions"], double=sample["two"], stable_one=sample["stable_one"],
                   pre_update_1=traces[name][0]["loss_before"], pre_update_4=traces[name][-1]["loss_before"],
                   directions=arm["n"], pairs=report["pairs"], full=arm["full"], pair_full=arm["pair_full"],
                   tables=report["tables"], table_mean=arm["table_mean"], complete_tables=len(arm["complete_tables"]),
                   gained=arm["gain"], lost=arm["loss"], switch=donors["switch"], stay=donors["stay"],
                   both=arm["target"], i_restored=arm["old"], others=arm["others"], retained=arm["retained"],
                   retention_losses=len(arm["retention_losses"]), row_losses=len(lost),
                   old_row_losses=sum(OPS[r] == i for t, c, i, j, r in lost), on_off=arm["row_losses"]["set2"],
                   strict=arm["criterion"], all_non_target=arm["retained"] == arm["n"])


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


def budget(report):
    closures = {stage: read(HERE / stage / "closed.json") for stage in ("screen", "fit", "evaluate")}
    counts = {key: [read(HERE / b / "qualification/closed.json") for b in blocks]
              for key, blocks in (("screen", ACQUISITION), ("evaluate", TEST))}
    reports = [*closures.values(), *counts["screen"], *counts["evaluate"]]
    budgets = list(closures["fit"]["budgets"].values())
    fresh = report["directions"] * len(report["arms"]) * 16
    known = report["known"]["directions"] * len(report["arms"]) * 16
    require(known == 32 * len(report["arms"]) and fresh+known == closures["evaluate"]["judgments"],
            "Unexpected transfer count")
    replay = {k: v["replay_judgments"] for k, v in closures.items()}
    checks = dict(archive_controls=sum(x["calibration_judgments"] for x in reports),
                  intact_replays=replay, native_parity=sum(x["copy_parity_choices"] for x in budgets))
    return dict(intake={k: sum(x["judgments"] for x in v) for k, v in counts.items()},
                transfers=dict(screen=closures["screen"]["judgments"], fresh=fresh, known=known),
                training=dict(fits=len(budgets), updates=sum(x["updates"] for x in budgets),
                              choices=sum(x["training_choices"] for x in budgets),
                              choices_per_fit=sorted({x["training_choices"] for x in budgets})),
                checks=checks, model_updates=sum(x["model_updates"] for x in reports),
                generations=sum(x["generations"] for x in reports))


def sensitivity(report):
    for pool, data in report["comparison"]["pools"].items():
        for key, c in data["contrasts"].items():
            if c is None:
                continue
            seeds = [r["seed"] for r in c["paired"]]
            for metric in ("full", "table_mean", "pair_full", "retention_losses"):
                def half(name):
                    part = report["halves"][name]["comparison"]["pools"][pool]["contrasts"][key]
                    return part["differences"][metric] if part else None
                omit = [mean(q[metric] for q in c["paired"] if q["seed"] != seed) for seed in seeds]
                nouns = list(c["omit_menu_table_delta"].values()) if metric == "table_mean" else []
                yield dict(pool=pool, contrast=key, metric=metric, overall=c["differences"][metric],
                           coast=half("coast"), ridge=half("ridge"),
                           omit_seed_min=min(omit), omit_seed_max=max(omit),
                           omit_name_min=min(nouns, default=None), omit_name_max=max(nouns, default=None))


def per_pair(units, names):
    """Count both directions and compare switches, stays and non-target protection by initial flags."""
    groups = pair_units(units)
    for a, b in groups:
        for method, models in labels(names):
            totals = Counter()
            both = 0
            for k in models:
                x, y = parts(a, k), parts(b, k)
                both += x["full"] and y["full"]
                totals.update(x)
                totals.update(y)
            i, j = sorted((a["recipient_op"], a["source_op"]))
            yield dict(table=a["table"], clause=a["clause"], low=WORLDS[OPS.index(i)], high=WORLDS[OPS.index(j)],
                       flags=sum(u["signal"]["stable_collapse"] for u in (a, b)), method=method, fits=len(models),
                       pair_full=both, **totals)


def single_flag_pairs(units, names):
    """Trace both decisions within each one-flag pair, keeping each draw and its control separate."""
    buckets = defaultdict(list)
    for pair in pair_units(units):
        marked = [u for u in pair if u["signal"]["stable_collapse"]]
        if len(marked) == 1:
            failed, = marked
            other, = [u for u in pair if u is not failed]
            buckets[bool(parts(other, "copy")["full"])].append((failed, other))
    for arm in sorted(names):
        for initially_correct, pairs in sorted(buckets.items()):
            counts = Counter()
            for failed, other in pairs:
                a, b = parts(failed, arm), parts(other, arm)
                base = parts(failed, "copy")
                require(not base["full"] and base["switch"] + base["stay"] == 1, "Flagged copy")
                counts.update(dict(flag_switch=a["switch"], flag_stay=a["stay"], flag_full=a["full"],
                                   flag_new_switch=a["switch"] and not base["switch"],
                                   flag_protected=a["protected"], reverse_full=b["full"],
                                   reverse_switch=b["switch"], reverse_stay=b["stay"],
                                   reverse_protected=b["protected"], both_full=a["full"] and b["full"],
                                   flag_only=a["full"] and not b["full"], reverse_only=b["full"] and not a["full"],
                                   neither_full=not (a["full"] or b["full"])))
            require(sum(counts[k] for k in ("both_full", "flag_only", "reverse_only", "neither_full")) == len(pairs),
                    "Missing outcome for a one-flag pair")
            yield dict(arm=arm, method=arm.split("_")[-1], initial_reverse_full=int(initially_correct),
                       pairs=len(pairs), **{k: int(v) for k, v in counts.items()})


def summarize():
    report = read(HERE / "evaluate/result.json")
    units, _ = partition(measurements("evaluate"))
    names = report["arms"]
    paired = list(paired_draws(report))
    export(HERE / "draws.csv", list(draws(units, report)))
    export(HERE / "paired.csv", paired)
    export(HERE / "sensitivity.csv", list(sensitivity(report)))
    export(HERE / "by_replacement.csv", list(by_replacement(paired)))
    export(HERE / "pairs.csv", list(pairs_summary(units, names)))
    export(HERE / "by_pair.csv", list(per_pair(units, names)))
    export(HERE / "movements.csv", list(movements(units, names)))
    export(HERE / "one_flag.csv", list(single_flag_pairs(units, names)))
    export(HERE / "damage.csv", list(damage(report)))
    export(HERE / "disagreements.csv", list(disagreements(units, report)))
    save_once(HERE / "budget.json", budget(report))


if __name__ == "__main__":
    summarize()
