"""One row per draw, training-set composition, movement contrasts and judgment accounting."""

import argparse
from collections import Counter
import csv
from io import StringIO
from math import isclose
from pathlib import Path
from statistics import mean

from experiments.relay_distillation.active_edit_panel import model_id, read, require, save_once
from experiments.relay_distillation.donor_selection_panel import (
    ACQUISITION, HERE, METHODS, POOLS, SEEDS, SENTINEL, TEST,
)


def export(path: Path, records):
    if not records:
        return
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    data = stream.getvalue().encode()
    if path.exists():
        require(path.read_bytes() == data, f"Unexpected changes to {path}")
    else:
        path.write_bytes(data)


def acquisition():
    draws = read(HERE / "selection.json")["fits"]
    acquisition = read(HERE / "screen/result.json")["selection"]
    for p in POOLS:
        for method in METHODS:
            labels = [model_id(p, s, method) for s in SEEDS if model_id(p, s, method) in draws]
            if not labels:
                continue
            entries = [acquisition[p]["draws"][name] for name in labels]
            yield dict(pool=p, method=method, draws=len(labels), slots=sum(e["directions"] for e in entries),
                       distinct_directions=len({u for name in labels for u in draws[name]}),
                       distinct_draws=len({tuple(draws[name]) for name in labels}),
                       failed=sum(e["failed"] for e in entries), mean_tables=mean(e["tables"] for e in entries),
                       **{k: sum(e["composition"].get(k, 0) for e in entries)
                          for k in ("collapse", "flip", "tie", "split_only", "consistent")},
                       **{k: sum(e["by_target"].get(k, 0) for e in entries)
                          for k in ("set0", "set1", "set2", "set3")})


def all_draws(test):
    selected = read(HERE / "selection.json")["fits"]
    screening = read(HERE / "screen/result.json")["selection"]
    traces = read(HERE / "fit/traces.json")
    for name, ids in sorted(selected.items()):
        p, seed, method = name.split("_")
        sample = screening[p]["draws"][name]
        arm = test["arms"][name]
        ref = test["arms"][model_id(p, seed, "random")]
        sentinel = test["sentinel"]["arms"][name]
        yield dict(pool=p, seed=seed, method=method, chosen=len(ids), selected_tables=sample["tables"],
                   selected_collapses=sample["composition"].get("collapse", 0), selected_failures=sample["failed"],
                   pre_update_1=traces[name][0]["loss_before"], pre_update_4=traces[name][3]["loss_before"],
                   directions=test["directions"], tables=test["tables"], full=arm["full"],
                   gained=arm["gain"], lost=arm["loss"], complete_tables=len(arm["complete_tables"]),
                   table_mean=arm["table_mean"], i_restored=arm["old"], j_default=arm["target"],
                   both_untouched=arm["others"], retained=arm["retained"],
                   retention_losses=len(arm["retention_losses"]), row_losses=len(arm["individual_row_losses"]),
                   passes_copy_criterion=arm["criterion"], full_minus_random=arm["full"]-ref["full"],
                   table_minus_random=arm["table_mean"]-ref["table_mean"] if arm["n"] else None,
                   losses_minus_random=len(arm["retention_losses"])-len(ref["retention_losses"]),
                   boards_full=sentinel["full"], boards_losses=len(sentinel["retention_losses"]))


def decomposition(a, b, c, d):
    rank = ((a-b)+(c-d))/2
    mix = ((a-c)+(b-d))/2
    require(isclose(a-d, rank+mix, abs_tol=1e-12), "Decomposition does not sum to observed difference")
    return dict(total=a-d, ranking=rank, quotas=mix, interaction=(a-b)-(c-d))


def quota_contrasts(test):
    for p, results in test["comparison"]["pools"].items():
        arms = results["methods"]
        if not arms["random"]:
            continue
        for field in ("full", "table_mean", "retention_losses"):
            values = [arms[m][field] for m in ("collapse", "matched", "within", "random")]
            yield dict(pool=p, measure=field, **decomposition(*values))


def damage(test):
    totals = Counter()
    for arm, result in test["arms"].items():
        if arm in ("copy", "layerwise_4"):
            continue
        loss_set = {tuple(key) for key in result["retention_losses"]}
        for t, c, i, j, row in result["individual_row_losses"]:
            kind = "old" if i == f"set{row}" else "untouched"
            totals[t, c, i, j, row, kind, (t, c, i, j) in loss_set, arm.split("_")[-1]] += 1
    for (table, clause, i, j, row, kind, loss, method), n in totals.most_common():
        yield dict(table=table, clause=clause, source=i, destination=j, affected_row=row, kind=kind,
                   new_three_row_loss=loss, method=method, occurrences=n)


def budget(test):
    stages = ("screen", "fit", "evaluate")
    closures = {stage: read(HERE / stage / "closed.json") for stage in stages}
    counts = {key: [read(HERE / block / "qualification/closed.json") for block in blocks]
              for key, blocks in (("screen", ACQUISITION), ("evaluate", TEST))}
    reports = [*closures.values(), *counts["screen"], *counts["evaluate"]]
    budgets = list(closures["fit"]["budgets"].values())
    fresh = test["directions"] * len(test["arms"]) * 16
    sentinel = test["sentinel"]["directions"] * len(test["sentinel"]["arms"]) * 16
    require(fresh+sentinel == closures["evaluate"]["judgments"], "Unexpected transfer count")
    replay = {k: v["replay_judgments"] for k, v in closures.items()}
    checks = dict(archive_controls=sum(x["calibration_judgments"] for x in reports),
                  intact_replays=replay, native_parity=sum(x["copy_parity_choices"] for x in budgets))
    return dict(intake={k: sum(x["judgments"] for x in v) for k, v in counts.items()},
                transfers=dict(screen=closures["screen"]["judgments"], fresh=fresh, **{SENTINEL: sentinel}),
                training=dict(fits=len(budgets), updates=sum(x["updates"] for x in budgets),
                              choices=sum(x["training_choices"] for x in budgets),
                              choices_per_fit=sorted({x["training_choices"] for x in budgets})),
                checks=checks, model_updates=sum(x["model_updates"] for x in reports),
                generations=sum(x["generations"] for x in reports))


def summarize(stage):
    export(HERE / "acquisition.csv", list(acquisition()))
    if stage == "evaluate":
        test = read(HERE / "evaluate/result.json")
        export(HERE / "draws.csv", list(all_draws(test)))
        export(HERE / "contrasts.csv", list(quota_contrasts(test)))
        export(HERE / "row_losses.csv", list(damage(test)))
        save_once(HERE / "budget.json", budget(test))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("screen", "evaluate"))
    summarize(cli.parse_args().stage)
