"""Paired forecasts, subgroup contrasts and attainable bounds. No updates or selection changes."""

from collections import Counter
from fractions import Fraction as Q
from itertools import product
from statistics import mean

from experiments.relay_distillation.within_score import (
    CONTROLS, METRICS, delta, passes_gate, serialize,
)
from experiments.relay_distillation.within_panel import PLAN, SEEDS, SIDES, save_once, fit_id
from .audit import HERE, check, read
from .tables import export

SUBSETS = {
    "all": SEEDS,
    **{p: tuple(n for n, (pool, _) in PLAN.items() if p == pool) for p in ("cedar", "birch")},
    "common_layouts": tuple(n for n, (_, template) in PLAN.items() if template in ("AAB", "ABB")),
    "cedar_on_off": tuple(n for n, (_, template) in PLAN.items() if "C" in template),
    "birch_BBB": tuple(n for n, (_, template) in PLAN.items() if template == "BBB"),
}
FORWARD = ("start", "end", "gain", "repaired", "spoiled", "fresh")
SMALLER = ("spoiled", "fresh")


def outputs(result, seed):
    return result["future"]["paired"][str(seed)]


def prediction(result, plans):
    for group, seeds in SUBSETS.items():
        for step, decisions in plans.items():
            for value in FORWARD:
                stats = Counter()
                for seed in seeds:
                    choice = decisions[str(seed)]
                    if len(choice["tied"]) == 2:
                        stats["no_choice"] += 1
                        continue
                    a, b = choice["ranking"]
                    data = outputs(result, seed)
                    gap = Q(data[a+"6"][value]) - Q(data[b+"6"][value])
                    if value in SMALLER:
                        gap = -gap
                    stats["win" if gap > 0 else "loss" if gap < 0 else "outcome_tie"] += 1
                check(sum(stats.values()) == len(seeds), group)
                yield dict(group=group, step=step, metric=value, draws=len(seeds),
                           **{k: stats[k] for k in ("win", "loss", "outcome_tie", "no_choice")})


def forecast_totals(result, seeds, method):
    return {k: sum(Q(outputs(result, s)[method][k]) for s in seeds)
            for k in outputs(result, seeds[0])[method]}


def matched(late, blind):
    for k in ("both_failed", "both_passed", "risk", "separate"):
        check(late[k] == blind[k], k)
    if not all(late[k] > 0 for k in ("both_failed", "both_passed", "risk")):
        return None
    return (late["repaired"] > blind["repaired"] and late["gain"] > blind["gain"]
            and late["spoiled"] <= blind["spoiled"] and late["fresh"] <= blind["fresh"])


def group_rows(result):
    for group, seeds in SUBSETS.items():
        control = forecast_totals(result, seeds, "blind6")
        selected = forecast_totals(result, seeds, "late6")
        for arm in ("late6", *CONTROLS):
            data = [result["paired"][str(s)][arm] for s in seeds]
            out = {k: mean(Q(row[k]) for row in data) for k in METRICS}
            yield dict(group=group, draws=len(seeds), rule=arm, **out)
        if group == "all":
            check(matched(selected, control) == result["future"]["matched_forecast"], "forecast")
            for k in selected:
                check(selected[k] == Q(result["future"]["totals"]["late6"][k]), k)


def future_rows(result):
    for group, seeds in SUBSETS.items():
        blind = forecast_totals(result, seeds, "blind6")
        for arm in ("left6", "right6", "blind6", "early6", "late6"):
            x = forecast_totals(result, seeds, arm)
            check(x["end"] == x["start"]+x["gain"] == x["start"]+x["fixes"]-x["regressions"], arm)
            yield dict(group=group, draws=len(seeds), rule=arm, **x,
                       vs_blind=matched(x, blind) if arm != "blind6" else None)


def counterfactual_bounds(result, plans):
    """Enumerate all whole-fit decisions while holding the registered controls fixed."""
    sides = {seed: {s: result["paired"][str(seed)][s+"6"] for s in SIDES} for seed in SEEDS}
    scores = {(seed, side): {k: Q(row[k]) for k in METRICS}
              for seed, pair in sides.items() for side, row in pair.items()}
    for (n, side), row in scores.items():
        registered = result["candidates"][fit_id(side, n)+"_s6"]
        check(all(Q(registered[k]) == v for k, v in row.items()), "raw endpoints")
    controls = {c: {k: Q(result["means"][c][k]) for k in METRICS} for c in CONTROLS}
    blind = forecast_totals(result, SEEDS, "blind6")
    paths = {(n, side): {k: Q(v) for k, v in outputs(result, n)[side+"6"].items()}
             for n in SEEDS for side in SIDES}
    options = tuple(plans[2][str(s)]["tied"] for s in SEEDS)
    counts, ceilings = Counter(), {}
    for pick in product(SIDES, repeat=len(SEEDS)):
        assignment = list(zip(SEEDS, pick, strict=True))
        score = {k: mean(scores[x][k] for x in assignment) for k in METRICS}
        forecast = {k: sum(paths[x][k] for x in assignment) for k in blind}
        checks = {k: passes_gate(delta(score, row)) for k, row in controls.items()}
        transfer = all(checks.values())
        prediction = matched(forecast, blind)
        group = ["any"]
        if all(side in opt for opt, side in zip(options, pick, strict=True)):
            group.append("allowed_by_late_ties")
        for condition in group:
            for label, meets in {"total": True, **checks, "budget": transfer,
                                 "forecast": prediction, "both": prediction and transfer}.items():
                key = condition+"_"+label
                counts[key] += int(bool(meets))
                if meets:
                    ceilings[key] = max(ceilings.get(key, 0), score["full"])
    check(counts["any_total"] == 2**len(SEEDS) and
          counts["allowed_by_late_ties_total"] == 2**sum(len(x) == 2 for x in options), "assignment count")
    return dict(counts=dict(counts), max_complete=ceilings,
                forecast_supported=matched(blind, blind) is not None)


def main():
    result = read(HERE / "result.json")
    plans = {n: read(HERE / f"look{n}/decision.json")["choices"] for n in (1, 2)}
    export("future_by_draw", (dict(seed=n, pool=PLAN[n][0], template=PLAN[n][1], rule=k, **values)
                              for n in SEEDS for k, values in outputs(result, n).items()))
    export("forecast_totals", future_rows(result))
    export("group_means", group_rows(result))
    export("prediction", prediction(result, plans))
    bounds = counterfactual_bounds(result, plans)
    save_once(HERE / "bounds.json", serialize(bounds))
    print(bounds["counts"])


if __name__ == "__main__":
    main()
