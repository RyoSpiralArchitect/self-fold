"""Separate later performance from subsequent changes on the very same Field moves."""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from statistics import mean

from experiments.relay_distillation.timing_score import policies
from provenance.six_updates_20261222.depth import read_csv
from .audit import HERE, POOLS, SEEDS, check, read
from .tables import export

PREDICTORS = ("early6", "late6", "blind6", "mix1_6", "mix2_6")
PAIRS = (("late6", "early6"), ("late6", "blind6"), ("late6", "mix2_6"),
         ("early6", "blind6"), ("early6", "mix1_6"))


def transition(base, start, end, other):
    """Align the at-risk sets within a draw, before either continuation."""
    ok = start["full"]
    later = end["full"]
    equal = ok == other["full"]
    safe = base["kept"] and start["kept"] and other["kept"]
    return dict(start=ok, end=later, gain=later-ok, fixes=(1-ok)*later, regressions=ok*(1-later),
                both_failed=(1-ok)*equal, repaired_both_failed=(1-ok)*equal*later,
                both_passed=ok*equal, spoiled_both_passed=ok*equal*(1-later),
                already_separate=(not equal), resolved_on_separate=(not equal)*later,
                at_risk=safe, fresh_losses=safe*(1-end["kept"]),
                held_at_two=start["kept"], lost_after_two=start["kept"]*(1-end["kept"]),
                recovered_by_six=(1-start["kept"])*end["kept"])


def load():
    bank = defaultdict(dict)
    for row in read_csv(HERE / "directions.csv"):
        key, model = row["direction"], row["fit"]
        check(model not in bank[key], key)
        bank[key][model] = {k: int(row[k]) for k in ("full", "kept")}
    check(all(len(x) == 97 and "copy" in x for x in bank.values()), "Missing fit")
    return bank


def per_fit(bank, seed):
    counts = {}
    for pool, other in (POOLS, POOLS[::-1]):
        model = f"{pool}_{seed}_uniform"
        alt = f"{other}_{seed}_uniform"
        v = Counter()
        for row in bank.values():
            v.update(transition(row["copy"], row[f"{model}_s2"], row[f"{model}_s6"], row[f"{alt}_s2"]))
        check(v["end"] == v["start"] + v["fixes"] - v["regressions"] ==
              v["repaired_both_failed"] + v["both_passed"] - v["spoiled_both_passed"] +
              v["resolved_on_separate"], "Full decomposition")
        check(v["both_failed"] + v["both_passed"] + v["already_separate"] == len(bank), seed)
        counts[pool] = v
    for name in ("at_risk", "both_failed", "both_passed", "already_separate"):
        check(len({x[name] for x in counts.values()}) == 1, name)
    return counts


def classify(a, b):
    """Both arguments are probability distributions over the same two fits."""
    if a == b:
        return "both_tied" if max(a.values()) < 1 else "same_unique"
    if max(a.values()) < 1:
        return "tie_resolved"
    if max(b.values()) < 1:
        return "tie_created"
    return "reversal"


def summarize(bank, result, early, late):
    candidates, draws, margins = [], [], []
    for seed, rules in policies(early, late, SEEDS):
        counts = per_fit(bank, seed)
        kind = classify(rules["early6"][1], rules["late6"][1])
        for p in POOLS:
            model = f"{p}_{seed}_uniform"
            v = counts[p]
            check(v["start"] == result["candidates"][model+"_s2"]["full"] and
                  v["end"] == result["candidates"][model+"_s6"]["full"], model)
            candidates.append(dict(seed=seed, change=kind, pool=p,
                                   flags1=early[str(seed)]["alerts"][p], flags2=late[str(seed)]["alerts"][p],
                                   weight1=rules["early6"][1][p], weight2=rules["late6"][1][p], **v))
        group = {}
        for rule in PREDICTORS:
            _, probs = rules[rule]
            v = {k: sum(probs[p]*counts[p][k] for p in POOLS) for k in counts[POOLS[0]]}
            check(v["end"] == Q(result["paired"][str(seed)][rule]["full"]), rule)
            group[rule] = v
            draws.append(dict(seed=seed, rule=rule, **v))
        for a, b in PAIRS:
            name = a+"-"+b
            v = {k: group[a][k] - group[b][k] for k in group[a]}
            check(v["gain"] == Q(result["growth"][name]["differences"][str(seed)]["full"]), name)
            margins.append(dict(seed=seed, change=kind, contrast=name, **v))
    return candidates, draws, margins


def aggregate(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    for name, records in groups.items():
        check(len(records) == len(SEEDS), name)
        values = {k: mean(v[k] for v in records) for k in records[0] if k not in (key, "seed", "change")}
        yield {key: name, **values}


def outcomes(candidates):
    """Within a draw, compare the unique minimum to its counterpart, keeping ties separate."""
    for look in (1, 2):
        groups = defaultdict(list)
        for row in candidates:
            groups[row["seed"]].append(row)
        for name in ("start", "end", "gain", "fresh_losses", "repaired_both_failed", "spoiled_both_passed"):
            counts = Counter()
            for a, b in groups.values():
                flag_gap = b[f"flags{look}"] - a[f"flags{look}"]
                advantage = (a[name] - b[name]) * (-1 if name in ("fresh_losses", "spoiled_both_passed") else 1)
                if flag_gap == 0:
                    counts["no_pick"] += 1
                elif advantage == 0:
                    counts["outcome_tied"] += 1
                else:
                    counts["correct" if advantage*flag_gap > 0 else "wrong"] += 1
            yield dict(step=look, metric=name,
                       **{k: counts[k] for k in ("correct", "outcome_tied", "wrong", "no_pick")})


if __name__ == "__main__":
    plans = [read(HERE / f"look{k}/decision.json")["choices"] for k in (1, 2)]
    candidates, rows, margins = summarize(load(), read(HERE / "result.json"), *plans)
    export("future_by_fit", candidates)
    export("future_by_draw", rows)
    export("future_differences", margins)
    export("future_means", aggregate(rows, "rule"))
    export("future_contrasts", aggregate(margins, "contrast"))
    checks = list(outcomes(candidates))
    export("prediction", checks)
    for row in checks:
        print(row)
