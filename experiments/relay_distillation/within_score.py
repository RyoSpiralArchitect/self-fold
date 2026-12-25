"""Evaluate the sealed within-pool comparison and separate selection from further learning."""

from collections import Counter
from fractions import Fraction as F
from statistics import mean

from experiments.relay_distillation import within_evidence as evidence
from experiments.relay_distillation.active_edit_panel import file_hash
from experiments.relay_distillation.active_edit_score import coverage, passes
from experiments.relay_distillation.allocation_choice import checkpoint
from experiments.relay_distillation.allocation_score import (
    METRICS, delta, events, metric, passes_gate, protected, relations, serialize,
)
from experiments.relay_distillation.within_panel import (
    HERE, MEASURE, PANELS, SIDES, SEEDS, TRAIN, collect, fit_id, require, save_once,
)

CONTROLS = ("early6", "left6", "right6", "blind6", "blind8")
EARLY_CONTROLS = ("blind6", "mix1_6", "blind8")
CONTRASTS = (
    *(("late6", b) for b in CONTROLS),
    *(("early6", b) for b in EARLY_CONTROLS),
    ("late6", "mix2_6"), ("late2", "left2"), ("late2", "right2"),
    ("blind8", "blind6"), ("late2", "early2"), ("late2", "blind2"), ("early2", "blind2"),
    ("late2", "mix2_2"), ("early2", "mix1_2"), ("early1", "blind1"), ("early1", "mix1_1"),
    ("fixed2_6", "fixed1_6"), ("fixed2_6", "blind6"), ("fixed2_6", "blind8"),
)
GROWTH = (("late", "early"), ("late", "blind"), ("early", "blind"),
          ("late", "mix2_"), ("early", "mix1_"), ("late", "left"), ("late", "right"))


def probability(names):
    require(names and len(set(names)) == len(names) and set(names) <= set(SIDES), "Invalid tie set")
    return {p: F(int(p in names), len(names)) for p in SIDES}


def profile(probs):
    return {p: mean(v[p] for v in probs.values()) for p in SIDES}


def minima(records, seeds):
    result = {}
    for seed in seeds:
        record = records[str(seed)]
        require(record["winner"] in record["tied"] and record["fit"] == fit_id(record["winner"], seed),
                "Invalid fixed realization")
        scores = record["alerts"]
        require(set(scores) == set(SIDES) and
                set(record["tied"]) == {p for p, count in scores.items() if count == min(scores.values())},
                "Expected every minimum, and only minima")
        result[seed] = probability(record["tied"])
    return result


def policies(early, late, seeds):
    """The mix control preserves the marginal frequency of each shuffled side."""
    require(seeds and len(seeds) == len(set(seeds)) and set(seeds) <= set(SEEDS), "Invalid seed subset")
    a, b = minima(early, seeds), minima(late, seeds)
    mix1, mix2, blind = profile(a), profile(b), probability(tuple(SIDES))
    for seed in seeds:
        yield seed, {
            **{p+str(k): (k, probability([p])) for p in SIDES for k in (2, 6)},
            "early6": (6, a[seed]), "late6": (6, b[seed]), "blind6": (6, blind),
            "mix1_6": (6, mix1), "mix2_6": (6, mix2), "blind8": (8, blind),
            "early2": (2, a[seed]), "late2": (2, b[seed]), "blind2": (2, blind),
            "mix1_2": (2, mix1), "mix2_2": (2, mix2),
            "early1": (1, a[seed]), "blind1": (1, blind), "mix1_1": (1, mix1),
            "fixed1_6": (6, probability([early[str(seed)]["winner"]])),
            "fixed2_6": (6, probability([late[str(seed)]["winner"]])),
        }


def compare(metrics, early, late, seeds=SEEDS):
    paired = {}
    for seed, rule in policies(early, late, seeds):
        scores = {}
        for label, (step, probs) in rule.items():
            require(sum(probs.values()) == 1, "Invalid selection probabilities")
            scores[label] = {k: sum(prob * metrics[checkpoint(fit_id(side, seed), step)][k]
                                     for side, prob in probs.items()) for k in METRICS}
        paired[str(seed)] = scores
    means = {rule: {k: mean(v[rule][k] for v in paired.values()) for k in METRICS}
             for rule in next(iter(paired.values()))}
    results = {}
    for arm, control in CONTRASTS:
        diff = delta(means[arm], means[control])
        values = {s: delta(v[arm], v[control]) for s, v in paired.items()}
        results[f"{arm}-{control}"] = dict(
            mean=diff, criterion=passes_gate(diff), differences=values,
            wins=sum(d["full"] > 0 for d in values.values()),
            ties=sum(d["full"] == 0 for d in values.values()),
            losses=sum(d["full"] < 0 for d in values.values()))
    for arm in ("late6", "early6"):
        require(delta(results[arm+"-blind6"]["mean"], results["blind8-blind6"]["mean"])
                == results[arm+"-blind8"]["mean"], "Selection and continuation do not reconcile")

    def verdict(arm, controls):
        tests = {c: results[f"{arm}-{c}"]["criterion"] for c in controls}
        focus = "selection" if tests["blind8"] else (
            "concentration" if passes_gate(delta(means["blind8"], means[arm])) else
            "tie" if means[arm] == means["blind8"] else "tradeoff")
        return dict(controls=tests, joint=all(tests.values()), against_focus=focus)

    # Decompose the lead at six into the pre-continuation lead and subsequent growth.
    growth = {}
    for a, b in GROWTH:
        lead = results[f"{a}6-{b}6"]
        start = results[f"{a}2-{b}2"]
        changes = {s: delta(lead["differences"][s], start["differences"][s]) for s in paired}
        change = delta(lead["mean"], start["mean"])
        require(change == {k: mean(v[k] for v in changes.values()) for k in METRICS}, "Growth differs")
        growth[f"{a}6-{b}6"] = dict(mean=change, differences=changes)

    return dict(means=means, paired=paired, contrasts=results, primary=verdict("late6", CONTROLS),
                early_control=verdict("early6", EARLY_CONTROLS), growth=growth)


def transitions(units, seed):
    """What changes on the exact same support after both candidates reach step two?"""
    counts = {p: Counter() for p in SIDES}
    for u in units:
        def key(p, n):
            return checkpoint(fit_id(p, seed), n)

        start = {p: passes(u, key(p, 2)) for p in SIDES}
        common_risk = protected(u, "copy") and all(protected(u, key(p, 2)) for p in SIDES)
        for p in SIDES:
            later = passes(u, key(p, 6))
            counts[p].update(
                both_failed=int(not any(start.values())), repaired=int(not any(start.values()) and later),
                both_passed=int(all(start.values())), spoiled=int(all(start.values()) and not later),
                separate=int(sum(start.values()) == 1), separate_end=int(sum(start.values()) == 1 and later),
                risk=int(common_risk), fresh=int(common_risk and not protected(u, key(p, 6))),
                fixes=int(not start[p] and later), regressions=int(start[p] and not later),
                start=int(start[p]), end=int(later), gain=int(later)-int(start[p]),
            )
    for v in counts.values():
        require(v["both_failed"] + v["both_passed"] + v["separate"] == len(units) and
                v["gain"] == v["fixes"] - v["regressions"] == v["end"] - v["start"] and
                v["end"] == v["repaired"] + v["both_passed"] - v["spoiled"] + v["separate_end"],
                "Mismatched denominators")
    return counts


def future(units, early, late, result):
    paired = {}
    for seed, rules in policies(early, late, SEEDS):
        counts = transitions(units, seed)
        keys = counts[SIDES[0]].keys()
        paired[str(seed)] = {
            label: {k: sum(prob * counts[p][k] for p, prob in probs.items()) for k in keys}
            for label, (step, probs) in rules.items() if step == 6}
        for label, v in paired[str(seed)].items():
            require(v["end"] == result["paired"][str(seed)][label]["full"], "Forecast and endpoint differ")
    totals = {arm: {k: sum(d[arm][k] for d in paired.values()) for k in keys}
              for arm in next(iter(paired.values()))}
    a, b = totals["late6"], totals["blind6"]
    require(a["gain"]-b["gain"] == len(SEEDS)*result["growth"]["late6-blind6"]["mean"]["full"],
            "Endpoint decomposition failed")
    support = min(a[k] for k in ("both_failed", "both_passed", "risk"))
    verdict = (a["repaired"] > b["repaired"] and a["spoiled"] <= b["spoiled"] and a["fresh"] <= b["fresh"]
               and a["gain"] > b["gain"]) if support else None
    return dict(paired=paired, totals=totals, matched_forecast=verdict)


def budget():
    proofs = {stage: evidence.receipt(stage) for stage in (*TRAIN, *MEASURE)}
    stages = {stage: len(banks)*3072 for stage, banks in PANELS.items()}
    chunks = [b for stage in TRAIN for b in proofs[stage]["budgets"].values()]
    updates = sum(b["updates"] for b in chunks)
    require(updates == 192 and len(chunks) == 84, "Changed total budget")
    return dict(qualification=stages, training_updates=updates, updates_per_draw=8, training_per_draw=1536,
                training_choices=sum(b["training_choices"] for b in chunks),
                copy_parity=sum(b["copy_parity_choices"] for b in chunks),
                transfers={k: proofs[k]["judgments"] for k in MEASURE},
                replays={k: p["replay_judgments"] for k, p in proofs.items()},
                calibration=(sum(map(len, PANELS.values())) + len(proofs))*8,
                inspection_per_rule_per_draw=32*evidence.decision("look1")["directions"],
                frozen_parameter_updates=0, generations=0)


def coverage_by_block(blocks):
    units, cases, _ = collect(blocks)
    return dict(**coverage(blocks, HERE), directions=len(units), eligible_tables=len({u["table"] for u in units}),
                layout=dict(Counter(str(cases[u["donor_ids"][0], 0]["mask"]) for u in units)),
                clause=dict(Counter(str(u["clause"]) for u in units)),
                destination=dict(Counter(u["source_op"] for u in units)))


def score():
    early, late = (evidence.decision(k)["choices"] for k in ("look1", "look2"))
    units = evidence.measurements("evaluate")
    labels = sorted(set(evidence.gains("evaluate")) - {"copy"})
    require(len(labels) == 96, "Missing scored fits")
    risk = sum(protected(u, "copy") for u in units)
    support = {k: coverage_by_block(blocks) for k, blocks in PANELS.items()}
    common = dict(evaluation_sha256=file_hash(HERE / "evaluate/closed.json"),
                  coverage=support, initially_protected=risk, budget=budget())
    if not units or not risk:
        return dict(**common, primary=None, reason="insufficient support")
    metrics = {label: metric(units, label) for label in labels}
    result = compare(metrics, early, late)
    omissions = {}
    for seed in SEEDS:
        sub = compare(metrics, early, late, [s for s in SEEDS if s != seed])
        omissions[str(seed)] = dict(primary=sub["primary"], deltas={
            b: sub["contrasts"][f"late6-{b}"]["mean"] for b in CONTROLS})
    return serialize(dict(**common, **result, copy=metric(units, "copy"), candidates=metrics,
                          omissions=omissions, future=future(units, early, late, result), events=events(units, labels),
                          audit=relations(HERE / "evaluate", units, labels)))


if __name__ == "__main__":
    result = score()
    save_once(HERE / "result.json", result)
    print(result["primary"])
    for k, v in result.get("means", {}).items():
        print(k, {name: round(float(F(x)), 5) for name, x in v.items()})
