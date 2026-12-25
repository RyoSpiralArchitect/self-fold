"""Evaluate the sealed first-step choice and its eight-update controls."""

from collections import Counter
from fractions import Fraction as F
from statistics import mean

from experiments.relay_distillation import eight_evidence as evidence
from experiments.relay_distillation.active_edit_panel import file_hash
from experiments.relay_distillation.active_edit_score import coverage
from experiments.relay_distillation.allocation_choice import checkpoint
from experiments.relay_distillation.allocation_score import (
    METRICS, delta, events, metric, passes_gate, probability, protected, relations, serialize,
)
from experiments.relay_distillation.eight_panel import (
    HERE, MEASURE, PANELS, POOLS, SEEDS, TRAIN, collect, fit_id, require, save_once,
)

CONTROLS = ("blind6", "tie_mix6", "blind8")
FIXED_CONTROLS = ("blind6", "mix6", "blind8")
CONTRASTS = (
    *(("tie6", b) for b in CONTROLS),
    *(("selected6", b) for b in FIXED_CONTROLS),
    ("blind8", "blind6"), ("blind6", "blind4"),
    ("tie6", "tie4"), ("tie4", "blind4"), ("tie4", "blind6"),
    ("selected6", "tie6"),
)


def profile(probs):
    return {p: mean(v[p] for v in probs.values()) for p in POOLS}


def policies(choices, seeds):
    """Match the marginal pool frequencies while breaking their association with the seed."""
    require(seeds and len(seeds) == len(set(seeds)) and set(seeds) <= set(SEEDS), "Invalid seed subset")
    single, tied = {}, {}
    for seed in seeds:
        record = choices[str(seed)]
        require(record["winner"] in record["tied"] and len(set(record["tied"])) == len(record["tied"])
                and record["fit"] == fit_id(record["winner"], seed), "Invalid first-step decision")
        minimum = min(record["alerts"].values())
        require(set(record["alerts"]) == set(POOLS) and
                set(record["tied"]) == {p for p, count in record["alerts"].items() if count == minimum},
                "Expected every minimum, and only minima")
        single[seed] = probability([record["winner"]])
        tied[seed] = probability(record["tied"])
    blind = probability(tuple(POOLS))
    mix, tie_mix = profile(single), profile(tied)
    for seed in seeds:
        yield seed, {
            "tie6": (6, tied[seed]), "blind6": (6, blind), "tie_mix6": (6, tie_mix),
            "blind8": (8, blind), "selected6": (6, single[seed]), "mix6": (6, mix),
            "tie4": (4, tied[seed]), "blind4": (4, blind),
        }


def compare(metrics, choices, seeds=SEEDS):
    paired = {}
    for seed, rule in policies(choices, seeds):
        scores = {}
        for label, (step, probs) in rule.items():
            require(sum(probs.values()) == 1, "Invalid selection probabilities")
            scores[label] = {k: sum(prob * metrics[checkpoint(fit_id(pool, seed), step)][k]
                                     for pool, prob in probs.items()) for k in METRICS}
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
    for arm in ("tie6", "selected6"):
        require(delta(results[arm+"-blind6"]["mean"], results["blind8-blind6"]["mean"])
                == results[arm+"-blind8"]["mean"], "Selection and continuation do not reconcile")

    def verdict(arm, controls):
        tests = {c: results[f"{arm}-{c}"]["criterion"] for c in controls}
        focus = "selection" if tests["blind8"] else (
            "concentration" if passes_gate(delta(means["blind8"], means[arm])) else
            "tie" if means[arm] == means["blind8"] else "tradeoff")
        return dict(controls=tests, joint=all(tests.values()), against_focus=focus)

    return dict(means=means, paired=paired, contrasts=results, primary=verdict("tie6", CONTROLS),
                fixed_choice=verdict("selected6", FIXED_CONTROLS))


def budget():
    proofs = {stage: evidence.receipt(stage) for stage in (*TRAIN, *MEASURE)}
    stages = {stage: len(banks)*3072 for stage, banks in PANELS.items()}
    chunks = [b for stage in TRAIN for b in proofs[stage]["budgets"].values()]
    updates = sum(b["updates"] for b in chunks)
    require(updates == 192 and len(chunks) == 56, "Changed total budget")
    return dict(qualification=stages, training_updates=updates, updates_per_draw=8, training_per_draw=1536,
                training_choices=sum(b["training_choices"] for b in chunks),
                copy_parity=sum(b["copy_parity_choices"] for b in chunks),
                transfers={k: proofs[k]["judgments"] for k in MEASURE},
                replays={k: p["replay_judgments"] for k, p in proofs.items()},
                calibration=(sum(map(len, PANELS.values())) + len(proofs))*8,
                inspection_per_seed=48*evidence.decision("look1")["directions"],
                frozen_parameter_updates=0, generations=0)


def coverage_by_block(blocks):
    units, cases, _ = collect(blocks)
    return dict(**coverage(blocks, HERE), directions=len(units), eligible_tables=len({u["table"] for u in units}),
                layout=dict(Counter(str(cases[u["donor_ids"][0], 0]["mask"]) for u in units)),
                clause=dict(Counter(str(u["clause"]) for u in units)),
                destination=dict(Counter(u["source_op"] for u in units)))


def score():
    choice = evidence.decision("look1")["choices"]
    units = evidence.measurements("evaluate")
    labels = sorted(set(evidence.gains("evaluate")) - {"copy"})
    require(len(labels) == 72, "Missing scored fits")
    risk = sum(protected(u, "copy") for u in units)
    support = {k: coverage_by_block(blocks) for k, blocks in PANELS.items()}
    common = dict(evaluation_sha256=file_hash(HERE / "evaluate/closed.json"),
                  coverage=support, initially_protected=risk, budget=budget())
    if not units or not risk:
        return dict(**common, primary=None, reason="insufficient support")
    metrics = {label: metric(units, label) for label in labels}
    result = compare(metrics, choice)
    omissions = {}
    for seed in SEEDS:
        sub = compare(metrics, choice, [s for s in SEEDS if s != seed])
        omissions[str(seed)] = dict(primary=sub["primary"], deltas={
            b: sub["contrasts"][f"tie6-{b}"]["mean"] for b in CONTROLS})
    return serialize(dict(**common, **result, copy=metric(units, "copy"), candidates=metrics,
                          omissions=omissions, events=events(units, labels),
                          audit=relations(HERE / "evaluate", units, labels)))


if __name__ == "__main__":
    result = score()
    save_once(HERE / "result.json", result)
    print(result["primary"])
    for k, v in result.get("means", {}).items():
        print(k, {name: round(float(F(x)), 5) for name, x in v.items()})
