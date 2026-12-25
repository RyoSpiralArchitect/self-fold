"""Exact paired comparisons after both selection records have been frozen."""

from collections import Counter, defaultdict
from fractions import Fraction as F
from statistics import mean

from experiments.relay_distillation import allocation_evidence as evidence
from experiments.relay_distillation.active_edit_panel import file_hash, rows
from experiments.relay_distillation.allocation_choice import actions, checkpoint, violation
from experiments.relay_distillation.allocation_panel import (
    HERE, MEASURE, PANELS, POOLS, SEEDS, TRAIN, collect, fit_id, read, require, save_once,
)
from experiments.relay_distillation.active_edit_score import coverage, passes

METRICS = ("full", "table", "target", "losses")
PRIMARY = (
    ("early2", "blind2"), ("early2", "blind4"),
    ("late4", "blind4"), ("late4", "mix4"),
)
EXTRAS = (
    ("early2", "mix2"), ("early4", "blind4"), ("early4", "late4"),
    ("early2", "early4"), ("blind2", "blind4"), ("early4", "early2"),
    ("tie_early2", "blind2"), ("tie_early2", "blind4"), ("tie_late4", "blind4"),
)


def serialize(data):
    if isinstance(data, F):
        return str(data)
    if isinstance(data, dict):
        return {k: serialize(v) for k, v in data.items()}
    if isinstance(data, (tuple, list)):
        return [serialize(v) for v in data]
    return data


def protected(unit, label):
    score = unit["arms"][label]
    return score["restored_old_address_hits"] + score["other_two_hits"] == 12


def metric(units, label):
    groups = defaultdict(list)
    for u in units:
        groups[u["table"]].append(int(passes(u, label)))
    require(groups, "Empty scoring panel")
    return dict(full=sum(passes(u, label) for u in units),
                table=mean(F(sum(v), len(v)) for v in groups.values()),
                target=sum(u["arms"][label]["new_address_hits"] == 4 for u in units),
                losses=sum(protected(u, "copy") and not protected(u, label) for u in units))


def probability(names):
    require(names and set(names) <= set(POOLS), "No candidate or unknown candidate")
    counts = Counter(names)
    return {p: F(counts[p], len(names)) for p in POOLS}


def policies(early, late, seeds):
    """The frequency control preserves how often each pool wins, not which seed wins it."""
    mix1, mix4 = [probability([plan[str(s)]["winner"] for s in seeds]) for plan in (early, late)]
    for s in seeds:
        a, b = early[str(s)], late[str(s)]
        first, fourth = probability([a["winner"]]), probability([b["winner"]])
        yield s, {
            "early2": (2, first), "blind2": (2, probability(tuple(POOLS))), "mix2": (2, mix1),
            "blind4": (4, probability(tuple(POOLS))), "late4": (4, fourth), "mix4": (4, mix4),
            "early4": (4, first), "tie_early2": (2, probability(a["tied"])),
            "tie_late4": (4, probability(b["tied"])),
        }


def delta(left, right):
    return {k: left[k] - right[k] for k in METRICS}


def passes_gate(change):
    return (change["full"] > 0 and change["table"] > 0 and change["target"] >= 0
            and change["losses"] <= 0)


def compare(metrics, early, late, seeds=SEEDS):
    paired = {}
    for seed, rule in policies(early, late, seeds):
        scores = {}
        for label, (step, probs) in rule.items():
            require(sum(probs.values()) == 1, "Invalid selection probabilities")
            scores[label] = {k: sum(prob * metrics[checkpoint(fit_id(pool, seed), step)][k]
                                     for pool, prob in probs.items()) for k in METRICS}
        paired[str(seed)] = scores
    means = {rule: {k: mean(v[rule][k] for v in paired.values()) for k in METRICS}
             for rule in next(iter(paired.values()))}
    results = {}
    for arm, control in PRIMARY + EXTRAS:
        diff = delta(means[arm], means[control])
        values = {s: delta(v[arm], v[control]) for s, v in paired.items()}
        results[f"{arm}-{control}"] = dict(
            mean=diff, criterion=passes_gate(diff), differences=values,
            wins=sum(d["full"] > 0 for d in values.values()),
            ties=sum(d["full"] == 0 for d in values.values()),
            losses=sum(d["full"] < 0 for d in values.values()))
    for k in METRICS:
        require(results["early2-blind4"]["mean"][k] ==
                results["early2-blind2"]["mean"][k] + results["blind2-blind4"]["mean"][k],
                "Early selection decomposition failed")
    return dict(means=means, paired=paired, contrasts=results, primary={
        "budget4": all(results[k]["criterion"] for k in ("early2-blind2", "early2-blind4")),
        "budget12": all(results[k]["criterion"] for k in ("late4-blind4", "late4-mix4"))})


def events(units, labels):
    damaged = []
    for u in units:
        for label in labels:
            if protected(u, "copy") and not protected(u, label):
                j = int(u["source_op"][-1])
                failed = [r for r in range(4) if j != r and u["row_hits"][label][r] < 4]
                damaged.append(dict(direction=u["id"], fit=label, failed=failed,
                                    destination=u["arms"][label]["new_address_hits"] == 4))
    return damaged


def relations(folder, units, labels):
    """Post-selection audit. Check shared errors and new retention alerts."""
    by_id = {u["id"]: u for u in units}
    pairs = defaultdict(dict)
    for row in rows(folder / "records.jsonl.gz"):
        prefix, donor = row["id"].rsplit("-d", 1)
        key = f"{prefix}-d0:0:{row['recipient_op']}:{row['source_op']}"
        require(donor not in pairs[key], "Duplicate scored donor")
        pairs[key][donor] = row["cells"]
    require(by_id.keys() == pairs.keys(), "Missing or extra direction")
    stats = Counter(observations=0, failed=0, detected=0, missed=0, false_alarm=0,
                    new_loss=0, new_detected=0, new_false=0, new_missed=0)
    missed, bad = [], set()
    for key, pair in pairs.items():
        u = by_id[key]
        j = int(u["source_op"][-1])
        def check(label):
            donors = [actions(c[label]["judgments"]) for c in pair.values()]
            split = any(len({v for d in donors for v in d[2*r:2*r+2]}) > 1 or
                        any(-1 in d[2*r:2*r+2] for d in donors) for r in range(4) if r != j)
            return violation(j, donors), split
        _, initial = check("copy")
        for label in labels:
            alarm, split = check(label)
            fail = not passes(u, label)
            require(not (alarm and not fail), "Inconsistent successful move")
            lost = protected(u, "copy") and not protected(u, label)
            onset = split and not initial
            stats.update(observations=1, failed=fail, detected=alarm, missed=fail and not alarm,
                         false_alarm=alarm and not fail, new_loss=lost, new_detected=lost and onset,
                         new_false=onset and not lost, new_missed=lost and not onset)
            if lost:
                bad.add(key)
            if fail and not alarm:
                missed.append(dict(direction=key, fit=label, hits=u["row_hits"][label]))
    return dict(counts=dict(stats), directions_with_new_loss=len(bad), misses=missed)


def budget():
    proofs = {stage: evidence.receipt(stage) for stage in (*TRAIN, *MEASURE)}
    stages = {stage: len(banks)*3072 for stage, banks in PANELS.items()}
    chunks = [b for stage in TRAIN for b in proofs[stage]["budgets"].values()]
    updates = sum(b["updates"] for b in chunks)
    require(updates == 96 and len(chunks) == 56, "Changed total budget")
    return dict(qualification=stages, training_updates=updates,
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
    early, late = (evidence.decision(k)["choices"] for k in ("look1", "look4"))
    units = evidence.measurements("evaluate")
    labels = sorted(set(evidence.gains("evaluate")) - {"copy"})
    require(len(labels) == 48, "Missing scored fits")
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
            f"{a}-{b}": sub["contrasts"][f"{a}-{b}"]["mean"] for a, b in PRIMARY})
    ranks = {s: dict(early=early[s]["winner"], late=late[s]["winner"],
                     rank_at_four=late[s]["ranking"].index(early[s]["winner"])+1,
                     still_minimum=early[s]["winner"] in late[s]["tied"]) for s in early}
    return serialize(dict(**common, **result, copy=metric(units, "copy"), candidates=metrics,
                          omissions=omissions, ranking=ranks, events=events(units, labels),
                          audit=relations(HERE / "evaluate", units, labels)))


if __name__ == "__main__":
    result = score()
    save_once(HERE / "result.json", result)
    print(result["primary"])
    for k, v in result.get("means", {}).items():
        print(k, {metric: round(float(F(x)), 5) for metric, x in v.items()})
