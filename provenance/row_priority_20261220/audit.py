"""Independent replay from the text, raw logits and public matching rule.

No dependency on the study's selector, learner or result computation.
"""

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from math import exp, log1p
from pathlib import Path
from statistics import mean

from provenance.active_edit_20261217.audit import check, hashed, policy, read, records
from provenance.donor_selection_20261217.audit import check_scores, tag, unit_id
from provenance.reciprocal_selection_20261218.audit import intake, outcome

HERE = Path(__file__).resolve().parent
POOLS = ("hazel", "aspen", "beech")
HALVES = ("glen", "delta")
SEEDS = range(121711, 121719)
METHODS = ("uniform", "own", "swap")


def read_bank(stage):
    cases, teachers, expected, eligible = {}, {}, {}, 0
    pools, length = (POOLS, 5) if stage == "screen" else (HALVES, 6)
    for p in pools:
        for i in range(1, length+1):
            block = f"{p}{i}"
            bank, cells, keys, count = intake(HERE / block)
            check(not bank.keys() & cases.keys(), "reused report")
            cases.update(bank)
            teachers.update(cells)
            expected.update({key: block for key in keys})
            eligible += count
    return cases, teachers, expected, eligible


def priority(donors, j):
    """Use the full four-way probability range. No sign from a teacher is available here."""
    prob = defaultdict(list)
    for case, record in donors:
        for q in record["cells"]["copy"]["judgments"]:
            if q["row"] == j:
                continue
            z = q["a"] - q["b"] if q["order"] == 0 else q["b"] - q["a"]
            prob[q["row"]].append(1.0 / (1.0 + exp(-z)))
    check(len(prob) == 3 and all(len(v) == 4 for v in prob.values()), "priority coverage")
    widths = {r: max(v)-min(v) for r, v in prob.items()}
    focused = [r for r in widths if widths[r] == max(widths.values())]
    values = [.5]*4
    values[j] = 1
    for r in focused:
        values[r] += 1.5 / len(focused)
    return values


def flip(k):
    return (*k[:2], k[3], k[2])


def draw(candidates, names, layouts, seed):
    strata = defaultdict(list)
    for k in sorted(candidates, key=unit_id):
        if k[2] < k[3]:
            check(flip(k) in candidates, k)
            strata[k[1:], layouts[k[0]]].append(k)
    choices = [(a, b) for rows in strata.values() for a, b in combinations(rows, 2)
               if names[a[0]] != names[b[0]] and
               (candidates[a] != candidates[b] or candidates[flip(a)] != candidates[flip(b)])]
    ranked = sorted(choices, key=lambda x: sha256(
        f"{seed}/risk/{unit_id(x[0])}/{unit_id(x[1])}".encode()).digest())
    chosen = next((sample for sample in combinations(ranked, 3)
                   if len({names[k[0]] for pair in sample for k in pair}) == 6), ())
    mapping = {}
    for a, b in chosen:
        mapping.update({a: b, b: a, flip(a): flip(b), flip(b): flip(a)})
    methods = {"own": {unit_id(k): candidates[k] for k in mapping},
               "swap": {unit_id(k): candidates[v] for k, v in mapping.items()},
               "uniform": {unit_id(k): [1]*4 for k in mapping}}
    return len(choices), [unit_id(k) for pair in chosen for k in pair], methods


def check_selection(paired, expected):
    plan = read(HERE / "selection.json")
    fits, weights, changed = {}, {}, {}
    layout, names = {}, {}
    for (table, *_), donors in paired.items():
        case = donors[0][0]
        names[table] = tuple(case["options"])
        layout[table] = tuple(names[table].index(name) for name in policy(case)[0])
    for pool in POOLS:
        values = {k: priority((p[0], p[1]), k[-1]) for k, p in paired.items() if expected[k].startswith(pool)}
        signals = plan["signals"][pool]
        check({unit_id(k): v for k, v in values.items()} == {s["id"]: s["priority"] for s in signals}
              and len(signals) == len(values), "copy priority")
        changed[pool] = []
        for seed in SEEDS:
            n, slots, assignments = draw(values, names, layout, seed)
            label = f"{pool}_{seed}"
            c = sum(w != assignments["swap"][uid] for uid, w in assignments["own"].items())
            changed[pool].append(c)
            check(plan["draws"][label] == dict(pool=pool, seed=seed, options=n, pairs=len(slots),
                  directions=2*len(slots), changed=c, slots=slots), label)
            if slots:
                for method, vectors in assignments.items():
                    fits[label+"_"+method] = sorted(vectors)
                    weights[label+"_"+method] = vectors
    check(plan["fits"] == fits and plan["weights"] == weights, "weighted batches")
    check(set(plan["draws"]) == {f"{p}_{s}" for p in POOLS for s in SEEDS}, "draw inventory")
    return dict(models=len(fits), differing_directions=changed)


def fit_audit():
    cases, teachers, _, _ = read_bank("screen")
    losses = defaultdict(list)
    for rec in records(HERE / "screen"):
        rid = rec["id"]
        k = tag(cases[rid], rec)
        teacher = teachers[rid, k[-1]]["judgments"]
        signs = {q["prompt_sha256"]: 1 if q["a"] > q["b"] else -1 for q in teacher}
        for q in rec["cells"]["copy"]["judgments"]:
            s = signs[q["prompt_sha256"]] * (q["a"]-q["b"])
            losses[unit_id(k)].append((q["row"], log1p(exp(1-s))))
    plan = read(HERE / "selection.json")
    traces = read(HERE / "fit/traces.json")
    closed = read(HERE / "fit/closed.json")
    check(traces.keys() == plan["fits"].keys() == closed["budgets"].keys()
          and hashed(HERE / "fit/traces.json") == closed["traces_sha256"], "fit inventory")
    gaps, distinct = [], {}
    for label, batch in plan["fits"].items():
        vectors = plan["weights"][label]
        signature = tuple((k, tuple(vectors[k])) for k in batch)
        trace = traces[label]
        check(distinct.setdefault(signature, trace) == trace, "repeated batch")
        terms = [v * vectors[k][r] for k in batch for r, v in losses[k]]
        check(len(terms) == 192 and all(len(losses[k]) == 16 for k in batch), "loss coverage")
        gap = abs(mean(terms) - trace[0]["loss_before"])
        check([t["step"] for t in trace] == [1, 2, 3, 4] and gap < 1e-5, label)
        check(closed["budgets"][label]["training_choices"] == 768, label)
        gaps.append(gap)
    return dict(models=len(traces), max_abs_initial_loss_error=max(gaps, default=None),
                distinct_samples=len({tuple(v) for v in plan["fits"].values()}),
                distinct_weighted_batches=len(distinct), distinct_gains=len({str(t[-1]["gain"]) for t in traces.values()}))


def secondary_totals(bank, scores):
    for arm, totals in scores.items():
        totals["pair_full"] = sum(x[arm]["full"] and bank[flip(k)][arm]["full"]
                                  for k, x in bank.items() if k[2] < k[3])
        totals["safe_repairs"] = sum(x["copy"]["retained"] and x["copy"]["target"] < 4 and x[arm]["full"]
                                     for x in bank.values())
    return scores


def decisions(scores, result):
    passed = []
    for p in POOLS:
        for control in ("uniform", "swap"):
            cell = result["comparison"][p][control]
            refs = [(f"{p}_{s}_own", f"{p}_{s}_{control}") for s in SEEDS]
            if not scores["copy"]["retained"] or any(a not in scores or b not in scores for a, b in refs):
                check(cell is None, (p, control))
                passed.append(None)
                continue
            differences = []
            for s, (a, b) in zip(SEEDS, refs, strict=True):
                x, y = scores[a], scores[b]
                differences.append(dict(seed=s, losses=x["retention_losses"] - y["retention_losses"],
                                        table=str(x["table_mean"] - y["table_mean"]),
                                        **{k: x[k]-y[k] for k in ("full", "target", "pair_full", "safe_repairs")}))
            check(cell["deltas"] == differences, "paired comparisons")
            d = {k: mean(Fraction(row[k]) for row in differences) for k in cell["means"]}
            ok = d["losses"] < 0 and min(d["table"], d["target"], d["full"]) >= 0
            check(ok == cell["criterion"] and {k: str(v) for k, v in d.items()} == cell["means"], (p, control))
            passed.append(ok)
    verdict = None if None in passed else all(passed)
    check(verdict == result["primary"], "primary decision")
    return dict(measured=sum(v is not None for v in passed), passed=passed.count(True), primary=verdict)


def audit(stage):
    if stage == "fit":
        return fit_audit()
    data = read(HERE / stage / "result.json")
    cases, _, expected, qualified = read_bank(stage)
    check(qualified == data["coverage"]["qualified"], "eligible endpoints")
    labels = set(data["arms"])
    fits = read(HERE / "selection.json")["fits"] if stage == "evaluate" else {}
    check(labels == {"copy", *fits}, "fit inventory")
    paired = defaultdict(dict)
    for rec in records(HERE / stage):
        case = cases[rec["id"]]
        key = tag(case, rec)
        check(case["donor"] not in paired[key] and rec["bank"] == expected[key] and set(rec["cells"]) == labels, key)
        paired[key][case["donor"]] = case, rec
    check(expected.keys() == paired.keys() and all(set(x) == {0, 1} for x in paired.values()), "donor inventory")
    bank = {k: {m: outcome((v[0], v[1]), m, *k[2:]) for m in sorted(labels)} for k, v in paired.items()}
    exported = set()
    with (HERE / stage / "directions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            k = (row["table"], int(row["clause"]), int(row["from"][-1]), int(row["to"][-1]))
            x = bank[k][row["arm"]]
            check((k, row["arm"]) not in exported and expected[k] == row["block"] and
                  [x["old"], x["target"], x["others"], x["full"]] ==
                  [int(row[f]) for f in ("old_of_4", "target_of_4", "untouched_of_8", "full")], k)
            exported.add((k, row["arm"]))
    check(len(exported) == len(labels) * len(bank) and len(bank) == data["directions"]
          and 16*len(exported) == read(HERE / stage / "closed.json")["judgments"], "transfer budget")
    scores = secondary_totals(bank, check_scores(bank, data))
    for label, totals in scores.items():
        arm = data["arms"][label]
        losses = {k for k, x in bank.items() if x["copy"]["retained"] and not x[label]["retained"]}
        damaged = Counter(r for k in losses for r, n in enumerate(bank[k][label]["hits"]) if r != k[-1] and n < 4)
        check(arm["pair_full"] == totals["pair_full"] and
              set(map(tuple, arm["retention_losses"])) == {(t, c, f"set{i}", f"set{j}") for t, c, i, j in losses}
              and arm["row_losses"] == {f"set{r}": damaged[r] for r in range(4)}, label)
        if stage == "evaluate":
            check(arm["safe_repairs"] == totals["safe_repairs"], label)
    summary = dict(qualified=qualified, directions=len(bank), choices=16*len(exported), arms=len(labels))
    if stage == "screen":
        return dict(**summary, **check_selection(paired, expected))
    return dict(**summary, **decisions(scores, data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("screen", "fit", "evaluate"))
    print(json.dumps(audit(cli.parse_args().stage), sort_keys=True, indent=2))
