"""Budgeted inspection from saved answers. See QUARTER_PLAN.md for timing and interpretation."""

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from math import isfinite
from statistics import mean

from experiments.relay_distillation.replay_csv import verify_derived_csv
from provenance.active_edit_20261217.audit import WORLDS, check, read, records
from provenance.donor_selection_20261217.audit import tag
from provenance.donor_selection_20261217.summaries import export
from provenance.reverse_selection_20261219.onset import inspect_pair
from provenance.reverse_selection_20261219.priority_check import spread
from provenance.row_priority_20261220 import protection
from provenance.row_priority_20261220.audit import HALVES, HERE, METHODS

RULES = ("complete", "uniform_sample", "range", "range_matched", "weak", "weak_matched")
COLUMNS = ("damaged", "lost", "selected_damaged", "selected_losses", "distinct_hit", "hits", "false_alarms")


def features(copies, j):
    """Return max probability span and minimum absolute gap, or None for a failed initial check."""
    check(len(copies) == 2 and j in range(4), "paired copy needed")
    scores = defaultdict(list)
    for record in copies:
        used = set()
        for q in record["judgments"]:
            r, o = q["row"], q["order"]
            if r == j:
                continue
            check((r, o) not in used and r in range(4) and o in (0, 1), "duplicate or invalid copy")
            used.add((r, o))
            margin = (q["a"]-q["b"])*(1-2*o)
            check(isfinite(margin), "invalid margin")
            scores[r].append(margin)
        check(len(used) == 6, "incomplete copy")
    if any(min(v) <= 0 <= max(v) for v in scores.values()):
        return None
    return max(spread(v) for v in scores.values()), min(abs(s) for v in scores.values() for s in v)


def top(values, k):
    """Average over samples from the boundary tie. Larger values have priority."""
    check(0 <= k <= len(values), "invalid budget")
    if not k:
        return {key: Fraction() for key in values}
    boundary = sorted(values.values(), reverse=True)[k-1]
    needed = k - sum(v > boundary for v in values.values())
    take = Fraction(needed, sum(v == boundary for v in values.values()))
    return {key: take if v == boundary else Fraction(int(v > boundary)) for key, v in values.items()}


def matched(probabilities, strata):
    totals = defaultdict(list)
    for key, p in probabilities.items():
        totals[strata[key]].append(p)
    return {key: mean(totals[strata[key]]) for key in probabilities}


def allocation(scores, strata):
    eligible = {key: x for key, x in scores.items() if x is not None}
    n = len(eligible)
    k = n // 4
    plans = {"uniform_sample": {key: Fraction(k, n) for key in eligible},
             "range": top({key: x[0] for key, x in eligible.items()}, k),
             "weak": top({key: -x[1] for key, x in eligible.items()}, k)}
    for rule in ("range", "weak"):
        plans[rule+"_matched"] = matched(plans[rule], strata)
    check(all(sum(probs.values()) == k for probs in plans.values()), "different budgets")
    return {key: dict(complete=Fraction(1), **{rule: p.get(key, Fraction()) for rule, p in plans.items()})
            for key in scores}


def load_copies():
    """Only copy scores, block IDs and layout information survive the first pass."""
    cases = {c["id"]: c for p in HERE.glob("*/candidates.json") for c in read(p)["cases"]}
    data, blocks = defaultdict(dict), {}
    for entry in records(HERE/"evaluate"):
        case = cases[entry["id"]]
        key, donor = tag(case, entry), case["donor"]
        check(blocks.setdefault(key, entry["bank"]) == entry["bank"] and donor not in data[key], "donor pair")
        data[key][donor] = case["rows"], entry["cells"]["copy"]
    return {k: (v[0], v[1]) for k, v in data.items()}, blocks


def schedule(data, blocks):
    """Compute priorities without using teacher annotations or trained cells."""
    scores, strata, weights, rows = {}, {}, {}, []
    for key, donors in data.items():
        cells = [{"judgments": [{name: q[name] for name in ("row", "order", "a", "b")}
                                for q in d["judgments"] if q["row"] != key[-1]]} for _, d in donors]
        scores[key] = features(cells, key[-1])
        check((scores[key] is None) == bool(inspect_pair(*cells, key[-1])), "eligibility")
        strata[key] = (*key[1:], tuple(donors[0][0]))
    for h in HALVES:
        local = {k: v for k, v in scores.items() if blocks[k].startswith(h)}
        sizes = Counter(strata[k] for k, v in local.items() if v is not None)
        weights.update(allocation(local, strata))
        for key in sorted(local):
            t, c, i, j = key
            val = local[key]
            rows.append(dict(panel=h, table=t, clause=c, source=WORLDS[i], destination=WORLDS[j],
                             initial="".join(map(str, strata[key][-1])), unanimous=int(val is not None),
                             width=val[0] if val else "", min_abs_gap=val[1] if val else "",
                             stratum_n=sizes[strata[key]] if val else "", **weights[key]))
    check(weights.keys() == data.keys(), "missing panel")
    return weights, rows


def tally(prob, statuses):
    """Apply one common selection probability across all fits of a direction."""
    losses = sum(actual for _, actual in statuses)
    hits = sum(alert and actual for alert, actual in statuses)
    false = sum(alert and not actual for alert, actual in statuses)
    return dict(damaged=int(bool(losses)), lost=losses,
                selected_damaged=prob*int(bool(losses)), selected_losses=prob*losses,
                distinct_hit=prob*int(bool(hits)), hits=prob*hits, false_alarms=prob*false)


def followup(data, report, blocks, weights):
    labels = sorted(set(report["arms"])-{"copy"})
    losses = {a: {(t, c, int(i[-1]), int(j[-1])) for t, c, i, j in report["arms"][a]["retention_losses"]}
              for a in labels}
    observed, unanimous = {}, set()
    for key, donors in data.items():
        (_, a), (_, b) = donors
        j = key[-1]
        baseline = inspect_pair(a["copy"], b["copy"], j)
        if not baseline:
            unanimous.add(key)
        observed[key] = {label: (not baseline and bool(inspect_pair(a[label], b[label], j)), key in losses[label])
                         for label in labels}
    with (HERE/"detection.csv").open(newline="") as stream:
        counts = {r["method"]: r for r in csv.DictReader(stream)}
    out = []
    for method in (*METHODS, "all"):
        fits = [a for a in labels if method == "all" or a.endswith("_"+method)]
        for half in (*HALVES, "all"):
            keys = [k for k in data if half == "all" or blocks[k].startswith(half)]
            n = sum(k in unanimous for k in keys)
            for rule in RULES:
                k = sum((weights[key][rule] for key in keys), Fraction())
                check(k.denominator == 1, "allocation not integral")
                stats = Counter()
                for key in keys:
                    stats.update(tally(weights[key][rule], [observed[key][a] for a in fits]))
                if half == "all" and rule == "complete":
                    expected = counts[method]
                    for f, column in (("hit", "hits"), ("false_alarm", "false_alarms"),
                                      ("new", "lost"), ("distinct_losses", "damaged")):
                        check(int(expected[f]) == stats[column], "full detector replay")
                out.append(dict(method=method, panel=half, rule=rule, fits=len(fits), directions=len(keys),
                                unanimous=n, checked=k, copy_cost=12*len(keys), followup_cost=12*len(fits)*k,
                                **{name: stats[name] for name in COLUMNS}, missed=stats["lost"]-stats["hits"]))
    return out


def verdict(rows):
    selected = {(r["panel"], r["rule"]): r for r in rows if r["method"] == "uniform"}
    return all(selected[h, "range"][metric] > selected[h, baseline][metric]
               for h in HALVES for metric in ("hits", "distinct_hit")
               for baseline in ("uniform_sample", "range_matched"))


WEIGHT_DIGEST = "ef9776966e8891a9304f8cbe8fc4cf604f1a3e63512d9f45a6ef24cb06cf6425"


def main(portable=False):
    data, blocks = load_copies()
    weights, ledger = schedule(data, blocks)
    path = HERE / "quarter_weights.csv"
    if portable:
        verify_derived_csv(path, WEIGHT_DIGEST, ledger, ("width",))
    else:
        export(path, ledger)
    scored, report = protection.panel()
    check(scored.keys() == data.keys(), "different panels")
    out = followup(scored, report, blocks, weights)
    export(HERE/"quarter.csv", out)
    print("Range beats both controls on both halves by occurrence and direction:", verdict(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--portable", action="store_true", help=(
        "Verify the original CSV hash and report one-step rounding differences in probability widths"
    ))
    main(portable=cli.parse_args().portable)
