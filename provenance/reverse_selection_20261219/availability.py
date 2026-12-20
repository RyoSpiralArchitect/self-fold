"""Account for every unstable one-flag slot in the sealed Either draws. No test cases or fit outcomes."""

import argparse
from collections import Counter
import csv
from math import exp, log1p
from statistics import mean

from experiments.relay_distillation.active_edit_panel import model_id, ranking
from experiments.relay_distillation.reciprocal_selection_panel import pairs
from experiments.relay_distillation.replay_csv import verify_derived_csv
from experiments.relay_distillation.reverse_selection_panel import layouts
from provenance.active_edit_20261217.audit import check, policy, read, records
from provenance.donor_selection_20261217.audit import tag, unit_id
from provenance.donor_selection_20261217.summaries import export
from provenance.reciprocal_selection_20261218.double_priority import pattern
from provenance.reverse_selection_20261219.acquisition import clean
from provenance.reverse_selection_20261219.audit import HERE, POOLS, SEEDS, read_bank


def opportunities(pool, data, assignments):
    signals = data["signals"][pool]
    group = pairs(signals)
    lookup = {s["id"]: s for s in signals}

    def flagged(k):
        return tuple(lookup[u]["stable_collapse"] for u in group[k]["ids"])

    def preferred(k):
        return sum(flagged(k)) == 1 and all(clean(lookup[u]) for u in group[k]["ids"])

    def layout(k):
        return assignments[k.split(":")[0]]

    for seed in SEEDS:
        if not signals:
            continue
        order = sorted(group, key=lambda uid: ranking(seed, "pair/"+uid))
        old = data["draws"][model_id(pool, seed, "either")]["slots"]
        final = data["draws"][model_id(pool, seed, "reverse")]["slots"]
        state = list(old)
        for i, original in enumerate(old):
            if sum(flagged(original)) != 1 or preferred(original):
                continue
            matching = [k for k in order if preferred(k) and group[k]["stratum"] == group[original]["stratum"]]
            side = [k for k in matching if flagged(k) == flagged(original)]
            same = [k for k in side if layout(k) == layout(original)]
            spare = [k for k in same if k not in state]
            possible = [k for k in spare if pattern(state[:i]+[k]+state[i+1:], group) == pattern(old, group)]
            layers = {"row_or_clause": matching, "flag_side": side, "layout": same, "already_in_use": spare,
                      "repetition": possible}
            first = next((name for name, items in layers.items() if not items), "replaced")
            if possible:
                state[i] = possible[0]
            check(state[i] == final[i], "different substitute")
            yield dict(pool=pool, seed=seed, slot=i+1, previous=original, current=state[i], reason=first,
                       same_rows=len(matching), same_flag=len(side), same_layout=len(same),
                       unused=len(spare), compatible=len(possible))
        check(state == final, "changed another slot")


def first_step():
    """Recover the initial logistic loss and its absolute output slope before averaging over the batch."""
    cases, teachers, _, _ = read_bank("screen")
    results = {}
    for trial in records(HERE / "screen"):
        rid = trial["id"]
        case = cases[rid]
        initial, default = policy(case)
        key = tag(case, trial)
        j = key[-1]
        teacher = teachers[rid, j]["judgments"]
        source = trial["cells"]["copy"]["judgments"]
        values = results.setdefault(unit_id(key), [])
        for q, ref in zip(source, teacher, strict=True):
            check(q["prompt_sha256"] == ref["prompt_sha256"] and ref["a"] != ref["b"], "teacher")
            signed = (q["a"] - q["b"])*(1 if ref["a"] > ref["b"] else -1)
            role = "protected" if q["row"] != j else "stay" if default == initial[j] else "switch"
            values.append((role, log1p(exp(1-signed)), 1/(1+exp(signed-1))))
    check(all(Counter(role for role, _, _ in v) == {"protected": 12, "switch": 2, "stay": 2}
              for v in results.values()), "missing prompt")
    return results


def contrast(available, plan):
    moments = first_step()
    flags = {s["id"]: s["stable_collapse"] for block in plan["signals"].values() for s in block}
    lookup = {k: v["ids"] for block in plan["signals"].values() for k, v in pairs(block).items()}
    for slot in available:
        if slot["reason"] != "replaced":
            continue
        for method, k in (("either", slot["previous"]), ("reverse", slot["current"])):
            for uid in lookup[k]:
                group = "flagged" if flags[uid] else "reverse"
                data = moments[uid]
                for component in ("all", "switch", "stay", "protected"):
                    subset = [(v, w) for name, v, w in data if component in (name, "all")]
                    yield dict(pool=slot["pool"], seed=slot["seed"], slot=slot["slot"], method=method,
                               direction=group, uid=uid, component=component, n=len(subset),
                               loss=mean(v for v, _ in subset), slope=mean(w for _, w in subset))


LOSS_DIGEST = "38b8370bd4b842c7ac574cb7d99a8fb59506174b7f232cff82e7b958c5a13ae5"


def summarize(portable=False):
    plan = read(HERE / "selection.json")
    assignments = layouts()
    available = [x for p in POOLS for x in opportunities(p, plan, assignments)]
    with (HERE / "acquisition.csv").open(newline="") as stream:
        counts = list(csv.DictReader(stream))
    def n(method):
        return sum(int(d["one"])-int(d["stable_one"]) for d in counts if d["method"] == method)
    check(len(available) == n("either") and sum(x["reason"] != "replaced" for x in available) == n("reverse"),
          "incomplete opportunity ledger")
    export(HERE / "screen/available.csv", available)
    path = HERE / "screen/substitution_loss.csv"
    rows = list(contrast(available, plan))
    if not portable:
        export(path, rows)
        return
    verify_derived_csv(path, LOSS_DIGEST, rows, ("loss", "slope"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--portable", action="store_true", help=(
        "Verify the original CSV hash and report one-step rounding differences in loss and slope"
    ))
    summarize(portable=cli.parse_args().portable)
