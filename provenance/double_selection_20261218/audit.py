"""Independent replay of eligibility, substitutions, initial losses, judgments and gate decisions."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import permutations
import json
from math import exp, log1p
from pathlib import Path
from statistics import mean

from provenance.active_edit_20261217.audit import actions, check, hashed, policy, read, records
from provenance.donor_selection_20261217.audit import tag, unit_id
from provenance.reciprocal_selection_20261218.audit import intake, outcome, verified_scores

HERE = Path(__file__).resolve().parent
POOLS = ("cedar", "maple", "birch")
SEEDS = range(121711, 121719)
METHODS = ("random", "either", "both")


def read_bank(stage):
    cases, teachers, expected, eligible = {}, {}, {}, 0
    blocks = ([f"{p}{i}" for p in POOLS for i in range(1, 6)] if stage == "screen" else
              [f"{p}{i}" for p in ("north", "south") for i in range(1, 7)])
    for block in blocks:
        bank, cells, keys, count = intake(HERE / block)
        check(not bank.keys() & cases.keys(), "reused report")
        cases.update(bank)
        teachers.update(cells)
        expected.update({key: block for key in keys})
        eligible += count
    return cases, teachers, expected, eligible


def draw(flags, names, seed):
    """Use table keys and literal option names, without parsing the selector's ID strings."""
    candidates = sorted((k for k in flags if k[2] < k[3]),
                        key=lambda k: sha256(f"{seed}/pair/{unit_id(k)}".encode()).digest())
    counts = {(t, c, i, j): int(flags[t, c, i, j])+int(flags[t, c, j, i]) for t, c, i, j in candidates}
    check(len(candidates)*2 == len(flags), "missing reverse")
    base = candidates[:6]
    current = base.copy()
    result = {}
    for step, method in enumerate(METHODS):
        if step:
            for index in range(len(base)):
                if counts[current[index]] != step-1:
                    continue
                def compatible(k):
                    if k in current or k[1:] != base[index][1:] or counts[k] < step:
                        return False
                    for j, other in enumerate(current):
                        if j == index:
                            continue
                        for value in (lambda table: table, names.__getitem__):
                            if (value(k[0]) == value(other[0])) != (value(base[index][0]) == value(base[j][0])):
                                return False
                    return True
                current[index] = next((k for k in candidates if compatible(k)), current[index])
        result[method] = dict(slots=list(map(unit_id, current)), counts=[counts[k] for k in current],
                              ids=sorted(unit_id((t, c, a, b)) for t, c, i, j in current
                                         for a, b in permutations((i, j))))
    return result


def audit_selection(units, source, cases):
    plan = read(HERE / "selection.json")
    draws = {}
    names = {case["table"]: tuple(case["options"]) for case in cases.values()}
    for pool in POOLS:
        flags = {}
        for key, bank in units.items():
            if source[key].startswith(pool):
                c = bank["copy"]
                flags[key] = not c["flips"] and not c["tied"] and c["collapse"]
        check({unit_id(k): f for k, f in flags.items()} ==
              {r["id"]: r["stable_collapse"] for r in plan["signals"][pool]}, pool)
        for seed in SEEDS:
            for method, d in draw(flags, names, seed).items():
                if d["ids"]:
                    draws[f"{pool}_{seed}_{method}"] = d
    check(draws == plan["draws"], "independent matched slots and flags")
    check({k: v["ids"] for k, v in draws.items()} == plan["fits"], "training sets")
    return len(draws)


def fit_audit():
    values = defaultdict(list)
    cases, teachers, _, _ = read_bank("screen")
    for record in records(HERE / "screen"):
        rid = record["id"]
        key = tag(cases[rid], record)
        target = {q["prompt_sha256"]: 1 if q["a"] > q["b"] else -1
                  for q in teachers[rid, key[-1]]["judgments"]}
        for q in record["cells"]["copy"]["judgments"]:
            signed = target[q["prompt_sha256"]] * (q["a"] - q["b"])
            values[unit_id(key)].append(log1p(exp(1-signed)))
    check(all(len(x) == 16 for x in values.values()), "both donors in loss")
    draws = read(HERE / "selection.json")["fits"]
    traces = read(HERE / "fit/traces.json")
    closed = read(HERE / "fit/closed.json")
    check(draws.keys() == traces.keys() == closed["budgets"].keys()
          and hashed(HERE / "fit/traces.json") == closed["traces_sha256"], "fit inventory")
    errors = []
    for model, chosen in draws.items():
        expected = mean(v for uid in chosen for v in values[uid])
        trace = traces[model]
        gap = abs(expected - trace[0]["loss_before"])
        check([t["step"] for t in trace] == [1, 2, 3, 4] and gap < 1e-5, model)
        check(closed["budgets"][model]["training_choices"] == 64*len(chosen), model)
        errors.append(gap)
    return dict(models=len(draws), max_abs_initial_loss_error=max(errors, default=None),
                distinct_batches=len({tuple(x) for x in draws.values()}),
                distinct_gains=len({str(t[-1]["gain"]) for t in traces.values()}))


def decisions(scores, result):
    selection = read(HERE / "selection.json")
    gates = {}
    for name in ("both_vs_random", "both_vs_either", "either_vs_random"):
        left, right = name.split("_vs_")
        checks = []
        for pool in POOLS:
            c = result["comparison"]["pools"][pool]["contrasts"][name]
            if len(selection["signals"][pool]) <= 12 or not result["directions"]:
                check(c is None, name)
                checks.append(None)
                continue
            def delta(key):
                return sum(scores[f"{pool}_{s}_{left}"][key] - scores[f"{pool}_{s}_{right}"][key] for s in SEEDS)
            for key in ("full", "table_mean", "retention_losses", "pair_full", "on_off"):
                check(abs(float(delta(key))/8-c["differences"][key]) < 1e-12, (pool, name, key))
            changed = False
            for seed, row in zip(SEEDS, c["paired"], strict=True):
                x, y = [f"{pool}_{seed}_{m}" for m in (left, right)]
                n = len(set(selection["fits"][x])-set(selection["fits"][y]))
                check(row["seed"] == seed and row["changed"]*2 == n, "changed pairs")
                changed |= n > 0
                for k in ("full", "table_mean", "retention_losses", "pair_full", "on_off"):
                    check(abs(float(scores[x][k]-scores[y][k])-row[k]) < 1e-12, (pool, seed, name, k))
            passes = delta("full") > 0 and delta("table_mean") > 0 and delta("retention_losses") <= 0
            verdict = passes if changed else None
            check(changed == c["identified"] and verdict == c["criterion"], (pool, name))
            checks.append(verdict)
        gates[name] = all(checks) if None not in checks else None
    primary = [gates[k] for k in ("both_vs_random", "both_vs_either")]
    gates["primary"] = all(primary) if None not in primary else None
    check(all(result["comparison"][k] == v for k, v in gates.items() if k != "either_vs_random"),
          "comparison gates")
    return gates


def audit(stage):
    if stage == "fit":
        return fit_audit()
    data = read(HERE / stage / "result.json")
    cases, _, expected, qualified = read_bank(stage)
    check(qualified == data["coverage"]["qualified"], "number of eligible endpoints")
    labels = set(data["arms"])
    paired = defaultdict(dict)
    repeated, seen = [], {}
    fits = read(HERE / "selection.json")["fits"] if stage == "evaluate" else {}
    for label, chosen in fits.items():
        first = seen.setdefault(tuple(chosen), label)
        if first != label:
            repeated.append((first, label))
    check(labels == {"copy", *fits}, "missing arm")
    for row in records(HERE / stage):
        case = cases[row["id"]]
        key = tag(case, row)
        check(case["donor"] not in paired[key] and row["bank"] == expected[key] and set(row["cells"]) == labels, key)
        for a, b in repeated:
            check(row["cells"][a] == row["cells"][b], (a, b, key))
        paired[key][case["donor"]] = case, row
    check(paired.keys() == expected.keys(), "transfer inventory")
    exports = {}
    with (HERE / stage / "directions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["table"], int(row["clause"]), int(row["from"][-1]), int(row["to"][-1])
            check((key, row["arm"]) not in exports, "duplicate CSV")
            exports[key, row["arm"]] = row
    fresh = {}
    original = opposite = 0
    for key, donors in paired.items():
        scores = {}
        for label in sorted(labels):
            x = outcome((donors[0], donors[1]), label, *key[2:])
            line = exports.pop((key, label))
            check([x["old"], x["target"], x["others"], x["full"]] ==
                  [int(line[k]) for k in ("old_of_4", "target_of_4", "untouched_of_8", "full")], key)
            scores[label] = x
        fresh[key] = scores
        c = scores["copy"]
        if not c["flips"] and not c["tied"] and c["collapse"]:
            case, row = donors[0]
            kept = actions(case, row["cells"]["copy"])[key[-1]][0] == policy(case)[0][key[-1]]
            original += int(kept)
            opposite += int(not kept)
    check(not exports and len(fresh) == data["directions"]
          and len(paired)*16*len(labels) == read(HERE / stage / "closed.json")["judgments"], "transfer budget")
    verified = verified_scores(fresh, data)
    check(original+opposite == data["composition"].get("collapse", 0), "copy flags")
    summary = dict(qualified_endpoints=qualified, directions=len(fresh), arms=len(labels),
                   choices=16*len(fresh)*len(labels), copy=verified["copy"], repeated_fits=len(repeated),
                   identical_cells=2*len(paired)*len(repeated), collapse_kept=original, collapse_changed=opposite)
    if stage == "screen":
        summary["verified_fits"] = audit_selection(fresh, expected, cases)
    else:
        summary.update(**decisions(verified, data))
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("screen", "fit", "evaluate"))
    print(json.dumps(audit(cli.parse_args().stage), indent=2, sort_keys=True, default=str))
