"""Second implementation from six report lines, native logits and literal protocol values.

This verifier does not import the experiment's panel, selection, training or scoring code.
"""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import permutations
import json
from math import exp, log1p
from pathlib import Path
from statistics import mean

from provenance.active_edit_20261217.audit import actions, check, hashed, policy, read, records, signal
from provenance.donor_selection_20261217.audit import check_scores, tag, unit_id

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "donor_selection_20261217"
POOLS = ("fir", "yew", "bay")
SEEDS = range(121711, 121719)
METHODS = ("active", "random", "matched", "within", "single", "uniform")


def intake(path):
    bank = {c["id"]: c for c in read(path / "candidates.json")["cases"]}
    endpoints, cells = defaultdict(dict), {}
    for row in records(path / "qualification"):
        case = bank[row["id"]]
        initial, default = policy(case)
        for edit in range(4):
            cell = row["cells"][f"set{edit}"]
            choices = actions(case, cell)
            ok = all(p == [default if r == edit else initial[r]] * 2 for r, p in enumerate(choices))
            endpoints[case["table"], case["clause"], edit][case["donor"]] = ok
            cells[case["id"], edit] = cell
    check(len(bank) == 96 and len(cells) == 384 and len(endpoints) == 192
          and all(set(pair) == {0, 1} for pair in endpoints.values()), path)
    passed = {key for key, tested in endpoints.items() if all(tested.values())}
    ledger = read(path / "qualified.json")
    listed = {(v["table"], v["clause"], int(v["op"][-1])): v["eligible"] for v in ledger["endpoints"]}
    check(len(ledger["endpoints"]) == 192 and listed == {k: k in passed for k in endpoints}, path)
    eligible = {(t, c, i, j) for t, c, i in passed for j in range(4) if j != i and (t, c, j) in passed}
    actual = {(u["table"], u["clause"], int(u["recipient_op"][-1]), int(u["source_op"][-1]))
              for u in ledger["units"]}
    check(eligible == actual and len(ledger["units"]) == len(actual), path)
    return bank, cells, eligible, len(passed)


def read_bank(stage):
    cases, teachers, expected, eligible = {}, {}, {}, 0
    blocks = ([f"{p}{i}" for p in POOLS for i in range(1, 6)] if stage == "screen" else
              [f"{p}{i}" for p in ("lake", "hill") for i in range(1, 7)])
    for block in blocks:
        bank, cells, keys, count = intake(HERE / block)
        check(not bank.keys() & cases.keys(), "reused report")
        cases.update(bank)
        teachers.update(cells)
        expected.update({key: block for key in keys})
        eligible += count
    if stage == "evaluate":
        # Redevelop the old failure set from direction scores without using the row-loss export.
        ledger = read(OLD / "evaluate/result.json")["arms"]
        targets = {(t, c, int(i[-1]), int(j[-1])) for label, results in ledger.items()
                   if label.endswith("_collapse") for t, c, i, j in results["retention_losses"]}
        check(len(targets) == 10 and not expected.keys() & targets, "prior retention failures")
        for p in ("east", "west"):
            for i in range(1, 7):
                path = OLD / f"{p}{i}"
                for c in read(path / "candidates.json")["cases"]:
                    if c["table"] in {k[0] for k in targets}:
                        check(c["id"] not in cases, "exposed report in fresh bank")
                        cases[c["id"]] = c
        expected.update({key: "recurrence" for key in targets})
    return cases, teachers, expected, eligible


def draw(data, seed):
    """Sort separately inside strata and build both direction IDs from each selected key."""
    def rank(key):
        return sha256(f"{seed}/{unit_id(key)}".encode()).digest()

    def pair_rank(key):
        return sha256(f"{seed}/pair/{unit_id(key)}".encode()).digest()

    def flagged(key):
        t, c, i, j = key
        return data[key] or data[t, c, j, i]

    def prefer(key):
        return not flagged(key), pair_rank(key)

    def fill(template, sort_key):
        counts = Counter(k[1:] for k in template)
        return [k for kind, n in counts.items() for k in
                sorted((e for e in pairs if e[1:] == kind), key=sort_key)[:n]]

    def expand(chosen):
        return sorted(unit_id((t, c, a, b)) for t, c, i, j in chosen for a, b in permutations((i, j)))

    pairs = [k for k in data if k[2] < k[3]]
    check(2*len(pairs) == len(data), "both directions available")
    a = sorted(pairs, key=prefer)[:6]
    d = sorted(pairs, key=pair_rank)[:6]
    return dict(active=expand(a), random=expand(d), matched=expand(fill(a, pair_rank)),
                within=expand(fill(d, prefer)),
                uniform=sorted(map(unit_id, sorted(data, key=rank)[:12])),
                single=sorted(map(unit_id, sorted(data, key=lambda k: (not data[k], rank(k)))[:12])))


def audit_selection(units, source):
    plan = read(HERE / "selection.json")
    fits = {}
    for pool in POOLS:
        flags = {}
        for key, bank in units.items():
            if source[key].startswith(pool):
                c = bank["copy"]
                flags[key] = not c["flips"] and not c["tied"] and c["collapse"]
        check({unit_id(k): flag for k, flag in flags.items()} ==
              {r["id"]: r["stable_collapse"] for r in plan["signals"][pool]}, pool)
        for seed in SEEDS:
            for m, ids in draw(flags, seed).items():
                if ids:
                    fits[f"{pool}_{seed}_{m}"] = ids
    check(fits == plan["fits"], "draws from physical answers")
    return len(fits)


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


def outcome(donors, arm, i, j):
    initial, defaults = zip(*(policy(case) for case, _ in donors), strict=True)
    check(initial[0] == initial[1] and defaults[0] != defaults[1], "opposed defaults")
    pair = [actions(case, record["cells"][arm]) for case, record in donors]
    hits = [sum(x == (defaults[d] if r == j else initial[d][r])
                for d in (0, 1) for x in pair[d][r]) for r in range(4)]
    return dict(**signal(pair, j), hits=hits, full=sum(hits) == 16, correct=sum(hits),
                old=hits[i], target=hits[j], others=sum(hits)-hits[i]-hits[j],
                retained=sum(hits)-hits[j] == 12)


def verified_scores(bank, result, exposed=False):
    base = check_scores(bank, result)
    risk = Counter(r for (*_, j), trials in bank.items() if trials["copy"]["retained"]
                   for r in range(4) if r != j)
    check(result["opportunities"] == {f"set{r}": risk[r] for r in range(4)}, "risk sets")
    for arm, totals in base.items():
        expected = result["arms"][arm]
        count = None if exposed else sum(trials[arm]["full"] and bank[t, c, j, i][arm]["full"]
                                         for (t, c, i, j), trials in bank.items() if i < j)
        lost = [(t, c, i, j) for (t, c, i, j), trials in bank.items()
                if trials["copy"]["retained"] and not trials[arm]["retained"]]
        rows = Counter(r for key in lost for r, n in enumerate(bank[key][arm]["hits"])
                       if r != key[-1] and n < 4)
        gain_tables = {k[0] for k, u in bank.items() if u[arm]["full"] and not u["copy"]["full"]}
        strict = (totals["gain"] > totals["loss"] and len(gain_tables) >= 2 and not lost) if bank else None
        check(count == expected["pair_full"] and strict == expected["criterion"]
              and expected["row_losses"] == {f"set{r}": rows[r] for r in range(4)}, arm)
        totals.update(pair_full=count, on_off=rows[2])
    return base


def decisions(scores, result):
    signals = read(HERE / "selection.json")["signals"]
    gates = {}
    for name in ("active_vs_random", "active_vs_matched", "within_vs_random", "active_vs_uniform",
                 "matched_vs_random", "active_vs_single", "random_vs_uniform", "single_vs_uniform"):
        left, right = name.split("_vs_")
        checks, reductions = [], []
        for pool in POOLS:
            c = result["comparison"]["pools"][pool]["contrasts"][name]
            if len(signals[pool]) <= 12 or not result["directions"]:
                check(c is None, name)
                checks.append(None)
                reductions.append(None)
                continue
            def delta(key):
                return sum(scores[f"{pool}_{s}_{left}"][key] - scores[f"{pool}_{s}_{right}"][key] for s in SEEDS)
            for key in ("full", "table_mean", "retention_losses", "pair_full", "on_off"):
                check(abs(float(delta(key))/8-c["differences"][key]) < 1e-12, (pool, name, key))
            passes = delta("full") > 0 and delta("table_mean") > 0 and delta("retention_losses") <= 0
            check(passes == c["criterion"], (pool, name))
            checks.append(passes)
            reductions.append(delta("on_off") < 0)
        gates[name] = all(checks) if None not in checks else None
        if name == "active_vs_single":
            reduction = all(reductions) if None not in reductions and result["opportunities"]["set2"] else None
    primary = gates["active_vs_random"]
    verdicts = dict(primary=primary, both_random=primary and gates["active_vs_uniform"],
                    ranking=gates["active_vs_matched"] and gates["within_vs_random"], reduction=reduction)
    check(all(result["comparison"][k] == v for k, v in verdicts.items()), "comparison gates")
    return verdicts


def audit(stage):
    if stage == "fit":
        return fit_audit()
    data = read(HERE / stage / "result.json")
    cases, _, expected, qualified = read_bank(stage)
    check(qualified == data["coverage"]["qualified"], "number of eligible endpoints")
    labels = set(data["arms"])
    paired, previous = defaultdict(dict), {}
    if stage == "evaluate":
        check(labels == {"copy", "layerwise_4", *read(HERE / "selection.json")["fits"]}, "missing arm")
        for row in records(OLD / "evaluate"):
            if row["id"] in cases and tag(cases[row["id"]], row) in expected:
                previous[row["id"], row["recipient_op"], row["source_op"]] = row["cells"]
    for row in records(HERE / stage):
        case = cases[row["id"]]
        key = tag(case, row)
        check(case["donor"] not in paired[key] and row["bank"] == expected[key] and set(row["cells"]) == labels, key)
        if expected[key] == "recurrence":
            ref = previous.pop((row["id"], row["recipient_op"], row["source_op"]))
            check(all(row["cells"][arm] == ref[arm] for arm in ("copy", "layerwise_4")), key)
        paired[key][case["donor"]] = case, row
    check(paired.keys() == expected.keys() and not previous, "transfer inventory")
    exports = {}
    with (HERE / stage / "directions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["table"], int(row["clause"]), int(row["from"][-1]), int(row["to"][-1])
            check((key, row["arm"]) not in exports, "duplicate CSV")
            exports[key, row["arm"]] = row
    fresh, sentinel = {}, {}
    for key, donors in paired.items():
        scores = {}
        for label in sorted(labels):
            x = outcome((donors[0], donors[1]), label, *key[2:])
            line = exports.pop((key, label))
            check([x["old"], x["target"], x["others"], x["full"]] ==
                  [int(line[k]) for k in ("old_of_4", "target_of_4", "untouched_of_8", "full")], key)
            scores[label] = x
        (sentinel if expected[key] == "recurrence" else fresh)[key] = scores
    check(not exports and len(fresh) == data["directions"]
          and len(paired)*16*len(labels) == read(HERE / stage / "closed.json")["judgments"], "transfer budget")
    verified = verified_scores(fresh, data)
    summary = dict(qualified_endpoints=qualified, directions=len(fresh), arms=len(labels),
                   choices=16*len(fresh)*len(labels), copy=verified["copy"], sentinel_directions=len(sentinel))
    if stage == "screen":
        summary["verified_fits"] = audit_selection(fresh, expected)
    else:
        check(len(sentinel) == 10, "ten exposed directions kept separate")
        old = verified_scores(sentinel, data["sentinel"], exposed=True)
        summary.update(**decisions(verified, data), sentinel_copy=old["copy"],
                       sentinel_choices=len(sentinel)*16*len(labels))
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("screen", "fit", "evaluate"))
    print(json.dumps(audit(cli.parse_args().stage), indent=2, sort_keys=True, default=str))
