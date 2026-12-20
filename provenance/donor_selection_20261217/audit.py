"""Independent check from the literal reports, logits and fixed protocol, without the study scorer."""

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json
from math import exp, log1p
from pathlib import Path
from statistics import mean

from provenance.active_edit_20261217.audit import actions, analyze, check, hashed, outcome, policy, read, records

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "active_edit_20261217"
POOLS = ("ash", "elm", "oak")
SEEDS = range(121711, 121719)
METHODS = ("collapse", "random", "matched", "within", "flip")
SENTINEL = "word-transfer-boards-10"


def blocks(stage):
    if stage == "screen":
        return [f"{p}{i}" for p in POOLS for i in range(1, 6)]
    return [f"{p}{i}" for p in ("east", "west") for i in range(1, 7)] + ["boards"]


def intake(block):
    path = (OLD / "test4") if block == "boards" else HERE / block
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
          and all(set(pair) == {0, 1} for pair in endpoints.values()), block)
    eligible = defaultdict(list)
    for (table, clause, edit), outcomes in endpoints.items():
        if all(outcomes.values()):
            eligible[table, clause].append(edit)
    ledger = read(path / "qualified.json")
    check(len(ledger["endpoints"]) == 192 and all(
        e["eligible"] == all(endpoints[e["table"], e["clause"], int(e["op"][-1])].values())
        for e in ledger["endpoints"]), block)
    expected = {(t, c, i, j) for (t, c), edits in eligible.items() for i, j in permutations(edits, 2)}
    actual = {(u["table"], u["clause"], int(u["recipient_op"][-1]), int(u["source_op"][-1]))
              for u in ledger["units"]}
    check(expected == actual and len(ledger["units"]) == len(actual), block)
    if block == "boards":
        expected = {key for key in expected if key[0] == SENTINEL}
    return bank, cells, expected, sum(map(len, eligible.values()))


def read_bank(stage):
    cases, teachers, expected, eligible = {}, {}, {}, 0
    for block in blocks(stage):
        bank, cells, keys, count = intake(block)
        check(not bank.keys() & cases.keys(), "reused report")
        cases.update(bank)
        teachers.update(cells)
        expected.update({key: block for key in keys})
        if block != "boards":
            eligible += count
    return cases, teachers, expected, eligible


def tag(case, record):
    return (case["table"], case["clause"], int(record["recipient_op"][-1]), int(record["source_op"][-1]))


def unit_id(key):
    table, clause, i, j = key
    return f"{table}-c{clause}-d0:0:set{i}:set{j}"


def draws(points):
    """Build the quota controls by drawing separately in each stratum."""
    selections = {}
    for seed in SEEDS:
        def priority(uid):
            return sha256(f"{seed}/{uid}".encode()).digest()

        def focus(uid):
            return (not points[uid]["stable_collapse"], priority(uid))

        def fill(template, key):
            counts = Counter(points[x]["stratum"] for x in template)
            sample = []
            for group, n in counts.items():
                sample.extend(sorted((x for x in points if points[x]["stratum"] == group), key=key)[:n])
            return sample

        natural = sorted(points, key=priority)[:12]
        active = sorted(points, key=focus)[:12]
        flip = sorted(points, key=lambda x: (-points[x]["flips"], priority(x)))[:12]
        for method, ids in zip(METHODS, (active, natural, fill(active, priority), fill(natural, focus), flip),
                               strict=True):
            if ids:
                selections[f"{seed}_{method}"] = sorted(ids)
    return selections


def verify_draws(all_units, expected):
    plan = read(HERE / "selection.json")
    fits = {}
    for pool in POOLS:
        points = {}
        for key, block in expected.items():
            if not block.startswith(pool):
                continue
            c = all_units[key]["copy"]
            stable = not c["flips"] and not c["tied"]
            uid = unit_id(key)
            points[uid] = dict(id=uid, stratum=f"{key[1]}/set{key[2]}/set{key[3]}",
                               stable_collapse=stable and c["collapse"], stable_other_split=stable and c["split"],
                               flips=c["flips"], tied_pairs=c["tied"])
        check(points == {s["id"]: s for s in plan["signals"][pool]}, pool)
        fits.update({f"{pool}_{key}": values for key, values in draws(points).items()})
    check(fits == plan["fits"], "all paired draws")
    return len(fits)


def fit_audit():
    """Recover all initial objective values from the actual intact signs and physical copy logits."""
    scores = defaultdict(list)
    cases, teachers, _, _ = read_bank("screen")
    for record in records(HERE / "screen"):
        rid = record["id"]
        key = tag(cases[rid], record)
        target = {q["prompt_sha256"]: 1 if q["a"] > q["b"] else -1
                  for q in teachers[rid, key[-1]]["judgments"]}
        for q in record["cells"]["copy"]["judgments"]:
            signed = target[q["prompt_sha256"]] * (q["a"] - q["b"])
            scores[unit_id(key)].append(log1p(exp(1-signed)))
    check(all(len(x) == 16 for x in scores.values()), "both donors in loss")
    draws = read(HERE / "selection.json")["fits"]
    traces = read(HERE / "fit/traces.json")
    closed = read(HERE / "fit/closed.json")
    check(draws.keys() == traces.keys() == closed["budgets"].keys()
          and hashed(HERE / "fit/traces.json") == closed["traces_sha256"], "fit inventory")
    errors = []
    for model, chosen in draws.items():
        expected = mean(v for uid in chosen for v in scores[uid])
        trace = traces[model]
        gap = abs(expected - trace[0]["loss_before"])
        check([t["step"] for t in trace] == [1, 2, 3, 4] and gap < 1e-5, model)
        check(closed["budgets"][model]["training_choices"] == 64*len(chosen), model)
        errors.append(gap)
    return dict(models=len(draws), max_abs_initial_loss_error=max(errors, default=None),
                distinct_batches=len({tuple(x) for x in draws.values()}))


def check_scores(bank, result):
    scores = {}
    for label, recorded in result["arms"].items():
        totals = analyze(bank, label)
        table_hits = defaultdict(list)
        for key, trial in bank.items():
            table_hits[key[0]].append(trial[label]["full"])
        perfect = sorted(t for t, hits in table_hits.items() if all(hits))
        shares = [Fraction(sum(hits), len(hits)) for hits in table_hits.values()]
        macro = mean(shares) if shares else None
        check(all(totals[k] == recorded[k] for k in ("old", "target", "others", "full", "correct",
                                                     "gain", "loss", "retained"))
              and totals["retention_losses"] == len(recorded["retention_losses"])
              and recorded["complete_tables"] == perfect
              and (macro is None and recorded["table_mean"] is None
                   or macro is not None and abs(float(macro)-recorded["table_mean"]) < 1e-12), label)
        scores[label] = dict(**totals, table_mean=macro)
    return scores


def check_effects(scores, result):
    n = {p: len(s) for p, s in read(HERE / "selection.json")["signals"].items()}
    report = result["comparison"]
    conclusions = []
    for contrast in ("collapse_vs_random", "collapse_vs_matched", "within_vs_random",
                     "collapse_vs_flip", "matched_vs_random"):
        left, right = contrast.split("_vs_")
        tests = []
        for pool in POOLS:
            reference = report["pools"][pool]["contrasts"][contrast]
            if n[pool] <= 12 or not result["directions"]:
                check(reference is None, (pool, contrast))
                tests.append(None)
                continue
            def overall(arm, metric):
                return sum(scores[f"{pool}_{seed}_{arm}"][metric] for seed in SEEDS)
            delta = [overall(left, k)-overall(right, k) for k in ("full", "table_mean", "retention_losses")]
            for k, d in zip(("full", "table_mean", "retention_losses"), delta, strict=True):
                check(abs(reference["differences"][k]-float(d)/len(SEEDS)) < 1e-12, (contrast, pool, k))
            passed = delta[0] > 0 and delta[1] > 0 and delta[2] <= 0
            check(passed == reference["criterion"], (pool, contrast))
            tests.append(passed)
        conclusions.append(all(tests) if None not in tests else None)
    within = all(conclusions[1:3]) if None not in conclusions[1:3] else None
    check(report["primary"] == conclusions[0] and report["ranking"] == within, "decisions")
    return dict(primary=conclusions[0], ranking=within)


def audit(stage):
    if stage == "fit":
        return fit_audit()
    data = read(HERE / stage / "result.json")
    cases, _, expected, qualified = read_bank(stage)
    check(qualified == data["coverage"]["qualified"], "number of eligible endpoints")
    labels = set(data["arms"])
    paired = defaultdict(dict)
    previous = {}
    if stage == "evaluate":
        for row in records(OLD / stage):
            if row["id"].startswith(SENTINEL+"-"):
                previous[row["id"], row["recipient_op"], row["source_op"]] = row["cells"]
    for row in records(HERE / stage):
        case = cases[row["id"]]
        key = tag(case, row)
        check(case["donor"] not in paired[key] and row["bank"] == expected[key]
              and set(row["cells"]) == labels, key)
        if key[0] == SENTINEL:
            ref = previous.pop((row["id"], row["recipient_op"], row["source_op"]))
            check(all(row["cells"][arm] == ref[arm] for arm in ("copy", "layerwise_4")), key)
        paired[key][case["donor"]] = (case, row)
    check(paired.keys() == expected.keys() and not previous, "transfer inventory")
    exports = {}
    with (HERE / stage / "directions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["table"], int(row["clause"]), int(row["from"][-1]), int(row["to"][-1])
            check((key, row["arm"]) not in exports, "duplicate CSV")
            exports[key, row["arm"]] = row
    fresh, boards = {}, {}
    for key, donors in paired.items():
        (c, a), (d, b) = donors[0], donors[1]
        scores = {}
        for label in sorted(labels):
            x = outcome((c, d), (a["cells"][label], b["cells"][label]), *key[2:])
            line = exports.pop((key, label))
            check([x["old"], x["target"], x["others"], x["full"]] ==
                  [int(line[k]) for k in ("old_of_4", "target_of_4", "untouched_of_8", "full")], key)
            scores[label] = x
        (boards if key[0] == SENTINEL else fresh)[key] = scores
    check(not exports and len(fresh) == data["directions"]
          and len(paired)*16*len(labels) == read(HERE / stage / "closed.json")["judgments"], "transfer budget")
    verified = check_scores(fresh, data)
    summary = dict(qualified_endpoints=qualified, directions=len(fresh), arms=len(labels),
                   choices=16*len(fresh)*len(labels), copy=verified["copy"], sentinel_directions=len(boards))
    if stage == "screen":
        summary["verified_fits"] = verify_draws(fresh, expected)
    else:
        check(len(boards) == 6, "six exposed directions kept separate")
        sentinel = check_scores(boards, data["sentinel"])
        summary.update(**check_effects(verified, data), sentinel_copy=sentinel["copy"],
                       sentinel_choices=len(boards)*16*len(labels))
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("screen", "fit", "evaluate"))
    print(json.dumps(audit(cli.parse_args().stage), indent=2, sort_keys=True, default=str))
