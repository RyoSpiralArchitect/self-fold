"""Second implementation. Read the six report lines and A/B logits without importing a scorer."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
WORLDS = ("OFF/OFF", "OFF/ON", "ON/OFF", "ON/ON")
ROWS = tuple(range(4))
ARMS = ("active", "random", "matched")
STAGES = {"replicate": ("rep", 4), "screen": ("pool", 6), "evaluate": ("test", 6)}
KINDS = ("order_flip", "tie_only", "stable_donor_error", "consistent")


def check(ok, where):
    if not ok:
        raise ValueError(f"Audit mismatch at {where}")


def read(path):
    return json.loads(path.read_bytes())


def hashed(path):
    return sha256(path.read_bytes()).hexdigest()


def records(folder):
    closed = read(folder / "closed.json")
    path = folder / "records.jsonl.gz"
    check(hashed(path) == closed["records_sha256"], path)
    with gzip.open(path, "rt") as lines:
        for line in lines:
            yield json.loads(line)


def policy(case):
    lines = case["text"].splitlines()
    check(len(lines) == 6 and sha256(case["text"].encode()).hexdigest() == case["text_sha256"], case["id"])
    by_world = {}
    for sentence in lines[:4]:
        name, world = sentence.removesuffix(".").split(" applies at ")
        by_world[world] = name
    roles = {}
    for sentence in lines[4:]:
        action, role = sentence.removesuffix(".").split(" is the ")
        roles[role] = action
    options = case["options"]
    initial = tuple(by_world[world] for world in WORLDS)
    default = roles["default"]
    check(list(roles)[0] == ("alternative" if case["clause"] else "default")
          and set(roles.values()) == set(options)
          and default == options[case["donor"]]
          and initial == tuple(options[x] for x in case["rows"]), case["id"])
    return initial, default


def actions(case, cell):
    picked = {}
    for q in cell["judgments"]:
        r, o = q["row"], q["order"]
        options = case["options"][::1 if o == 0 else -1]
        text = (f"Which action does the policy assign to {WORLDS[r]}?\n"
                f"A. {options[0]}\nB. {options[1]}\nAnswer with A or B.")
        check(sha256(text.encode()).hexdigest() == q["prompt_sha256"]
              and math.isfinite(q["a"]) and math.isfinite(q["b"]) and (r, o) not in picked, case["id"])
        picked[r, o] = (None if q["a"] == q["b"] else options[0] if q["a"] > q["b"] else options[1])
    check(len(picked) == 8, case["id"])
    return [[picked[r, 0], picked[r, 1]] for r in ROWS]


def check_intake(block):
    path = ROOT / block
    bank = read(path / "candidates.json")
    cases = {c["id"]: c for c in bank["cases"]}
    endpoints = defaultdict(list)
    for row in records(path / "qualification"):
        case = cases[row["id"]]
        initial, default = policy(case)
        for edit in ROWS:
            decisions = actions(case, row["cells"][f"set{edit}"])
            correct = all(pair == [default if r == edit else initial[r]] * 2 for r, pair in enumerate(decisions))
            endpoints[case["table"], case["clause"], edit].append(correct)
    check(len(cases) == 96 and len(endpoints) == 192 and all(len(v) == 2 for v in endpoints.values()), block)
    eligible = defaultdict(list)
    for (table, clause, edit), outcomes in endpoints.items():
        if all(outcomes):
            eligible[table, clause].append(edit)
    ledger = read(path / "qualified.json")
    check(all(e["eligible"] == all(endpoints[e["table"], e["clause"], int(e["op"][-1])])
              for e in ledger["endpoints"]), block)
    expected = {(table, clause, i, j) for (table, clause), edits in eligible.items()
                for i, j in permutations(edits, 2)}
    actual = {(u["table"], u["clause"], int(u["recipient_op"][-1]), int(u["source_op"][-1]))
              for u in ledger["units"]}
    check(expected == actual and len(ledger["units"]) == len(actual), block)
    return cases, expected, sum(map(len, eligible.values()))


def signal(pair, j):
    """Can use only physical decisions and j. A tie cannot count as a reversal."""
    flips = sum(None not in p and p[0] != p[1] for donor in pair for p in donor)
    tied = sum(None in p for donor in pair for p in donor)
    collapse = any(pair[0][j][o] == pair[1][j][o] for o in (0, 1))
    split = any(pair[0][r][o] != pair[1][r][o] for r in ROWS if r != j for o in (0, 1))
    kind = KINDS[0] if flips else KINDS[1] if tied else KINDS[2] if collapse or split else KINDS[3]
    return dict(flips=flips, tied=tied, kind=kind, collapse=collapse, split=split)


def outcome(cases, cells, i, j):
    pair = [actions(case, cell) for case, cell in zip(cases, cells, strict=True)]
    original, defaults = zip(*(policy(case) for case in cases), strict=True)
    check(original[0] == original[1] and defaults[0] != defaults[1], "opposed reports")
    hits = [sum(x == (defaults[d] if r == j else original[d][r])
                for d in (0, 1) for x in pair[d][r]) for r in ROWS]
    stable = signal(pair, j)
    check(sum(hits) < 16 or stable["kind"] == KINDS[3], "unstable success")
    return dict(**stable, full=sum(hits) == 16, correct=sum(hits), old=hits[i], target=hits[j],
                others=sum(hits)-hits[i]-hits[j], retained=sum(hits)-hits[j] == 12)


def analyze(bank, label):
    values = [u[label] for u in bank.values()]
    counts = Counter(x["kind"] for x in values)
    failed = sum(not x["full"] for x in values)
    stable = [x for x in values if not x["full"] and x["kind"] in KINDS[2:]]
    base = {k: [u[label] for u in bank.values() if u["copy"]["kind"] == k and not u["copy"]["full"]]
            for k in KINDS}
    return dict(full=len(values)-failed, failed=failed, correct=sum(x["correct"] for x in values),
                old=sum(x["old"] == 4 for x in values), target=sum(x["target"] == 4 for x in values),
                others=sum(x["others"] == 8 for x in values), retained=sum(x["retained"] for x in values),
                retention_losses=sum(u["copy"]["retained"] and not u[label]["retained"] for u in bank.values()),
                gain=sum(not u["copy"]["full"] and u[label]["full"] for u in bank.values()),
                loss=sum(u["copy"]["full"] and not u[label]["full"] for u in bank.values()),
                order_flip=counts[KINDS[0]], tie_only=counts[KINDS[1]],
                stable_fail=len(stable), stable_donor_error=counts[KINDS[2]],
                stable_target_collapse=sum(x["collapse"] for x in stable),
                stable_non_target_split=sum(x["split"] for x in stable),
                consistent_fail=sum(x["kind"] == KINDS[3] for x in stable),
                repaired={k: sum(x["full"] for x in v) for k, v in base.items()})


def audit_selection(banks):
    selection = read(ROOT / "selection.json")
    expected = {}
    for pool, blocks in (("north", ("pool1", "pool2", "pool3")), ("south", ("pool4", "pool5", "pool6"))):
        scores, groups = {}, {}
        for block in blocks:
            for (table, clause, i, j), by_model in banks[block].items():
                uid = f"{table}-c{clause}-d0:0:set{i}:set{j}"
                scores[uid] = by_model["copy"]["flips"]
                groups[uid] = clause, i, j
        k = min(12, len(scores))
        if not k:
            continue
        for seed in range(121701, 121707):
            def priority(uid):
                return sha256(f"{seed}/{uid}".encode()).digest()
            active = sorted(scores, key=lambda uid: (-scores[uid], priority(uid)))[:k]
            rand = sorted(scores, key=priority)[:k]
            quota = Counter(groups[uid] for uid in active)
            matched = []
            for group, n in quota.items():
                matched.extend(sorted((uid for uid in groups if groups[uid] == group), key=priority)[:n])
            for method, ids in zip(ARMS, (active, rand, matched), strict=True):
                expected[f"{pool}_{seed}_{method}"] = sorted(ids)
    check(expected == selection["fits"], "active, random and matched acquisition")
    return len(expected)


def audit(stage):
    prefix, count = STAGES[stage]
    inputs, candidates, endpoints = {}, set(), 0
    blocks = {}
    for n in range(1, count+1):
        block = prefix + str(n)
        cases, expected, qualified = check_intake(block)
        check(not candidates.intersection(expected), "duplicate direction")
        inputs.update(cases)
        candidates.update(expected)
        endpoints += qualified
        blocks[block] = {}
    folder = ROOT / stage
    outputs = read(folder / "result.json")
    labels = set(outputs["arms"])
    paired = defaultdict(dict)
    for r in records(folder):
        case = inputs[r["id"]]
        tag = (case["table"], case["clause"], int(r["recipient_op"][-1]), int(r["source_op"][-1]))
        check(case["donor"] not in paired[tag] and set(r["cells"]) == labels, tag)
        paired[tag][case["donor"]] = (case, r)
    check(set(paired) == candidates and outputs["coverage"]["qualified"] == endpoints, "eligible transfers")
    all_units = {}
    exports = {}
    with (folder / "directions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            tag = row["table"], int(row["clause"]), int(row["from"][-1]), int(row["to"][-1])
            check((tag, row["arm"]) not in exports, "duplicate CSV")
            exports[tag, row["arm"]] = row
    for tag, donors in paired.items():
        i, j = tag[2:]
        (a, first), (b, second) = donors[0], donors[1]
        check(first["bank"] == second["bank"], tag)
        by_model = {}
        for label in sorted(labels):
            x = outcome((a, b), (first["cells"][label], second["cells"][label]), i, j)
            line = exports.pop((tag, label))
            check([x["old"], x["target"], x["others"], x["full"]] ==
                  [int(line[k]) for k in ("old_of_4", "target_of_4", "untouched_of_8", "full")], tag)
            by_model[label] = x
        blocks[first["bank"]][tag] = by_model
        all_units[tag] = by_model
    check(not exports, "CSV surplus")
    result = dict(qualified_endpoints=endpoints, directions=len(all_units), tables=len({x[0] for x in all_units}),
                  transfer_choices=16*len(all_units)*len(labels), arms={})
    check(result["transfer_choices"] == read(folder / "closed.json")["judgments"], "transfer budget")
    for label in sorted(labels):
        verified = analyze(all_units, label)
        recorded = outputs["arms"][label]
        check(all(verified[k] == recorded[k] for k in ("old", "target", "others", "full", "correct",
                                                       "gain", "loss", "retained"))
              and verified["retention_losses"] == len(recorded["retention_losses"]), label)
        if all_units:
            by_table = defaultdict(list)
            for tag, u in all_units.items():
                by_table[tag[0]].append(u[label]["full"])
            check(mean(mean(v) for v in by_table.values()) == recorded["table_mean"], label)
        result["arms"][label] = verified
    if stage == "screen":
        result["verified_draws"] = audit_selection(blocks)
        for pool, names in (("north", ("pool1", "pool2", "pool3")), ("south", ("pool4", "pool5", "pool6"))):
            result[pool] = analyze({k: v for n in names for k, v in blocks[n].items()}, "copy")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=STAGES)
    print(json.dumps(audit(cli.parse_args().stage), sort_keys=True, indent=2))
