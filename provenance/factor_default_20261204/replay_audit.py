"""Independently replay a factorized default readout from immutable text and scores."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.relay_distillation.pilot_panel import OPERATIONS, render, tables

OLD = ROOT / "provenance/role_stages_20261204"
RAW = OLD / "readout/predictions.jsonl.gz"
RAW_SHA = "87346295ae367f57726fe807b8b8500111da502a906e228f5ba2653fd91f36b3"
CAPTURE_SHA = "b2dcb7e21fff4c7f2b9f5b0a033dc0f7adce67f3bff02f0041954ef6d5ba6b09"
OPS = ("pre", *OPERATIONS)
GROUPS = {"pre": ("pre",), "noop": ("noop",), "set": OPS[2:]}
ORDER = ("fitted", "reversed")
COORD = ("display", "table", "form", "op", "clause", "donor")
PRIOR_SCORES = {"stage": "direct", "clause_order": "last_default",
                "capture_reader": "capture_direct", "cross_clause": "cross_clause_direct"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def coordinate(row):
    return tuple(row[k] for k in COORD)


def parse_rendered(text, options):
    """Use actual clause words and literal menu names irrespective of donor metadata."""
    pattern = re.compile("|".join(re.escape(opt) for opt in options))
    found = pattern.findall(text)
    check(Counter(found) == Counter({opt: 3 for opt in options}), "Unequal action mentions")
    roles = text.splitlines()[-2:]
    check(all(len(pattern.findall(r)) == 1 for r in roles), "Ambiguous terminal role clauses")
    default_lines = [line for line in roles if re.search(r"\b(?:default|normally)\b", line, re.I)]
    alternate_lines = [line for line in roles if re.search(r"\balternative\b", line, re.I)]
    check(len(default_lines) == len(alternate_lines) == 1 and default_lines != alternate_lines,
          "Could not distinguish the two role clauses")
    final_name = options.index(found[-1])
    is_default = int(roles[-1] == default_lines[0])
    correct = options.index(pattern.findall(default_lines[0])[0])
    check((final_name if is_default else 1 - final_name) == correct, "Text rule fails")
    return final_name, is_default, correct


def source_truth():
    closure = OLD / "capture/closed.json"
    path = OLD / "capture/states.json"
    check(digest(closure) == CAPTURE_SHA, "Wrong source capture")
    check(digest(path) == json.loads(closure.read_bytes())["states_sha256"], "State list changed")
    states = json.loads(path.read_bytes())
    bank = {t["id"]: t for t in tables("train")}
    result, forks = {}, {}
    for i, r in enumerate(states):
        display, table, form, op, clause, donor = key = coordinate(r)
        check(key not in result and r["index"] == i and display in ORDER and op in OPS,
              "State coordinate is inconsistent")
        t = bank[table]
        check(t["menu"] == r["menu"], "State has incorrect action menu")
        fork = display, table, form, clause, donor
        if fork not in forks:
            ordering = t["display"] if display == "fitted" else t["display"][::-1]
            text = render(t, form, donor, clause, ordering)
            factors = parse_rendered(text, t["options"])
            check(factors[1:] == (clause, donor), "Read labels disagree with rendered source")
            forks[fork] = sha256(text.encode()).hexdigest(), factors
        text_hash, factors = forks[fork]
        check(text_hash == r["text_sha256"], "Reconstructed source differs from actual model input")
        check(all(opt not in OPERATIONS.get(op, "") for opt in t["options"]),
              "Edit changes the last mentioned action name")
        result[key] = (r["index"], r["state_sha256"], *factors)
    check(len(forks) == 256 and len(result) == 1536, "Missing captures")
    return result


def bit(score):
    check(isfinite(score), "Nonfinite signed readout")
    return None if score == 0 else int(score > 0)


def compose(name, role):
    if name is None or role is None:
        return None
    return name if role else 1 - name


def indicators(row, truth):
    name, role, correct = truth
    a, b = bit(row["last_name"]), bit(row["last_default"])
    guess = compose(a, b)
    if guess is None:
        error = "tie"
    elif a != name and b != role:
        error = "both_wrong"
    elif a != name:
        error = "name_only_wrong"
    elif b != role:
        error = "role_only_wrong"
    else:
        error = "both_correct"
    check((guess == correct) == (error in {"both_correct", "both_wrong"}), "Wrong error attribution")
    return {
        "direct": bit(row["direct"]) == correct,
        "composed": guess == correct,
        "name": a == name,
        "role": b == role,
        "oracle_name": compose(name, b) == correct,
        "oracle_role": compose(a, role) == correct,
    }, error


def load(path):
    truth = source_truth()
    cases, scores, errors = {}, {}, {}
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            key = coordinate(row)
            check(key not in cases and row["held_table"] == row["table"], "Unexpected test table")
            idx, state_hash, *targets = truth[key]
            check(row["index"] == idx and row["state_sha256"] == state_hash, "Wrong source features")
            cases[key], errors[key] = indicators(row, targets)
            scores[key] = {v: row[v] for v in PRIOR_SCORES.values()}
    check(cases.keys() == truth.keys(), "Incomplete factor predictions")
    check(digest(RAW) == RAW_SHA, "Wrong historical readout")
    seen = set()
    with gzip.open(RAW, "rt") as stream:
        for line in stream:
            old = json.loads(line)
            if old["split"] != "test" or old["method"] not in PRIOR_SCORES:
                continue
            key = coordinate(old)
            method = PRIOR_SCORES[old["method"]]
            check((key, method) not in seen and scores[key][method] == old["score"],
                  "Previously evaluated readout did not reproduce")
            seen.add((key, method))
    check(len(seen) == 4 * len(cases), "Incomplete prior score comparison")
    return cases, errors, len(seen)


def overlap(direct, composed):
    return dict(both=sum(i and j for i, j in zip(direct, composed, strict=True)),
                direct_only=sum(i and not j for i, j in zip(direct, composed, strict=True)),
                composed_only=sum(not i and j for i, j in zip(direct, composed, strict=True)),
                neither=sum(not i and not j for i, j in zip(direct, composed, strict=True)))


def count_panel(keys, cases, errors, displays):
    groups = defaultdict(list)
    for key in keys:
        _, table, form, op, _, _ = key
        groups[table, form, op].append(key)
    check(all(len(v) == 4 * len(displays) for v in groups.values()), "Incomplete matched unit")
    methods = tuple(next(iter(cases.values())))
    strict = {method: [all(cases[k][method] for k in unit) for unit in groups.values()]
              for method in methods}
    singles = {method: [cases[k][method] for k in keys] for method in methods}
    return dict(
        states=len(keys), units=len(groups),
        single_correct={m: sum(x) for m, x in singles.items()},
        strict_correct={m: sum(x) for m, x in strict.items()},
        paired_single=overlap(singles["direct"], singles["composed"]),
        paired_strict=overlap(strict["direct"], strict["composed"]),
        factor_errors={cat: sum(errors[k] == cat for k in keys)
                       for cat in ("both_correct", "both_wrong", "name_only_wrong", "role_only_wrong", "tie")},
    )


def verify_report(audit, result):
    checked = 0
    for st, by_display in audit["panels"].items():
        primary = result["panels"]["stage"][st]
        for display, independent in by_display.items():
            joint = display == "+".join(ORDER)
            actual = primary["same_units_both_displays"] if joint else primary["displays"][display]["overall"]
            expected = {
                "units": independent["units"],
                "direct": independent["strict_correct"]["direct"],
                "composed": independent["strict_correct"]["composed"],
                "both": independent["paired_strict"]["both"],
                "gained": independent["paired_strict"]["composed_only"],
                "lost": independent["paired_strict"]["direct_only"],
                "neither": independent["paired_strict"]["neither"],
            }
            for k, v in expected.items():
                check(actual[k] == v, f"{st}/{display}/{k} differs")
                checked += 1
            if joint:
                continue
            errors = independent["factor_errors"]
            expected_errors = dict(both_correct=errors["both_correct"], name_wrong=errors["name_only_wrong"],
                                   role_wrong=errors["role_only_wrong"], both_wrong_cancel=errors["both_wrong"],
                                   tie=errors["tie"])
            check(expected_errors == actual["individual"]["errors"], "Factor error decomposition differs")
            checked += 1
            for method in ("composed", "direct", "name", "role"):
                check(independent["single_correct"][method] == actual["individual"]["correct"][method],
                      "Single-state endpoint differs")
                checked += 1
    return checked


def replay(path):
    cases, errors, prior_matches = load(path)
    out = {}
    for stage, ops in GROUPS.items():
        out[stage] = {}
        for displays in [(ORDER[0],), (ORDER[1],), ORDER]:
            keys = [k for k in cases if k[0] in displays and k[3] in ops]
            out[stage]["+".join(displays)] = count_panel(keys, cases, errors, displays)
    return dict(predictions_sha256=digest(path), capture_sha256=CAPTURE_SHA,
                previous_predictions_sha256=RAW_SHA, previous_scores_matched=prior_matches,
                parsed_forks=256, source_sha256_matches=1536, panels=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--recorded", type=Path, help="Check the primary scores against an independently generated report")
    args = parser.parse_args()
    results = replay(args.predictions)
    if args.recorded:
        results["matched_primary_counts"] = verify_report(results, json.loads(args.recorded.read_bytes()))
    print(json.dumps(results, indent=2, sort_keys=True, allow_nan=False))
