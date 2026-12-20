"""Replay the complementary-table role diagnostic from each held-out scalar score."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.relay_distillation.pilot_panel import render, tables

OPS = ("pre", "noop", "set0", "set1", "set2", "set3")
DISPLAYS = ("fitted", "reversed")
STAGES = {"pre": ("pre",), "noop": ("noop",), "set": OPS[2:]}
NATIVE = ROOT / "provenance/paired_relay_20261204/evaluation/paired-evaluation-receipts.tgz"
NATIVE_SHA = "a42231c7e31f33047ddb3b79128327d791632852c4712d6446066dabc173ce6e"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inputs():
    bank = {t["id"]: t for t in tables("train")}
    grid = set()
    for table, t in bank.items():
        forms = [f"{kind}_train{1 + t['menu'] % 2}" for kind in ("source", "faithful")]
        grid.update(product(DISPLAYS, (table,), forms, OPS, (0, 1), (0, 1)))
    require(len(grid) == 1536 and len(bank) == 16, "Expected sixteen development tables")
    return bank, grid


def read_predictions(path, grid, bank):
    tests, fits = {}, set()
    with gzip.open(path, "rt") as file:
        for line in file:
            row = json.loads(line)
            if row["method"] != "stage":
                continue
            key = tuple(row[k] for k in ("display", "table", "form", "op", "clause", "donor"))
            require(key in grid, f"Unknown primary row {key}")
            held = bank[row["held_table"]]
            observed = bank[row["table"]]
            require(row["menu"] == observed["menu"] == held["menu"], "Cross-menu fold")
            score = row["score"]
            require(isfinite(score), "Nonfinite role margin")
            if row["split"] == "fit":
                require(key[0] == "fitted" and held["mask"] == (15 ^ observed["mask"]),
                        "Expected original display of the complementary table for fitting")
                require(key not in fits, "Duplicate fitting row")
                fits.add(key)
            else:
                require(row["split"] == "test" and observed == held, "Incorrect test fold")
                require(key not in tests, "Duplicate test row")
                tests[key] = score
    require(set(tests) == grid, "Incomplete test predictions")
    require(fits == {k for k in grid if k[0] == "fitted"}, "Incomplete fitting predictions")
    return tests


def count_check(bits):
    return {"correct": sum(bits), "total": len(bits)}


def text_controls(bank):
    # Name counts and the final-mention rule are checked on the actual source, before the edit.
    score = defaultdict(list)
    for t in bank.values():
        for display, form, clause, donor in product(
            DISPLAYS, ("source", "faithful"), (0, 1), (0, 1)
        ):
            family = f"{form}_train{1 + t['menu'] % 2}"
            order = t["display"] if display == "fitted" else t["display"][::-1]
            lines = render(t, family, donor, clause, order).splitlines()
            occurrences = [i for line in lines for i, opt in enumerate(t["options"]) if opt in line]
            require(Counter(occurrences) == {0: 3, 1: 3}, "Unbalanced names")
            default = [line for line in lines if "default" in line.lower() or "normally" in line]
            require(len(default) == 1, "Could not parse the explicit role clause")
            answers = [i for i, opt in enumerate(t["options"]) if opt in default[0]]
            require(len(answers) == 1, "Ambiguous action name")
            for method, answer in (("explicit_role_clause", answers[0]),
                                   ("last_mentioned_name", occurrences[-1]), ("always_option0", 0)):
                score[method].append(answer == donor)
    return {method: count_check(bits) for method, bits in score.items()}


def native_strict(archive):
    require(sha256(archive.read_bytes()).hexdigest() == NATIVE_SHA, "Wrong native archive")
    native = {}
    with tarfile.open(archive, "r:gz") as bundle:
        for f in bundle:
            if not (f.name.startswith("evaluation/paired/") and f.name.endswith(".jsonl")):
                continue
            for line in bundle.extractfile(f):
                r = json.loads(line)
                if r["op"] != f"set{r['row']}":
                    continue
                require(r["a"] - r["b"] == r["margin"], "Inconsistent native margin")
                expected_a = r["donor"] == r["order"]
                require((r["gold"] == "A") == expected_a, "Unexpected formal action")
                key = tuple(r[k] for k in ("display", "table", "form", "op", "clause", "donor", "order"))
                require(key not in native, "Duplicate native record")
                native[key] = (r["margin"] if expected_a else -r["margin"]) > 0
    _, grid = inputs()
    require(set(native) == {(*k, o) for k in grid if k[3].startswith("set") for o in (0, 1)},
            "Incomplete native panel")
    grouped = defaultdict(list)
    for (display, table, form, op, clause, donor, order), correct in native.items():
        grouped[display, table, form, op].append(correct)
    return {d: count_check([all(v) for k, v in grouped.items() if k[0] == d]) for d in DISPLAYS}


def score_predictions(predictions, bank):
    # Group each scored state once. Both donors and both clause orders form one strict unit.
    complete = defaultdict(list)
    for (display, table, form, op, clause, donor), margin in predictions.items():
        correct = (margin > 0 if donor == 1 else margin < 0)
        complete[display, table, form, op].append(correct)
    require(all(len(x) == 4 for x in complete.values()), "Incomplete four-sign unit")
    unit = {k: all(x) for k, x in complete.items()}
    panels, flows = {}, {}
    for display in DISPLAYS:
        panels[display] = {}
        contexts = {(t, f) for d, t, f, op in unit if d == display}
        require(len(contexts) == 32, "Incomplete table/form contexts")
        for stage, ops in STAGES.items():
            rows = [(table, form, op, unit[display, table, form, op])
                    for table, form in sorted(contexts) for op in ops]
            menus = {m: count_check([ok for t, _, _, ok in rows if bank[t]["menu"] == m])
                     for m in range(8)}
            families = {f: count_check([ok for _, form, _, ok in rows if form.startswith(f)])
                        for f in ("source", "faithful")}
            total = count_check([ok for _, _, _, ok in rows])
            passes = (4 * total["correct"] >= 3 * total["total"]
                      and all(5 * r["correct"] >= 3 * r["total"] for r in families.values())
                      and sum(2 * r["correct"] >= r["total"] for r in menus.values()) >= 6)
            ordered = [
                all(predictions[display, t, f, op, c, 1] > predictions[display, t, f, op, c, 0]
                    for c in (0, 1)) for t, f, op, _ in rows
            ]
            panels[display][stage] = dict(total, gate=passes, menus=menus, families=families,
                                          correctly_ranked_in_both_clause_orders=count_check(ordered))
        transitions = Counter()
        for table, form in contexts:
            before = unit[display, table, form, "pre"]
            noop = unit[display, table, form, "noop"]
            after = all(unit[display, table, form, op] for op in STAGES["set"])
            transitions[f"{int(before)}{int(noop)}{int(after)}"] += 1
        flows[display] = {"".join(bits): transitions["".join(bits)]
                          for bits in product("01", repeat=3)}
    gates = {stage: all(panels[d][stage]["gate"] for d in DISPLAYS) for stage in STAGES}
    return dict(primary=panels, cross_display_gate=gates,
                pre_noop_all_four_edits_strict_flow=flows)


def compare_primary(result, recorded):
    require(result["predictions_sha256"] == recorded["predictions_sha256"], "Raw score hash differs")
    checks = 0
    for stage, passed in result["cross_display_gate"].items():
        require(recorded["screens"][stage]["passes"] == passed, "Cross-display gate differs")
        checks += 1
        for display in DISPLAYS:
            audit = result["primary"][display][stage]
            primary = recorded["panels"]["stage"]["test"][display][stage]
            require(audit["gate"] == recorded["screens"][stage]["displays"][display]["passes"],
                    "A within-display gate differs")
            checks += 1
            groups = [(audit, primary["overall"])]
            groups.extend((r, primary["by_menu"][str(k)]) for k, r in audit["menus"].items())
            groups.extend((r, primary["by_form"][k]) for k, r in audit["families"].items())
            for tally, group in groups:
                require((tally["correct"], tally["total"]) == (group["strict"], group["units"]),
                        "Strict successes or denominators differ")
                checks += 1
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("--native", type=Path, default=NATIVE)
    p.add_argument("--recorded", type=Path, help="Compare independently replayed gates and counts")
    args = p.parse_args()
    bank, grid = inputs()
    scores = read_predictions(args.predictions, grid, bank)
    result = score_predictions(scores, bank)
    result.update(predictions_sha256=sha256(args.predictions.read_bytes()).hexdigest(),
                  native_archive_sha256=NATIVE_SHA, native_set_eight_signs=native_strict(args.native),
                  source_text_controls=text_controls(bank))
    if args.recorded:
        result["verified_primary_checks"] = compare_primary(result, json.loads(args.recorded.read_bytes()))
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
