"""Replay the sham control and score opposed query-report swaps on the frozen panel."""

import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.relay_distillation.cut_timing_score import file_hash, read, rows
from experiments.relay_distillation.report_reentry_score import OPS, digest, validate_native


STUDY = Path("provenance/cross_donor_20261208")
ARCHIVE = Path("provenance/cut_timing_20261205/native")
BASELINE_SHA = "3b758280710255e8989bffe1b142a587921f06aa798dddefa8c35cc4a4c91f33"
CATEGORIES = (
    "edit_default", "query_default", "both_initial_action", "both_other_action",
    "answer_order_split", "target_tie",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(items):
    result = {}
    for item in items:
        key = item["id"], item["menu_order"]
        require(key not in result, f"Repeated report {key}")
        result[key] = item
    return result


def classify_target(choices, original):
    """Choices are physical action indices, ordered by edit donor then A/B order."""
    if any(None in donor for donor in choices):
        return "target_tie"
    if any(first != second for first, second in choices):
        return "answer_order_split"
    pair = tuple(first for first, _ in choices)
    if pair == (0, 1):
        return "edit_default"
    if pair == (1, 0):
        return "query_default"
    return "both_initial_action" if pair == (original, original) else "both_other_action"


def check_sham(sham, historical, key):
    # Compare by native prompt coordinates so serialization order is immaterial.
    def ordered(route):
        return sorted(route["judgments"], key=lambda q: (q["op"], q["row"], q["order"]))

    require(ordered(sham) == ordered(historical), f"Sham native decisions differ from archive for {key}")
    for field in ("updated_sha256", "physical", "next_position"):
        require(sham[field] == historical[field], f"Sham {field} differs from archive for {key}")


def score_unit(unit, cases, decisions):
    op, cue = unit["op"], unit["menu_order"]
    keys = [(rid, cue) for rid in unit["donor_ids"]]
    require(len(keys) == 2 and op in OPS, "Invalid paired edit")
    left, right = (cases[k] for k in keys)
    require([left["donor"], right["donor"]] == [0, 1]
            and left["id"] == right["partner_id"] and right["id"] == left["partner_id"],
            "Opposed donor or ordering mismatch")
    for name in ("table", "clause", "menu_order"):
        require(left[name] == right[name] == unit[name], f"Mismatched paired {name}")
    for name in ("options", "rows", "initial_physical", "initial_next_position"):
        require(left[name] == right[name], f"Unequal paired {name}")

    sham = [decisions[k]["sham"][op] for k in keys]
    for label in ("target", "retained", "joint"):
        require(all(d[label] for d in sham) == unit["baseline_" + label],
                f"Archived paired {label} differs from frozen unit {unit}")
    crossed = [decisions[k]["crossed"][op] for k in keys]
    choices = [d["selected"] for d in crossed]
    original = left["rows"][OPS.index(op)]
    label = classify_target(choices, original)
    return dict(table=unit["table"], clause=unit["clause"], menu_order=cue, op=op,
                donor_ids=unit["donor_ids"], baseline_target=unit["baseline_target"],
                baseline_retained=unit["baseline_retained"], baseline_joint=unit["baseline_joint"],
                category=label, initial_target_action=original, target_choices=choices,
                retained=all(d["retained"] for d in crossed),
                untouched_hits=sum(d["other_hits"] for d in crossed))


def summarize(units):
    counts = Counter(u["category"] for u in units)
    held = Counter(u["category"] for u in units if u["retained"])
    return dict(n=len(units), by_target={k: counts[k] for k in CATEGORIES},
                by_target_with_retention={k: held[k] for k in CATEGORIES},
                retained=sum(held.values()), untouched_hits=sum(u["untouched_hits"] for u in units),
                untouched_choices=12 * len(units))


def score_files(root, native_dir=None):
    directory = root / STUDY
    native = native_dir or directory / "native"
    panel_path = directory / "panel.json"
    past = root / ARCHIVE
    raw = native / "records.jsonl.gz"
    closure = read(native / "closed.json")
    runtime_sha = file_hash(native / "runtime.json")
    require(file_hash(raw) == closure["records_sha256"] and runtime_sha == closure["runtime_sha256"],
            "Native evidence differs from the closure")
    require(file_hash(past / "records.jsonl.gz") == BASELINE_SHA, "Wrong historical zero/full evidence")
    runtime = read(native / "runtime.json")
    require(runtime["panel_sha256"] == file_hash(panel_path)
            and runtime["protocol_sha256"] == file_hash(directory / "PROTOCOL.md"),
            "Panel or protocol differs from sealed inference")
    old_runtime = read(past / "runtime.json")
    label_ids = old_runtime["label_ids"]
    require(runtime["native"] == old_runtime["native"]
            and runtime["native"]["label_ids"] == label_ids and runtime["relay_offsets"] == "zero"
            and runtime["model_updates"] == runtime["new_generations"] == 0
            and runtime["archive_sha256"] == BASELINE_SHA and set(runtime["routes"]) == {"sham", "crossed"},
            "Frozen runtime, token identities or budget differ from archive")

    expected_closure = dict(reports=54, paired_edit_units=108, native_judgments=3456,
                            exact_historical_queries=1728, exact_historical_post_states=216,
                            model_updates=0, new_generations=0, final_opened=False)
    require(all(closure[k] == v for k, v in expected_closure.items()), "Incomplete native closure")

    panel = read(panel_path)
    cases = indexed(panel["cases"])
    archived = indexed(rows(past / "records.jsonl.gz"))
    original_path = root / "provenance/report_boundary_20261205/panel.json"
    require(file_hash(original_path) == old_runtime["panel_sha256"], "Historical task definitions changed")
    originals = {c["id"]: c for c in read(original_path)["cases"]}
    observed = indexed(rows(raw))
    require(set(observed) == set(cases) and len(cases) == 54, "Missing or extra native donor report")
    decisions = {}
    for key, record in observed.items():
        case = cases[key]
        old = archived[key]
        task = originals[key[0]]
        require(record["runtime_sha256"] == runtime_sha and record["partner_id"] == case["partner_id"]
                and record["text_sha256"] == case["text_sha256"] == old["text_sha256"] == digest(case["text"])
                and old["text"] == case["text"], f"Wrong input report for {key}")
        require(all(case[k] == task[k] for k in ("options", "rows", "table", "clause", "donor")),
                f"Historical assignment differs for {key}")
        old_full = old["settings"]["zero"]["full"]
        require(record["suffix_sha256"] == old["settings"]["zero"]["late_suffix"]["updated_sha256"],
                f"Retained edit-side suffix differs from archived S/I/T for {key}")
        require(all(case[k] == old_full[k] for k in ("initial_physical", "initial_next_position")),
                f"Physical width or position differs from panel for {key}")
        routes = record["routes"]
        require(set(routes) == {"sham", "crossed"}, f"Expected both query branches for {key}")
        check_sham(routes["sham"], old_full, key)
        crossed = routes["crossed"]
        require(crossed["physical"] == old_full["physical"]
                and crossed["next_position"] == old_full["next_position"]
                and set(crossed["updated_sha256"]) == set(OPS)
                and all(crossed["updated_sha256"][op] != old_full["updated_sha256"][op] for op in OPS),
                f"Crossed query state has the wrong width, positions or identity for {key}")
        decisions[key] = {name: validate_native(route, task, task["donor"], label_ids)
                          for name, route in routes.items()}

    units = []
    used = set()
    for unit in panel["units"]:
        for rid in unit["donor_ids"]:
            key = rid, unit["menu_order"], unit["op"]
            require(key not in used, f"Repeated donor/edit unit {key}")
            used.add(key)
        units.append(score_unit(unit, cases, decisions))
    require(used == {(rid, cue, op) for rid, cue in cases for op in OPS}, "Incomplete paired edit panel")
    strata = dict(all=units, baseline_target=[u for u in units if u["baseline_target"]],
                  baseline_joint=[u for u in units if u["baseline_joint"]])
    require([len(subset) for subset in strata.values()] == [108, 79, 75], "Wrong baseline cohort sizes")
    totals = {}
    tables = sorted({u["table"] for u in units})
    require(len(tables) == 8, "Wrong number of known tables")
    for cohort, subset in strata.items():
        totals[cohort] = dict(**summarize(subset),
                              by_table={t: summarize([u for u in subset if u["table"] == t]) for t in tables})
    return dict(provenance=dict(panel_sha256=file_hash(panel_path), records_sha256=closure["records_sha256"],
                                runtime_sha256=runtime_sha, historical_records_sha256=BASELINE_SHA),
                sham=dict(exact_native_judgments=32 * len(cases), exact_post_edit_states=4 * len(cases),
                          exact_historical_suffixes=4 * len(cases)),
                native_judgments=64 * len(cases), cohorts=totals, units=units)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    cli.add_argument("--native-dir", type=Path, help="Alternative directory containing closed native receipts")
    args = cli.parse_args()
    print(json.dumps(score_files(args.root, args.native_dir), indent=2, sort_keys=True, allow_nan=False))
