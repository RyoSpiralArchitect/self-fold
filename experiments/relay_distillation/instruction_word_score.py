"""Compare moving the edit's address plus one instruction word on a fixed native panel."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from experiments.relay_distillation.address_token_score import (
    OPS, compare_arms, indexed, native_actions, require, signed_outcomes, summarize_arm, unit_key,
)
from experiments.relay_distillation.cut_timing_score import file_hash, read, rows


STUDY = Path("provenance/instruction_word_20261208")
PRIOR = Path("provenance/address_token_20261208")
PANEL_SHA = "6227cb5a48d29ffaadb0d187e4199cab4f7d584ce61d02626a32054bfd3c1205"
ARCHIVE_SHA = "7233971d257e318e6679bdf9a0d13a519636709cc2500a842558e0060d562f68"
RUNTIME_SHA = "8874542fadf34bc62e1faa2c862a7a0b0fd2ce7c47b2f933b7d98606a932c907"
MASKS = {"address2": (396, 398), "address_row": (396, 398, 399), "address_default": (396, 398, 403)}


def key(record):
    return record["id"], record["menu_order"], record["recipient_op"], record["source_op"]


def verify_files(base, native, prior):
    closed = read(native / "closed.json")
    run = read(native / "runtime.json")
    old = read(prior / "native/runtime.json")
    require(closed["records_sha256"] == file_hash(native / "records.jsonl.gz")
            and closed["runtime_sha256"] == file_hash(native / "runtime.json"), "Native closure mismatch")
    budget = dict(directed_units=16, donor_records=32, native_judgments=768,
                  exact_reference_cells=32, exact_reference_judgments=256,
                  model_updates=0, new_generations=0, final_opened=False)
    require(all(closed[k] == expected for k, expected in budget.items()), "Wrong observed native budget")
    require(run["panel_sha256"] == PANEL_SHA == file_hash(prior / "panel.json")
            and run["archive_sha256"] == ARCHIVE_SHA == file_hash(prior / "native/records.jsonl.gz")
            and file_hash(prior / "native/runtime.json") == RUNTIME_SHA
            and run["protocol_sha256"] == file_hash(base / "PROTOCOL.md"), "Qualified study inputs differ")
    require(run["native"] == old["native"] and run["edit_token_ids"] == old["edit_token_ids"]
            and run["address_tokens"] == old["address_tokens"] and run["relay_offsets"] == "zero"
            and run["model_updates"] == run["new_generations"] == 0 and set(run["arms"]) == set(MASKS)
            and run["absolute_address_positions"] == [396, 398]
            and run["absolute_word_positions"] == {"row": 399, "default": 403}
            and run["word_token_ids"] == {"row": 2172, "default": 3097},
            "Native model, word locations or budget differ")
    return closed


def validate_cells(record, task, old):
    i = record["recipient_op"]
    require(record["cells"]["address2"] == old["cells"]["address2"], "Archived address-only control differs")
    sham = old["cells"]["sham"]
    width, end = sham["physical"], sham["next_position"]
    require(end == 414 and set(record["cells"]) == set(MASKS)
            and record["positions"] == {a: [width - end + p for p in mask] for a, mask in MASKS.items()},
            "Wrong intervention arms or physical positions")
    ref = {"physical": {i: width}, "next_position": {i: end}, "updated_sha256": {i: sham["state_sha256"]}}
    return {arm: native_actions(cell, sham["judgments"], i, task, ref, False)
            for arm, cell in record["cells"].items()}


def score_votes(initial, i, j, votes):
    result = signed_outcomes(initial, i, j, votes)
    by_order = {}
    for name, row in (("old_row", i), ("new_row", j)):
        donor = 1 - initial[row]
        expected = donor if row == j else initial[row]
        by_order[name] = [("tie" if selected is None else "source" if selected == expected else "recipient")
                          for selected in votes[donor][row]]
    result["answer_order"] = by_order
    return result


def arm_totals(units):
    totals = {}
    for arm in MASKS:
        votes = [u["arms"][arm] for u in units]
        totals[arm] = summarize_arm(votes)
        breakdown = {}
        for row in ("old_row", "new_row"):
            breakdown[row] = []
            for order in (0, 1):
                c = Counter(s["answer_order"][row][order] for s in votes)
                breakdown[row].append({k: c[k] for k in ("source", "recipient", "tie")})
        totals[arm]["answer_order"] = breakdown
    return totals


def score_files(root, native_dir=None):
    base, prior = root / STUDY, root / PRIOR
    native = native_dir or base / "native"
    closed = verify_files(base, native, prior)
    panel = read(prior / "panel.json")
    cases = indexed(panel["cases"])
    history = {key(r): r for r in rows(prior / "native/records.jsonl.gz")}
    records = {}
    for record in rows(native / "records.jsonl.gz"):
        k = key(record)
        require(k in history and k not in records, "Repeated or unknown native direction")
        task, old = cases[k[:2]], history[k]
        require(record["text_sha256"] == task["text_sha256"] == old["text_sha256"]
                and record["partner_id"] == task["partner_id"] == old["partner_id"]
                and record["runtime_sha256"] == closed["runtime_sha256"], "Wrong donor, input, or runtime")
        records[k] = validate_cells(record, task, old), record["cells"]
    require(set(records) == set(history) and len(records) == 32, "Missing native donors")
    units, unique = [], {}
    by_table, by_switch = defaultdict(list), defaultdict(list)
    for u in panel["units"]:
        ids, cue, i, j = unit_key(u)
        a, b = OPS.index(i), OPS.index(j)
        cases_pair = [cases[(rid, cue)] for rid in ids]
        require([c["donor"] for c in cases_pair] == [0, 1] and cases_pair[0]["rows"] == cases_pair[1]["rows"]
                and all(c["table"] == u["table"] for c in cases_pair)
                and {1: "second", 2: "first", 3: "both"}[a ^ b] == u["switch_change"], "Wrong paired addresses")
        pair = [records[rid, cue, i, j] for rid in ids]
        scores = {arm: score_votes(cases_pair[0]["rows"], a, b, [p[0][arm] for p in pair]) for arm in MASKS}
        unit = {k: u[k] for k in ("table", "clause", "donor_ids", "menu_order",
                                  "recipient_op", "source_op", "switch_change")}
        unit["arms"] = scores
        units.append(unit)
        by_table[u["table"]].append(unit)
        by_switch[u["switch_change"]].append(unit)
        physical_key = u["table"], tuple(c["text"] for c in cases_pair), i, j
        raw = tuple(p[1] for p in pair)
        if physical_key in unique:
            require(raw == unique[physical_key][1], "Repeated input has different native scores")
        else:
            unique[physical_key] = unit, raw
    require(len(units) == 16 and len(unique) == 12, "Wrong matched cohorts")
    return dict(provenance=dict(native_sha256=closed["records_sha256"], runtime_sha256=closed["runtime_sha256"],
                                panel_sha256=PANEL_SHA, archived_native_sha256=ARCHIVE_SHA),
                cohorts=dict(all=arm_totals(units), unique_inputs=arm_totals([u for u, _ in unique.values()])),
                paired={f"{a}_to_{b}": compare_arms(units, a, b) for a, b in
                        (("address2", "address_row"), ("address2", "address_default"),
                         ("address_row", "address_default"))},
                by_table={t: arm_totals(us) for t, us in by_table.items()},
                by_switch={s: arm_totals(us) for s, us in by_switch.items()}, units=units)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    cli.add_argument("--native-dir", type=Path)
    args = cli.parse_args()
    print(json.dumps(score_files(args.root, args.native_dir), indent=2, sort_keys=True, allow_nan=False))
