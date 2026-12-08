"""Compare four cache interventions on the sixteen previously qualified edit-address exchanges."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from experiments.relay_distillation.cross_donor_score import indexed, require
from experiments.relay_distillation.cut_timing_score import file_hash, read, rows
from experiments.relay_distillation.edit_tail_score import (
    OPS,
    native_actions,
    paired_score,
    summarize,
)


STUDY = Path("provenance/address_token_20261208")
PREVIOUS = Path("provenance/edit_tail_20261208")
ARCHIVE_SHA = "5b113cdbef927a3472be75ffcdcb48cd97dd06257c81dd4a4655a3874f614b3c"
ARMS = ("sham", "tail8", "address2", "address2_tail8")


def unit_key(unit):
    return (
        tuple(unit["donor_ids"]),
        unit["menu_order"],
        unit["recipient_op"],
        unit["source_op"],
    )


def signed_outcomes(rows_before, i, j, votes):
    score = paired_score(rows_before, i, j, votes)
    # For each of the two rows, the donor with a non-default initial action is the discriminating one.
    for name, row, hits in (
        ("old_row", i, "old_address_reverted_hits"),
        ("new_row", j, "new_address_changed_hits"),
    ):
        answers = votes[1 - rows_before[row]][row]
        ties = answers.count(None)
        score[name] = dict(
            source=score[hits], recipient=2 - ties - score[hits], ties=ties
        )
    return score


def summarize_arm(scores):
    result = summarize(scores)
    for name in ("old_row", "new_row"):
        result[name] = {
            key: sum(v[name][key] for v in scores)
            for key in ("source", "recipient", "ties")
        }
    return result


def compare_arms(units, before, after):
    """Matched gain and loss counts; one vote per directed pair."""
    comparisons = {}
    for metric, criterion in (
        ("source_16", lambda x: x["category"] == "source"),
        ("recipient_16", lambda x: x["category"] == "recipient"),
        ("old_row_restored_4", lambda x: x["restored_old_address_hits"] == 4),
        ("new_row_default_4", lambda x: x["new_address_hits"] == 4),
        ("unaffected_two_8", lambda x: x["other_two_hits"] == 8),
    ):
        votes = Counter(
            (criterion(u["arms"][before]), criterion(u["arms"][after])) for u in units
        )
        comparisons[metric] = dict(
            gained=votes[False, True],
            lost=votes[True, False],
            both=votes[True, True],
            neither=votes[False, False],
        )
    return comparisons


def arm_totals(units):
    return {arm: summarize_arm([u["arms"][arm] for u in units]) for arm in ARMS}


def verify_receipts(directory, native, previous):
    receipt = read(native / "closed.json")
    run = read(native / "runtime.json")
    old_run = read(previous / "native/runtime.json")
    require(
        receipt["runtime_sha256"] == file_hash(native / "runtime.json")
        and receipt["records_sha256"] == file_hash(native / "records.jsonl.gz"),
        "Closure mismatch",
    )
    expected = dict(
        directed_units=16,
        donor_records=32,
        native_judgments=1024,
        exact_reference_judgments=512,
        exact_reference_cells=64,
        model_updates=0,
        new_generations=0,
    )
    require(all(receipt[k] == v for k, v in expected.items()), "Native budget mismatch")
    require(
        run["panel_sha256"] == file_hash(directory / "panel.json")
        and run["protocol_sha256"] == file_hash(directory / "PROTOCOL.md"),
        "Panel or protocol differs",
    )
    require(
        run["archive_sha256"]
        == ARCHIVE_SHA
        == file_hash(previous / "native/records.jsonl.gz")
        and run["native"] == old_run["native"]
        and run["edit_token_ids"] == old_run["edit_token_ids"]
        and run["model_updates"] == run["new_generations"] == 0
        and run["relay_offsets"] == "zero",
        "Frozen endpoint or reference mismatch",
    )
    require(
        run["absolute_address_positions"] == [396, 398]
        and run["absolute_tail_positions"] == list(range(406, 414)),
        "Wrong exchange positions",
    )
    return receipt


def branch_votes(record, task, history):
    i, j = record["recipient_op"], record["source_op"]
    sham, tail = history["cells"][i][i], history["cells"][i][j]
    require(
        set(record["cells"]) == set(record["positions"]) == set(ARMS),
        "Incomplete branch set",
    )
    for name, ref in (("sham", sham), ("tail8", tail)):
        require(
            record["cells"][name] == ref,
            f"Historical {name} cache, logits or greedy token differs",
        )
    reference = {
        "physical": {i: sham["physical"]},
        "next_position": {i: sham["next_position"]},
        "updated_sha256": {i: sham["state_sha256"]},
    }
    offset = sham["physical"] - sham["next_position"]
    address = [396 + offset, 398 + offset]
    tail_positions = list(range(sham["physical"] - 8, sham["physical"]))
    expected = {
        "sham": [],
        "tail8": tail_positions,
        "address2": address,
        "address2_tail8": address + tail_positions,
    }
    require(record["positions"] == expected, "Wrong physical positions in branch")
    return {
        arm: native_actions(
            record["cells"][arm], sham["judgments"], i, task, reference, arm == "sham"
        )
        for arm in ARMS
    }


def score_files(root, native_dir=None):
    directory, previous = root / STUDY, root / PREVIOUS
    native = native_dir or directory / "native"
    closed = verify_receipts(directory, native, previous)
    panel = read(directory / "panel.json")
    require(
        all(
            file_hash(root / path) == sha
            for path, sha in panel["inputs_sha256"].items()
        ),
        "Qualification archive changed",
    )
    cases = indexed(panel["cases"])
    old_cases = indexed(read(previous / "panel.json")["cases"])
    archived = indexed(rows(previous / "native/records.jsonl.gz"))
    for key, case in cases.items():
        require(case == old_cases[key], "A report differs from the qualification panel")
    old_scores = {
        unit_key(u): u
        for u in read(previous / "result.json")["units"]
        if u["recipient_qualified"] and u["source_qualified"]
    }
    require(
        len(panel["units"]) == len(old_scores) == 16
        and {unit_key(u) for u in panel["units"]} == set(old_scores),
        "Exact sixteen qualified exchange coordinates required",
    )
    records = {}
    for record in rows(native / "records.jsonl.gz"):
        key = record["id"], record["menu_order"]
        swap_key = (*key, record["recipient_op"], record["source_op"])
        require(
            key in cases and swap_key not in records,
            "Unknown or duplicate donor direction",
        )
        task = cases[key]
        require(
            record["text_sha256"] == task["text_sha256"]
            and record["runtime_sha256"] == closed["runtime_sha256"]
            and record["partner_id"] == task["partner_id"],
            "Wrong donor, report or runtime identity",
        )
        records[swap_key] = (branch_votes(record, task, archived[key]), record["cells"])

    units = []
    unique = {}
    used = set()
    for frozen in panel["units"]:
        ids, cue, i, j = unit_key(frozen)
        keys = [(rid, cue, i, j) for rid in ids]
        require(not used.intersection(keys), "Duplicate donor/edit coordinate")
        used.update(keys)
        left, right = (cases[rid, cue] for rid in ids)
        require(
            [left["donor"], right["donor"]] == [0, 1]
            and left["rows"] == right["rows"]
            and left["partner_id"] == right["id"]
            and right["partner_id"] == left["id"]
            and left["table"] == right["table"] == frozen["table"],
            "Unmatched opposed donors",
        )
        a, b = OPS.index(i), OPS.index(j)
        switch = {1: "second", 2: "first", 3: "both"}[a ^ b]
        require(frozen["switch_change"] == switch, "Wrong edited switch dimension")
        scores = {
            arm: signed_outcomes(left["rows"], a, b, [records[k][0][arm] for k in keys])
            for arm in ARMS
        }
        require(
            scores["sham"]["category"] == "recipient",
            "Previously qualified intact edit lost",
        )
        require(
            all(
                scores["tail8"][k] == v
                for k, v in old_scores[unit_key(frozen)].items()
                if k in scores["tail8"]
            ),
            "Tail-only scores differ from historical scores",
        )
        unit = {
            k: frozen[k]
            for k in (
                "table",
                "clause",
                "donor_ids",
                "menu_order",
                "recipient_op",
                "source_op",
                "switch_change",
            )
        }
        unit["arms"] = scores
        units.append(unit)
        key = unit["table"], left["text"], right["text"], i, j
        raw = tuple(records[k][1] for k in keys)
        if key in unique:
            require(
                raw == unique[key][1],
                "Repeated physical input yielded a different native result",
            )
        else:
            unique[key] = unit, raw
    require(
        len(unique) == 12 and len(used) == 32 and used == set(records),
        "Missing or extra intervention data",
    )
    cohorts = dict(all=units, unique_inputs=[u for u, _ in unique.values()])
    by_table = defaultdict(list)
    by_switch = defaultdict(list)
    for u in units:
        by_table[u["table"]].append(u)
        by_switch[u["switch_change"]].append(u)
    return dict(
        provenance=dict(
            panel_sha256=file_hash(directory / "panel.json"),
            native_sha256=closed["records_sha256"],
            runtime_sha256=closed["runtime_sha256"],
            archived_native_sha256=ARCHIVE_SHA,
        ),
        cohorts={k: arm_totals(v) for k, v in cohorts.items()},
        paired={
            f"{a}_to_{b}": compare_arms(units, a, b)
            for a, b in (
                ("sham", "address2"),
                ("tail8", "address2"),
                ("tail8", "address2_tail8"),
                ("address2", "address2_tail8"),
            )
        },
        by_table={k: arm_totals(v) for k, v in by_table.items()},
        by_switch={k: arm_totals(v) for k, v in by_switch.items()},
        units=units,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--native-dir", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            score_files(args.root, args.native_dir),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
