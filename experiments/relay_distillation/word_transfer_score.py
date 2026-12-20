"""Freeze intact endpoint eligibility, then compare instruction-word exchanges on those units."""

import argparse
from collections import defaultdict
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

from experiments.relay_distillation.address_token_score import compare_arms, unit_key
from experiments.relay_distillation.cross_donor_score import indexed, require
from experiments.relay_distillation.cut_timing_score import file_hash, read, rows
from experiments.relay_distillation.edit_tail_score import native_actions
from experiments.relay_distillation.instruction_word_score import MASKS, arm_totals, key, score_votes
from experiments.relay_distillation.pilot_panel import WORLDS
from experiments.relay_distillation.report_reentry_score import OPS, digest, validate_native

STUDY = Path("provenance/word_transfer_20261208")
ARCHIVE = Path("provenance/instruction_word_20261208/native/runtime.json")
DESTINATIONS = ("set0", "set2", "set3")
CONTRASTS = (("address2", "address_row"), ("address2", "address_default"),
             ("address_row", "address_default"))


def receipt(root, native, stage, study=STUDY, *, protocol=None):
    base = root / study
    run, closed = read(native / "runtime.json"), read(native / "closed.json")
    require(run["stage"] == closed["stage"] == stage
            and file_hash(native / "runtime.json") == closed["runtime_sha256"]
            and file_hash(native / "records.jsonl.gz") == closed["records_sha256"]
            and run["protocol_sha256"] == file_hash(protocol or base / "PROTOCOL.md")
            and run["candidates_sha256"] == file_hash(base / "candidates.json"),
            "Stage identity, locked panel, protocol or native closure differs")
    require(closed["model_updates"] == closed["generations"] == 0
            and closed["calibration_judgments"] == 8, "Wrong frozen budget or archive control count")
    prior = read(root / ARCHIVE)
    archive = root / "provenance/cross_donor_20261208/native/records.jsonl.gz"
    require(closed["final_opened"] is False and run["model_updates"] == run["generations"] == 0
            and run["menu_ids"] == [0] and run["relay_offsets"] == "zero"
            and run["prior_runtime_sha256"] == file_hash(root / ARCHIVE) and run["model"] == prior["native"]
            and run["address_tokens"] == prior["address_tokens"] and run["edit_token_ids"] == prior["edit_token_ids"]
            and run["word_token_ids"] == prior["word_token_ids"]
            and run["absolute_positions"] == {a: list(v) for a, v in MASKS.items()},
            "Frozen native receiver, token identities, patch controls or evidence boundary differ")
    calibration = read(native / "archive_control.json")
    rid, menu, op = calibration["id"], calibration["menu_order"], calibration["op"]
    require((rid, menu, op) == ("train-0-03-p0-c0-d0", 0, "set0")
            and closed["archive_control_sha256"] == file_hash(native / "archive_control.json")
            and run["archive_sha256"] == calibration["archive_sha256"] == file_hash(archive),
            "Archived calibration identity differs")
    old = indexed(rows(archive))[rid, menu]["routes"]["crossed"]
    reference = dict(state_sha256=old["updated_sha256"][op], physical=old["physical"][op],
                     next_position=old["next_position"][op], judgments=[q for q in old["judgments"] if q["op"] == op])
    require(calibration["cell"] == reference and len(reference["judgments"]) == 8,
            "Archived calibration state, queries or native decisions differ")
    return run, closed


def donor_pairs(cases):
    groups = defaultdict(dict)
    for c in cases.values():
        donor = c["donor"]
        require(donor in (0, 1) and c["text_sha256"] == digest(c["text"])
                and sorted(c["rows"]) == [0, 0, 1, 1] and len(set(c["options"])) == 2,
                "Candidate donor, text, options, or initial policy differs")
        pair = groups[c["table"], c["clause"], c["menu_order"]]
        require(donor not in pair, "Repeated donor presentation")
        pair[donor] = c
    ordered = []
    for group, p in sorted(groups.items()):
        require(set(p) == {0, 1} and p[0]["partner_id"] == p[1]["id"]
                and p[1]["partner_id"] == p[0]["id"] and p[0]["rows"] == p[1]["rows"]
                and p[0]["options"] == p[1]["options"], "Unmatched opposed reports")
        ordered.append((group, [p[0], p[1]]))
    return ordered


def verify_record(record, task, closed):
    require(record["runtime_sha256"] == closed["runtime_sha256"]
            and record["partner_id"] == task["partner_id"]
            and record["text_sha256"] == task["text_sha256"], "Wrong donor, report or acquired runtime")


def endpoint_panel(pairs, decoded, destinations=DESTINATIONS):
    """Use only opposed-prefix, intact native choices. Retain failures in the selection ledger."""
    endpoints, units = [], []
    for (table, clause, menu), pair in pairs:
        ids = [c["id"] for c in pair]
        base = dict(table=table, clause=clause, donor_ids=ids, menu_order=menu)
        passed = set()
        for op in OPS:
            scores = [decoded[rid, menu][op] for rid in ids]
            hits = [s["addressed_hits"] + s["other_hits"] for s in scores]
            eligible = hits == [8, 8]
            if eligible:
                passed.add(op)
            endpoints.append(dict(**base, op=op, donor_hits=hits, eligible=eligible))
        for i in OPS:
            for j in destinations:
                if i == j or i not in passed or j not in passed:
                    continue
                change = {1: "second", 2: "first", 3: "both"}[OPS.index(i) ^ OPS.index(j)]
                units.append(dict(**base, recipient_op=i, source_op=j, switch_change=change))
    return endpoints, units


def coverage(endpoints, units, destinations=DESTINATIONS):
    table_ids = sorted({e["table"] for e in endpoints})
    def counts(es, us, destination=None):
        n = len(es) // 4
        target = [e for e in es if not destination or e["op"] == destination]
        return dict(report_pairs=n, candidate_endpoints=len(target), qualified_endpoints=sum(e["eligible"] for e in target),
                    candidate_directions=n * (3 if destination else 3 * len(destinations)), qualified_directions=len(us))
    return dict(overall=counts(endpoints, units),
                by_table={t: counts([e for e in endpoints if e["table"] == t],
                                    [u for u in units if u["table"] == t]) for t in table_ids},
                by_destination={op: counts(endpoints, [u for u in units if u["source_op"] == op], op)
                                for op in destinations})


def qualify(root, native, destinations=DESTINATIONS, study=STUDY, *, protocol=None):
    base = root / study
    run, closed = receipt(root, native, "qualify", study, protocol=protocol)
    label_ids = read(root / ARCHIVE)["native"]["label_ids"]
    candidates = indexed(read(base / "candidates.json")["cases"])
    pairs = donor_pairs(candidates)
    records = indexed(rows(native / "records.jsonl.gz"))
    require(set(records) == set(candidates) and len(records) == closed["record_count"] == 96
            and len(pairs) == 48 and len({k[0] for k, _ in pairs}) == 24
            and closed["judgments"] == len(records) * 32 and closed["replay_judgments"] == 0,
            "Incomplete intact endpoint census or incorrect acquisition budget")
    decoded = {}
    for rkey, record in records.items():
        task = candidates[rkey]
        verify_record(record, task, closed)
        cells = record["cells"]
        require(set(cells) == set(OPS), "Missing intact endpoint")
        judgments = []
        for op, cell in cells.items():
            require(cell["next_position"] == 414 and cell["physical"] > 0
                    and len(cell["state_sha256"]) == 64 and len(cell["judgments"]) == 8
                    and all(q["op"] == op for q in cell["judgments"]), "Bad intact endpoint receipt")
            judgments.extend(cell["judgments"])
        decoded[rkey] = validate_native(dict(judgments=judgments), task, task["donor"], label_ids)
    endpoints, units = endpoint_panel(pairs, decoded, destinations)
    return dict(candidates_sha256=run["candidates_sha256"], protocol_sha256=run["protocol_sha256"],
                qualification_records_sha256=closed["records_sha256"], qualification_runtime_sha256=closed["runtime_sha256"],
                qualification_closed_sha256=file_hash(native / "closed.json"),
                coverage=coverage(endpoints, units, destinations), endpoints=endpoints, units=units)


def margins(pair, initial, i, j):
    """Sign toward the source edit on each of the four choices distinguishing the edits."""
    out = {}
    for name, row, expected in (("old_row", i, initial[i]), ("new_row", j, 1-initial[j])):
        donor = 1 - initial[row]
        cell = pair[donor]
        indexed_questions = {(q["row"], q["order"]): q["margin"] for q in cell["judgments"]}
        out[name] = [indexed_questions[row, order] * (1 if expected == order else -1) for order in (0, 1)]
    return out


def gain_summary(units):
    by_contrast = {}
    for a, b in CONTRASTS:
        summary = compare_arms(units, a, b)
        for name in ("old_row", "new_row"):
            diff = [v-u for s in units for u, v in zip(s["margins"][a][name], s["margins"][b][name], strict=True)]
            summary[name + "_oriented_logit_delta"] = dict(
                judgments=len(diff), positive=sum(v > 0 for v in diff), negative=sum(v < 0 for v in diff),
                equal=diff.count(0), mean=sum(diff)/len(diff) if diff else None,
                median=median(diff) if diff else None)
        by_contrast[f"{a}_to_{b}"] = summary
    return by_contrast


def summarize_group(units):
    return dict(n=len(units), arms=arm_totals(units), paired=gain_summary(units))


def score(root, qualification_dir, qualified_file, native, reverse_protocol=None):
    base = root / STUDY
    qualified = read(qualified_file)
    destinations = ("set1",) if reverse_protocol else DESTINATIONS
    expected_panel = qualify(root, qualification_dir, destinations)
    run, closed = receipt(root, native, "intervene")
    if reverse_protocol:
        expected_panel["reverse_protocol_sha256"] = file_hash(reverse_protocol)
        require(run["reverse_protocol_sha256"] == expected_panel["reverse_protocol_sha256"],
                "Reverse protocol changed")
    require(qualified == expected_panel, "Locked units differ from independent intact qualification")
    for name in ("candidates_sha256", "qualification_records_sha256", "qualification_runtime_sha256",
                 "qualification_closed_sha256", "protocol_sha256"):
        require(qualified[name] == run[name], f"Intervention used different {name}")
    require(file_hash(qualified_file) == run["qualified_sha256"], "Intervention used a different unit lock")
    candidates = indexed(read(base / "candidates.json")["cases"])
    intact = indexed(rows(qualification_dir / "records.jsonl.gz"))
    expected = {(rid, u["menu_order"], u["recipient_op"], u["source_op"])
                for u in qualified["units"] for rid in u["donor_ids"]}
    endpoint_keys = {(rid, menu, op) for rid, menu, i, j in expected for op in (i, j)}
    replays = read(native / "replay.json")
    require(closed["directed_units"] == len(qualified["units"])
            and closed["replay_sha256"] == file_hash(native / "replay.json")
            and closed["replay_judgments"] == 8 * len(replays)
            and len(replays) == len(endpoint_keys) and
            {(r["id"], r["menu_order"], r["op"]) for r in replays} == endpoint_keys,
            "Missing or extra intact replays in intervention stage")
    for r in replays:
        cell = intact[r["id"], r["menu_order"]]["cells"][r["op"]]
        data = (json.dumps(cell, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
        require(r["cell_sha256"] == sha256(data).hexdigest(), "Intact endpoint state or decisions differ at replay")
    observed = {}
    for record in rows(native / "records.jsonl.gz"):
        k = key(record)
        require(k in expected and k not in observed, "Unqualified or repeated intervention record")
        task = candidates[k[:2]]
        verify_record(record, task, closed)
        op = record["recipient_op"]
        original = intact[k[:2]]["cells"][op]
        width, end = original["physical"], original["next_position"]
        require(set(record["cells"]) == set(MASKS) and record["positions"] ==
                {arm: [width - end + p for p in positions] for arm, positions in MASKS.items()},
                "Wrong intervention arm or patch position")
        ref = dict(physical={op: width}, next_position={op: end}, updated_sha256={op: original["state_sha256"]})
        votes = {a: native_actions(c, original["judgments"], op, task, ref, False) for a, c in record["cells"].items()}
        observed[k] = votes, record["cells"]
    require(set(observed) == expected and len(observed) == closed["record_count"]
            and closed["judgments"] == len(observed) * 24, "Incorrect intervention coverage or budget")

    units, unique = [], {}
    table_ids = sorted({c["table"] for c in candidates.values()})
    for u in qualified["units"]:
        ids, menu, i, j = unit_key(u)
        pair = [observed[rid, menu, i, j] for rid in ids]
        tables = [candidates[rid, menu] for rid in ids]
        initial = tables[0]["rows"]
        a, b = OPS.index(i), OPS.index(j)
        arm = {arm: score_votes(initial, a, b, [p[0][arm] for p in pair]) for arm in MASKS}
        marg = {arm: margins([p[1][arm] for p in pair], initial, a, b) for arm in MASKS}
        result = dict(**u, menu=tables[0]["menu"], arms=arm, margins=marg)
        units.append(result)
        physical_key = tuple((tuple(c["options"]), c["text"]) for c in tables), i, j
        raw = tuple(p[1] for p in pair)
        if physical_key in unique:
            require(raw == unique[physical_key][1], "Repeated model input has different native scores")
        else:
            unique[physical_key] = result, raw
    distinct = [x[0] for x in unique.values()]
    strict = {arm: {unit_key(u) for u in units if u["arms"][arm]["category"] == "source"} for arm in MASKS}
    control, word_row, word_default = (strict[arm] for arm in MASKS)
    def support(keys):
        us = [u for u in units if unit_key(u) in keys]
        return dict(n=len(us), tables=sorted({u["table"] for u in us}), menus=sorted({u["menu"] for u in us}),
                    destinations=sorted({WORLDS[OPS.index(u["source_op"])] for u in us}),
                    directions=[{k: u[k] for k in ("table", "clause", "menu_order", "recipient_op", "source_op")}
                                for u in us])
    patterns = dict(gains_row=word_row - control, gains_default=word_default - control,
                    losses_row=control - word_row, losses_default=control - word_default,
                    gains_both=(word_row & word_default) - control, gains_either=(word_row | word_default) - control,
                    successes_all_three=control & word_row & word_default)
    return dict(replication={k: support(keys) for k, keys in patterns.items()},
                provenance=dict(qualified_sha256=file_hash(qualified_file),
                                intervention_records_sha256=closed["records_sha256"],
                                intervention_runtime_sha256=closed["runtime_sha256"],
                                qualification_records_sha256=qualified["qualification_records_sha256"]),
                coverage=qualified["coverage"], all=summarize_group(units), distinct_inputs=summarize_group(distinct),
                by_table={t: summarize_group([u for u in units if u["table"] == t]) for t in table_ids},
                by_destination={WORLDS[OPS.index(j)]: summarize_group([u for u in units if u["source_op"] == j])
                                for j in destinations},
                units=units)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("qualify", "score"))
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    cli.add_argument("--qualification-dir", type=Path)
    cli.add_argument("--qualified", type=Path)
    cli.add_argument("--native-dir", type=Path)
    args = cli.parse_args()
    base = args.root / STUDY
    qualification = args.qualification_dir or base / "qualification"
    if args.stage == "qualify":
        result = qualify(args.root, qualification)
    else:
        result = score(args.root, qualification, args.qualified or base / "qualified.json", args.native_dir or base / "intervention")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
