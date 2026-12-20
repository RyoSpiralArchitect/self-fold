"""Score four-row behavior after exchanging only the edited donor's final eight positions."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from experiments.relay_distillation.cross_donor_score import indexed, require
from experiments.relay_distillation.cut_timing_score import file_hash, read, rows
from experiments.relay_distillation.report_reentry_score import OPS, digest
from experiments.relay_distillation.pilot_panel import gold, questions

STUDY = Path("provenance/edit_tail_20261208")
PREVIOUS = Path("provenance/cross_donor_20261208")
PAST = Path("provenance/cut_timing_20261205/native/records.jsonl.gz")
CROSS_HASH = "f1d7c8b584b0212a75f9c18d071e5cca67260b1cddf9361dda7c6f48d8fe3075"
PAST_HASH = "3b758280710255e8989bffe1b142a587921f06aa798dddefa8c35cc4a4c91f33"
HYPOTHESES = ("source", "recipient", "initial", "both_edits")
CATEGORIES = (*HYPOTHESES, "other")


def outcome(matches, total):
    exact = [h for h in HYPOTHESES if matches[h] == total]
    require(len(exact) <= 1, "Behavioral hypotheses must differ across the paired donors")
    return exact[0] if exact else "other"


def paired_score(initial, recipient, source, choices):
    """choices[donor][row][answer_order] uses physical action indices; None is a tie."""
    require(recipient != source, "Use independent edits to different rows")
    correct = Counter()
    informative = Counter()
    source_by_row = Counter()
    changed_by_row = Counter()
    informative_count = 0
    ties = 0
    for donor, decisions in enumerate(choices):
        for row, before in enumerate(initial):
            hypotheses = dict(
                initial=before,
                source=donor if row == source else before,
                recipient=donor if row == recipient else before,
                both_edits=donor if row in (recipient, source) else before,
            )
            different = hypotheses["source"] != hypotheses["recipient"]
            for action in decisions[row]:
                for name, expected in hypotheses.items():
                    correct[name] += action == expected
                    if different:
                        informative[name] += action == expected
                source_by_row[row] += action == hypotheses["source"]
                if different:
                    informative_count += 1
                    changed_by_row[row] += action == hypotheses["source"]
                    ties += action is None
    require(informative_count == 4, "Expected exactly four decisions where the two edits disagree")
    other_two = sum(source_by_row[r] for r in range(4) if r not in (recipient, source))
    return dict(
        category=outcome(correct, 16),
        diagnostic_category=outcome(informative, 4),
        source_hits=correct["source"],
        recipient_hits=correct["recipient"],
        diagnostic_source_hits=informative["source"],
        diagnostic_recipient_hits=informative["recipient"],
        diagnostic_ties=ties,
        new_address_hits=source_by_row[source],
        restored_old_address_hits=source_by_row[recipient],
        other_two_hits=other_two,
        new_address_changed_hits=changed_by_row[source],
        old_address_reverted_hits=changed_by_row[recipient],
    )


def summarize(units):
    counts = Counter(u["category"] for u in units)
    diagnostic = Counter(u["diagnostic_category"] for u in units)
    return dict(
        n=len(units),
        strict_16={k: counts[k] for k in CATEGORIES},
        diagnostic_4={k: diagnostic[k] for k in CATEGORIES},
        new_address_4=sum(u["new_address_hits"] == 4 for u in units),
        other_three_12=sum(u["restored_old_address_hits"] + u["other_two_hits"] == 12 for u in units),
        old_address_4=sum(u["restored_old_address_hits"] == 4 for u in units),
        unaffected_two_8=sum(u["other_two_hits"] == 8 for u in units),
        new_address_changed_2=sum(u["new_address_changed_hits"] == 2 for u in units),
        old_address_reverted_2=sum(u["old_address_reverted_hits"] == 2 for u in units),
        informative_choices={
            k: sum(u["diagnostic_" + k] for u in units) for k in ("source_hits", "recipient_hits", "ties")
        },
    )


def native_actions(cell, previous, context_op, task, reference, diagonal):
    require(
        cell["physical"] == reference["physical"][context_op]
        and cell["next_position"] == reference["next_position"][context_op],
        "Native position mismatch",
    )
    if diagonal:
        require(
            cell["judgments"] == previous and cell["state_sha256"] == reference["updated_sha256"][context_op],
            "Diagonal sham differs from historical native decisions or cache",
        )
    else:
        require(
            cell["state_sha256"] != reference["updated_sha256"][context_op],
            "Tail exchange is a cache identity",
        )
    by_question = {}
    template = {(q["row"], q["order"]): digest(q["text"]) for q in questions(task)}
    for v in cell["judgments"]:
        row, order = v["row"], v["order"]
        key = (row, order)
        require(key in template and key not in by_question, "Unexpected or repeated native question")
        require(
            v["op"] == context_op
            and v["prompt_sha256"] == template[key]
            and v["gold"] == gold(task, task["donor"], context_op, row, order),
            "Native question or gold mismatch",
        )
        a, b, margin = v["a"], v["b"], v["margin"]
        require(all(math.isfinite(n) for n in (a, b, margin)) and a - b == margin, "Invalid native logits")
        by_question[key] = order if a > b else 1 - order if b > a else None
    require(set(by_question) == set(template), "Incomplete native questions")
    return tuple(tuple(by_question[r, order] for order in range(2)) for r in range(4))


def verify_receipts(root, native, study, previous):
    runtime_file = native / "runtime.json"
    raw_file = native / "records.jsonl.gz"
    run, closed = read(runtime_file), read(native / "closed.json")
    require(
        closed["records_sha256"] == file_hash(raw_file)
        and closed["runtime_sha256"] == file_hash(runtime_file),
        "Native closure mismatch",
    )
    expected = dict(
        reports=54,
        diagonal_units=108,
        off_diagonal_units=324,
        native_judgments=6912,
        exact_historical_queries=1728,
        exact_historical_post_states=216,
        exact_historical_tails=216,
        model_updates=0,
        new_generations=0,
        final_opened=False,
    )
    require(all(closed[k] == v for k, v in expected.items()), "Native budget mismatch")
    require(
        run["native"] == read(previous / "native/runtime.json")["native"]
        and run["model_updates"] == run["new_generations"] == 0
        and run["relay_offsets"] == "zero"
        and run["tail_positions"] == 8,
        "Frozen runtime mismatch",
    )
    require(
        run["archive_sha256"] == CROSS_HASH == file_hash(previous / "native/records.jsonl.gz")
        and file_hash(root / PAST) == PAST_HASH
        and run["panel_sha256"] == file_hash(study / "panel.json")
        and run["protocol_sha256"] == file_hash(study / "PROTOCOL.md"),
        "Sealed inputs mismatch",
    )
    tokens = run["edit_token_ids"]
    require(
        set(tokens) == set(OPS)
        and len({len(ids) for ids in tokens.values()}) == 1
        and len({tuple(ids[-8:]) for ids in tokens.values()}) == 1
        and len({tuple(ids[:-8]) for ids in tokens.values()}) == 4,
        "Unmatched edit or tail token geometry",
    )
    return closed


def score_files(root, native_dir=None):
    study, previous = root / STUDY, root / PREVIOUS
    native = native_dir or study / "native"
    closed = verify_receipts(root, native, study, previous)
    panel = read(study / "panel.json")
    require(panel["cases"] == read(previous / "panel.json")["cases"], "Historical donor panel changed")
    require(
        all(file_hash(root / name) == checksum for name, checksum in panel["inputs_sha256"].items()),
        "Frozen qualification inputs differ",
    )
    cases = indexed(panel["cases"])
    observed = indexed(rows(native / "records.jsonl.gz"))
    reference = indexed(rows(previous / "native/records.jsonl.gz"))
    past = indexed(rows(root / PAST))
    require(len(cases) == 54 and set(cases) == set(observed) == set(reference), "Missing native presentation")
    choices = {}
    duplicate_cells = {}
    for key, record in observed.items():
        old = reference[key]
        task = cases[key]
        require(
            record["runtime_sha256"] == closed["runtime_sha256"]
            and record["text_sha256"] == old["text_sha256"] == digest(task["text"])
            and record["partner_id"] == old["partner_id"] == task["partner_id"],
            "Presentation mismatch",
        )
        old_route = old["routes"]["crossed"]
        require(
            record["tail_sha256"] == past[key]["settings"]["zero"]["late8"]["updated_sha256"]
            and set(record["head_sha256"]) == set(OPS)
            and set(record["cells"]) == set(OPS),
            "Bad cache receipts",
        )
        for i, group in record["cells"].items():
            require(set(group) == set(OPS), "Missing exchange source")
            previous_judgments = [r for r in old_route["judgments"] if r["op"] == i]
            for j, cell in group.items():
                choices[key, i, j] = native_actions(cell, previous_judgments, i, task, old_route, i == j)
                partner_text = cases[task["partner_id"], key[1]]["text"]
                duplicate_key = (task["table"], task["donor"], task["text"], partner_text, i, j)
                require(
                    duplicate_cells.setdefault(duplicate_key, cell) == cell,
                    "Repeated input produced different native data",
                )

    anchors = {
        (tuple(a["donor_ids"]), a["menu_order"], a["op"]): a for a in read(previous / "result.json")["units"]
    }
    scored, unique = [], {}
    done = set()
    for u in panel["units"]:
        ids, cue = tuple(u["donor_ids"]), u["menu_order"]
        i, j = u["recipient_op"], u["source_op"]
        coord = ids, cue, i, j
        require(coord not in done and i != j, "Repeated swap or diagonal in intervention list")
        done.add(coord)
        left, right = [cases[rid, cue] for rid in ids]
        require(
            [left["donor"], right["donor"]] == [0, 1]
            and left["partner_id"] == right["id"]
            and right["partner_id"] == left["id"]
            and left["rows"] == right["rows"]
            and left["table"] == right["table"] == u["table"],
            "Donor pairing mismatch",
        )
        require(
            u["differing_donor_by_address"] == {op: 1 - left["rows"][OPS.index(op)] for op in (i, j)},
            "Wrong discriminating donor in sealed panel",
        )
        for name, op in (("recipient", i), ("source", j)):
            anchor = anchors[ids, cue, op]
            qualifies = anchor["category"] == "edit_default" and anchor["retained"]
            require(
                u[name + "_qualified"] == qualifies and anchor["clause"] == u["clause"],
                "Historical subgroup mismatch",
            )
        scores = paired_score(
            left["rows"], OPS.index(i), OPS.index(j), [choices[(rid, cue), i, j] for rid in ids]
        )
        unit = {
            k: u[k]
            for k in (
                "donor_ids",
                "menu_order",
                "table",
                "clause",
                "recipient_op",
                "source_op",
                "recipient_qualified",
                "source_qualified",
            )
        }
        unit.update(scores)
        scored.append(unit)
        key = u["table"], left["text"], right["text"], i, j
        unique.setdefault(key, unit)
    require(len(done) == 324 and len(anchors) == 108, "Missing swap or anchor")
    cohorts = {}
    for name, group in (("all", scored), ("unique_inputs", list(unique.values()))):
        primary = [u for u in group if u["recipient_qualified"]]
        both = [u for u in primary if u["source_qualified"]]
        groups = {"all": group, "primary": primary, "both_qualified": both}
        cohorts[name] = {k: summarize(v) for k, v in groups.items()}
    require(cohorts["all"]["both_qualified"]["n"] == 16, "Wrong double-qualified exchange count")
    primary = [u for u in scored if u["recipient_qualified"]]
    follows = defaultdict(list)
    for u in primary:
        follows[tuple(u["donor_ids"]), u["menu_order"], u["recipient_op"]].append(u["category"] == "source")
    require(len(follows) == 21 and all(len(v) == 3 for v in follows.values()), "Primary anchor count changed")
    hist = Counter(sum(v) for v in follows.values())
    per_table = {
        t: summarize([u for u in primary if u["table"] == t]) for t in sorted({u["table"] for u in scored})
    }
    return dict(
        provenance=dict(
            native_sha256=closed["records_sha256"],
            runtime_sha256=closed["runtime_sha256"],
            panel_sha256=file_hash(study / "panel.json"),
            qualification_sha256=file_hash(previous / "result.json"),
        ),
        cohorts=cohorts,
        primary_by_table=per_table,
        primary_anchors=dict(
            n=len(follows),
            any_source=sum(hist[k] for k in (1, 2, 3)),
            all_three_source=hist[3],
            exact_source_swaps_per_anchor={str(k): hist[k] for k in range(4)},
        ),
        units=scored,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    cli.add_argument("--native-dir", type=Path)
    args = cli.parse_args()
    print(json.dumps(score_files(args.root, args.native_dir), sort_keys=True, indent=2, allow_nan=False))
