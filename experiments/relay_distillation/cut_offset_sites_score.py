"""Pair all four full-prefix choices by the offsets used at capture and at edit."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

from experiments.relay_distillation.cut_timing_score import (
    OPS, OUTCOMES, WRITER_SHA, Unit, collapse, donor_pair, file_hash, read, report,
    rows, summarize, target_margins, transition, validate_native,
)

TIMING_SHA = "3b758280710255e8989bffe1b142a587921f06aa798dddefa8c35cc4a4c91f33"
CELLS = ("zero", "capture_only", "edit_only", "learned")


def by_report(records):
    keyed = {(r["id"], r["menu_order"]): r for r in records}
    if len(keyed) != len(records) or len(keyed) != 64:
        raise ValueError("Missing or repeated model-written report")
    return keyed


def collect(root):
    parent = root/"provenance/cut_timing_20261205"
    folder = parent/"offset_sites"
    written = root/"provenance/report_boundary_20261205"
    old = parent/"native/records.jsonl.gz"
    new = folder/"records.jsonl.gz"
    closure, runtime = read(folder/"closed.json"), read(folder/"runtime.json")
    prefix = written/"prefix/prefix-reports.jsonl.gz"
    texts = {(r["id"],cue):g["text"] for r in rows(prefix) for cue,g in enumerate(r["generations"])}
    if (file_hash(old) != TIMING_SHA or file_hash(prefix) != WRITER_SHA or file_hash(new) != closure["records_sha256"]
            or file_hash(folder/"runtime.json") != closure["runtime_sha256"]):
        raise ValueError("Input records disagree with pinned hashes")
    cases = {c["id"]:c for c in read(written/"panel.json")["cases"]}
    endpoints, mixed = by_report(rows(old)), by_report(rows(new))
    primary_runtime = read(parent/"native/runtime.json")
    labels = primary_runtime["label_ids"]
    if set(endpoints) != set(mixed) or set(mixed) != set(texts) or labels != runtime["label_ids"]:
        raise ValueError("Original report IDs or token IDs changed")
    by_group = defaultdict(dict)
    for key, r in mixed.items():
        previous = endpoints[key]
        case = cases[key[0]]
        text = texts[key]
        if (previous["text"] != text or r["text"] != text or r["text_sha256"] != previous["text_sha256"]
                or r["runtime_sha256"] != closure["runtime_sha256"] or set(r["settings"]) != set(CELLS[1:3])):
            raise ValueError("Mismatched report bytes, runtime or offset tuple")
        registered = report(text, case, case["donor"], case["faithful_text"])["full_correct"]
        arms = {**r["settings"], **{n:previous["settings"][n]["full"] for n in ("learned","zero")}}
        for name, anchor in (("capture_only","learned"),("edit_only","zero")):
            if (arms[name]["initial_sha256"] != arms[anchor]["initial_sha256"]
                    or arms[name]["physical"] != arms[anchor]["physical"]
                    or arms[name]["next_position"] != arms[anchor]["next_position"]):
                raise ValueError("Capture state or post-edit geometry differs for matched reports")
        records = {name:(validate_native(arms[name],case,case["donor"],labels), target_margins(arms[name]))
                   for name in CELLS}
        by_group[case["table"],case["clause"],key[1]][case["donor"]] = registered,records
    units = []
    for (table,clause,cue),members in sorted(by_group.items()):
        if set(members) != {0,1}:
            raise ValueError("Missing opposite donor")
        first, second = members[0], members[1]
        for op in OPS:
            readings = {n:donor_pair(first[1][n], second[1][n], op) for n in CELLS}
            units.append(Unit(table,clause,cue,op,first[0] and second[0],readings))
    if len(units) != 128 or sum(u.registered for u in units) != 96:
        raise ValueError("Wrong number of paired edit cells")
    return units, file_hash(new)


def score(root):
    units, new_hash = collect(root)
    strata = dict(all=units, registered=[u for u in units if u.registered])
    for m in OUTCOMES:
        strata[f"zero_{m}_correct"] = [u for u in units if u.readings["zero"][m]]
    for t in sorted({u.table for u in units}):
        strata[f"table={t}"] = [u for u in units if u.table == t]
    output = {}
    for key,group in strata.items():
        readouts = {n:[u.readings[n] for u in group] for n in CELLS}
        comparisons = {f"{b}-vs-{a}":{outcome:transition(readouts[a],readouts[b],outcome) for outcome in OUTCOMES}
                       for a,b in combinations(CELLS,2)}
        patterns = {outcome:Counter("".join(str(int(u.readings[n][outcome])) for n in CELLS) for u in group)
                    for outcome in OUTCOMES}
        output[key] = dict(totals={n:summarize(readouts[n]) for n in CELLS}, paired=comparisons,
                           patterns=patterns, pattern_order=CELLS)
    collapsed = {label:{n:collapse(units,n,dims) for n in CELLS}
                 for label,dims in (("both_cues",("table","clause","op")),
                                    ("both_clauses_and_cues",("table","op")),("all_table",("table",)))}
    return dict(raw_sha256=new_hash, original_sha256=TIMING_SHA, writer_sha256=WRITER_SHA,
                strata=output, collapsed=collapsed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = cli.parse_args()
    print(json.dumps(score(args.root), sort_keys=True, indent=2, allow_nan=False))
