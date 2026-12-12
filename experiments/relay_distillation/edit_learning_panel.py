"""Fixed training, development and prospective panels for learning an edit transfer."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from experiments.relay_distillation.cross_donor_score import indexed, require
from experiments.relay_distillation.cut_timing_score import file_hash, read, rows
from experiments.relay_distillation.edit_tail_score import CROSS_HASH, native_actions
from experiments.relay_distillation.pilot_panel import WORLDS
from experiments.relay_distillation.report_reentry_score import OPS
from experiments.relay_distillation.word_transfer_panel import PRIOR_PANEL, PRIOR_SHA, ROOT, build
from experiments.relay_distillation.word_transfer_score import STUDY, qualify, unit_key

HERE = ROOT / "provenance/edit_learning_20261212"
DEV = ROOT / STUDY
CROSS = ROOT / "provenance/cross_donor_20261208/native/records.jsonl.gz"
NEW_MENUS = (("gold coins", "silver coins"), ("oak boxes", "pine boxes"),
             ("round plates", "square plates"), ("green cups", "yellow cups"))
POSITIONS = (396, 398, 399, 403)
STEPS = (0, 1, 4, 16)
ARMS = ("shared", "layerwise")
CHECKPOINTS = ("copy", *(f"{arm}_{step}" for arm in ARMS for step in STEPS[1:]))


def new_reports():
    bank = build(NEW_MENUS, OPS)
    used = {name for c in read(DEV / "candidates.json")["cases"] for name in c["options"]}
    require(not used.intersection(name for pair in NEW_MENUS for name in pair), "Repeated action name")
    return bank


def training():
    """Deduplicate identical reports in the archived 16 exchanges before fitting."""
    require(file_hash(PRIOR_PANEL) == PRIOR_SHA and file_hash(CROSS) == CROSS_HASH, "Training archive changed")
    panel = read(PRIOR_PANEL)
    cases, archive = indexed(panel["cases"]), indexed(rows(CROSS))
    units, cells = {}, {}
    for u in panel["units"]:
        ids, cue, i, j = unit_key(u)
        pair = [cases[rid, cue] for rid in ids]
        require([c["donor"] for c in pair] == [0, 1] and pair[0]["rows"] == pair[1]["rows"],
                "Wrong training pair")
        for c in pair:
            key = c["id"], cue
            record = archive[key]
            require(record["text_sha256"] == c["text_sha256"], "Different training report")
            route = record["routes"]["crossed"]
            for op in (i, j):
                judgments = [q for q in route["judgments"] if q["op"] == op]
                cell = dict(judgments=judgments, state_sha256=route["updated_sha256"][op],
                            physical=route["physical"][op], next_position=route["next_position"][op])
                native_actions(cell, judgments, op, c, route, True)
                require(all(q["margin"] * (1 if q["gold"] == "A" else -1) > 0 for q in judgments),
                        "Unqualified teacher endpoint")
                cells[key, op] = cell
        tag = (u["table"], tuple(c["text"] for c in pair), i, j)
        if tag in units:
            previous_cue = units[tag]["menu_order"]
            require(all(cells[(rid, cue), op] == cells[(rid, previous_cue), op]
                        for rid in ids for op in (i, j)), "Duplicate cue changed training signals")
        else:
            units[tag] = u
    require(len(units) == 12 and len({u["table"] for u in units.values()}) == 4, "Wrong fit bank")
    return list(units.values()), cases, cells


def from_intact(base):
    """All directed pairs with both independently working endpoints, including both orientations."""
    if base == HERE:
        require(read(base / "candidates.json") == json.loads(json.dumps(new_reports())), "Fresh inputs changed")
    locked = qualify(ROOT, base / "qualification", OPS, base)
    cases = indexed(read(base / "candidates.json")["cases"])
    records = indexed(rows(base / "qualification/records.jsonl.gz"))
    cells = {(k, op): cell for k, row in records.items() for op, cell in row["cells"].items()}
    return locked, cases, cells


def split(name):
    if name == "fit":
        return training()
    require(name in ("dev", "fresh"), "Unknown evaluation bank")
    base = DEV if name == "dev" else HERE
    panel, cases, cells = from_intact(base)
    if name == "dev":
        require(len(panel["units"]) == 14 and len({u["table"] for u in panel["units"]}) == 5,
                "Incomplete development comparisons")
    else:
        require(panel == read(base / "qualified.json"), "Fresh selection differs from its intake evidence")
    return panel["units"], cases, cells


def grouped(units):
    by_report = defaultdict(list)
    for u in units:
        ids, cue, i, j = unit_key(u)
        by_report[ids, cue].append((i, j))
    return by_report


def summary(units):
    return dict(directions=len(units), tables=len({u["table"] for u in units}),
                destinations={world: sum(u["source_op"] == op for u in units)
                              for op, world in zip(OPS, WORLDS, strict=True)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("candidates", "qualify", "audit"))
    mode = cli.parse_args().mode
    if mode == "candidates":
        result = new_reports()
    elif mode == "qualify":
        result = from_intact(HERE)[0]
    else:
        result = {name: summary(split(name)[0]) for name in ("fit", "dev")}
    print(json.dumps(result, sort_keys=True, indent=2))
