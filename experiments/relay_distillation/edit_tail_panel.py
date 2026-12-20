"""Freeze matched edit-address swaps from the closed, opposed-report experiment."""

import argparse
import json
from pathlib import Path

from experiments.relay_distillation.cross_donor_score import OPS, STUDY, indexed, require, score_files
from experiments.relay_distillation.cut_timing_score import file_hash, read, rows

ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    "panel.json": "01f63fb8ddbfad6673e0eeb00ef8e9b5a70a3259b1cb5c0ff8ef29289a48bfa0",
    "result.json": "d1b71b7438828948d593546528e82bc61be04845c39cbe5dadc78348348e9bc7",
    "native/records.jsonl.gz": "f1d7c8b584b0212a75f9c18d071e5cca67260b1cddf9361dda7c6f48d8fe3075",
}


def qualified(unit):
    return unit["category"] == "edit_default" and unit["retained"]


def build(root):
    prior = root / STUDY
    require(all(file_hash(prior / name) == digest for name, digest in INPUTS.items()),
            "Previous donor-exchange panel or evidence changed")
    old_panel = read(prior / "panel.json")
    observed = read(prior / "result.json")
    require(json.dumps(score_files(root), sort_keys=True) == json.dumps(observed, sort_keys=True), "The preceding 108 outcomes did not reproduce")
    cases = indexed(old_panel["cases"])
    raw = indexed(rows(prior / "native/records.jsonl.gz"))
    require(set(cases) == set(raw), "Historical judgments and reports differ")

    geometry = []
    for key, case in cases.items():
        route = raw[key]["routes"]["crossed"]
        require(set(route["physical"]) == set(route["next_position"]) == set(OPS),
                "Missing address geometry")
        widths = set(route["physical"].values())
        ends = set(route["next_position"].values())
        require(len(widths) == 1 and ends == {414}, "Tail positions differ across edits")
        width = widths.pop()
        require(width - case["initial_physical"] == 414 - case["initial_next_position"] >= 8,
                "Full update length differs between physical and rotary coordinates")
        geometry.append(dict(id=key[0], menu_order=key[1], physical_width=width,
                             physical_tail_start=width - 8, rotary_tail_start=406, next_position=414))

    endpoints = {(tuple(u["donor_ids"]), u["menu_order"], u["op"]): u for u in observed["units"]}
    require(len(endpoints) == 108, "Incomplete preceding edit units")
    units = []
    for (ids, cue, op), recipient in endpoints.items():
        left, right = (cases[rid, cue] for rid in ids)
        require([left["donor"], right["donor"]] == [0, 1] and left["rows"] == right["rows"],
                "Mismatched starting row assignments")
        for source_op in OPS:
            if source_op == op:
                continue
            source = endpoints[ids, cue, source_op]
            # At a given addressed row the two gold maps differ for just the donor whose
            # default is opposite its original action. Both option orders distinguish them.
            i, j = OPS.index(op), OPS.index(source_op)
            distinguishing = {op: 1 - left["rows"][i], source_op: 1 - left["rows"][j]}
            units.append(dict(table=recipient["table"], clause=recipient["clause"], menu_order=cue,
                              donor_ids=list(ids), recipient_op=op, source_op=source_op,
                              recipient_qualified=qualified(recipient), source_qualified=qualified(source),
                              differing_donor_by_address=distinguishing))
    primary = [u for u in units if u["recipient_qualified"]]
    require(len(units) == 324 and len(primary) == 63 and sum(u["source_qualified"] for u in primary) == 16,
            "Frozen recipient or double-qualification counts differ")
    return dict(inputs_sha256={str(STUDY / n): h for n, h in INPUTS.items()}, cases=old_panel["cases"],
                geometry=geometry, units=units)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    print(json.dumps(build(cli.parse_args().root), indent=2, sort_keys=True, allow_nan=False))
