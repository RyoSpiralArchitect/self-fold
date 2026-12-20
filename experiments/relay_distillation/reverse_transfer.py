"""Lock the six remaining OFF/ON transfers and compare each with its archived opposite."""

import argparse
import json
from pathlib import Path
from statistics import median

from experiments.relay_distillation.word_transfer_score import (
    MASKS, STUDY, file_hash, qualify, read, require, score, summarize_group, unit_key,
)

ROOT = Path(__file__).resolve().parents[2]
REVERSE = ROOT / "provenance/reverse_transfer_20261212"
FORWARD = ROOT / STUDY
QUALIFICATION = FORWARD / "qualification"
PROTOCOL = REVERSE / "PROTOCOL.md"


def opposite(u):
    ids, menu, i, j = unit_key(u)
    return ids, menu, j, i


def lock():
    forward = qualify(ROOT, QUALIFICATION)
    require(forward == read(FORWARD / "qualified.json"), "Forward endpoint selection changed")
    panel = qualify(ROOT, QUALIFICATION, ("set1",))
    panel["reverse_protocol_sha256"] = file_hash(PROTOCOL)
    units = panel["units"]
    wanted = {opposite(u) for u in forward["units"] if u["recipient_op"] == "set1"}
    require(len(units) == len(wanted) == 6 and {unit_key(u) for u in units} == wanted
            and len({u["table"] for u in units}) == 5
            and sum(u["recipient_op"] == "set2" for u in units) == 5, "Reversal set changed")
    return panel


def weaker(u, arm):
    return min(u["margins"][arm]["new_row"])


def compare(units, originals):
    matched = [originals[opposite(u)] for u in units]
    change = {}
    for arm in MASKS:
        differences = [weaker(u, arm) - weaker(u, "address2") for u in units]
        change[arm] = dict(
            increased=sum(d > 0 for d in differences), decreased=sum(d < 0 for d in differences),
            unchanged=differences.count(0), median=median(differences),
            reverse_only=sum(u["arms"][arm]["category"] == "source" and f["arms"][arm]["category"] != "source"
                             for u, f in zip(units, matched, strict=True)),
            forward_only=sum(u["arms"][arm]["category"] != "source" and f["arms"][arm]["category"] == "source"
                             for u, f in zip(units, matched, strict=True)),
        )
    return dict(reverse=summarize_group(units), forward=summarize_group(matched), paired=change)


def results(native):
    require(lock() == read(REVERSE / "qualified.json"), "Changed panel")
    forward = score(ROOT, QUALIFICATION, FORWARD / "qualified.json", FORWARD / "intervention")
    require(forward == read(FORWARD / "result.json"), "Archived forward scores differ")
    originals = {unit_key(u): u for u in forward["units"]}
    data = score(ROOT, QUALIFICATION, REVERSE / "qualified.json", native, PROTOCOL)
    data["provenance"]["forward_result_sha256"] = file_hash(FORWARD / "result.json")
    units = data["units"]
    for u in units:
        u["weaker_new_margin"] = {arm: weaker(u, arm) for arm in MASKS}
        u["forward_margins"] = originals[opposite(u)]["margins"]
    data["comparison"] = {
        "all": compare(units, originals),
        "from_on_off": compare([u for u in units if u["recipient_op"] == "set2"], originals),
        "from_on_on": compare([u for u in units if u["recipient_op"] == "set3"], originals),
    }
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("lock", "score"))
    cli.add_argument("--native-dir", type=Path, default=REVERSE / "native")
    args = cli.parse_args()
    result = lock() if args.stage == "lock" else results(args.native_dir)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
